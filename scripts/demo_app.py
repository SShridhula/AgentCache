import time
from pathlib import Path

import gradio as gr

from src.agents import AgentOrchestrator, RetrievalAgent
from src.models import get_models, load_config
from src.pipeline import make_vlm_cache, prefix_cache_enabled, prepare_video


CONFIG = load_config("configs/default.yaml")


def _normalize_video_path(video_input) -> str | None:
    if video_input is None:
        return None
    if isinstance(video_input, dict):
        return video_input.get("path") or video_input.get("name")
    return str(video_input)


def run_demo_query(video_input, question: str, use_cache: bool, top_k: int):
    video_path = _normalize_video_path(video_input)
    if not video_path:
        return "Please upload a video first.", "", [], [], ""
    if not question or not question.strip():
        return "Please enter a question.", "", [], [], ""

    t_start = time.perf_counter()
    models, model_load = get_models(CONFIG)

    # 1. Frame extraction + CLIP embedding cache
    frames, store, embedding_hit, timings = prepare_video(
        video_path, CONFIG, models.embedder, use_cache=use_cache
    )
    cache_status = "HIT (reused saved FAISS)" if embedding_hit else "MISS (computed CLIP + FAISS)"

    # 2. VLM description cache (the checkbox turns all caches on or off)
    t0 = time.perf_counter()
    vlm_cache, vlm_cache_key = make_vlm_cache(
        video_path, CONFIG, models.vision_agent, use_cache=use_cache
    )
    t_cache_setup = time.perf_counter() - t0

    # 3. Retrieval -> Vision -> Reasoning -> Critic (with retries) via LangGraph
    retrieval_agent = RetrievalAgent(
        embedder=models.embedder,
        vector_store=store,
        frames=frames,
        top_k=int(top_k),
    )
    orchestrator = AgentOrchestrator(
        retrieval_agent=retrieval_agent,
        vision_agent=models.vision_agent,
        reasoning_agent=models.reasoning_agent,
        critic_agent=models.critic_agent,
        use_prefix_cache=prefix_cache_enabled(CONFIG, use_cache),
    )
    result = orchestrator.run(
        question, vlm_cache=vlm_cache, vlm_cache_key=vlm_cache_key
    )
    timings.update(result["timings"])
    t_total = time.perf_counter() - t_start

    observations = result["timeline"]
    if not observations:
        return "No relevant frames found.", "Status: UNVERIFIED", [], [], ""

    # Format outputs for UI
    badge = "VERIFIED" if result["verified"] else "NEEDS REVIEW"
    critic_md = (
        f"**Critic Status:** `{badge}`  \n"
        f"**Evidence Coverage:** `{result['evidence_coverage']:.1%}`  \n"
        f"**Unsupported Timestamps:** `{result['unsupported_timestamps'] or 'None'}`  \n"
        f"**Retries:** `{result['retry_count']}`"
    )

    frame_images = {f.frame_id: f.image for f in frames}
    gallery_items = [
        (frame_images[obs["frame_id"]], f"Frame {obs['frame_id']} | t={obs['timestamp_sec']}s | sim={obs['score']:.3f}")
        for obs in observations
    ]

    timeline_rows = [
        [obs["frame_id"], f"{obs['timestamp_sec']}s", round(obs["score"], 4), obs["description"]]
        for obs in observations
    ]

    vlm_hits, vlm_misses = vlm_cache.stats.hits, vlm_cache.stats.misses
    llm = result["llm_stats"]
    telemetry_md = (
        f"| Pipeline Stage | Latency (s) |\n"
        f"| :--- | :--- |\n"
        f"| Model load (first question only) | `{model_load:.3f}s` |\n"
        f"| Frame extraction | `{timings['frame_extract']:.3f}s` |\n"
        f"| CLIP embeddings (`{cache_status}`) | `{timings['clip']:.3f}s` |\n"
        f"| VLM cache setup | `{t_cache_setup:.3f}s` |\n"
        f"| Retrieval Agent (FAISS) | `{timings['retrieval']:.3f}s` |\n"
        f"| Vision Agent (SmolVLM, {vlm_hits} cached / {vlm_misses} new) | `{timings['vision']:.3f}s` |\n"
        f"| Reasoning Agent (Qwen2.5, {result['retry_count'] + 1} call(s)) | `{timings['reasoning']:.3f}s` |\n"
        f"| ↳ Reading prompts ({llm['reused_tokens']} of {llm['prompt_tokens']} tokens reused) | `{llm['prefill_sec']:.3f}s` |\n"
        f"| ↳ Writing answers ({llm['generated_tokens']} tokens) | `{llm['decode_sec']:.3f}s` |\n"
        f"| Critic Agent | `{timings['critic']:.3f}s` |\n"
        f"| **Total End-to-End** | **`{t_total:.3f}s`** |"
    )

    return result["answer"], critic_md, gallery_items, timeline_rows, telemetry_md


with gr.Blocks(title="AgentCache Demo") as demo:
    gr.Markdown("# AgentCache: Multimodal Multi-Agent Video QA")
    gr.Markdown("Upload an `.mp4` video, ask questions, and inspect retrieved frames, agent reasoning, and cache speedup.")

    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="Upload Video (.mp4)")
            question_in = gr.Textbox(
                label="Ask a Question",
                placeholder="e.g., What happens in the video and in what order?",
                lines=2,
            )
            with gr.Row():
                cache_toggle = gr.Checkbox(label="Enable Caches (CLIP + VLM + Prefix KV)", value=True)
                topk_slider = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Top-K Frames")
            submit_btn = gr.Button("Run Agents", variant="primary")

            sample_path = Path("data/sample_synthetic.mp4")
            if sample_path.exists():
                gr.Examples(
                    examples=[[str(sample_path), "What appears after the green forest?", True, 5]],
                    inputs=[video_in, question_in, cache_toggle, topk_slider],
                )

        with gr.Column(scale=2):
            answer_out = gr.Textbox(label="Final Answer", lines=4)
            critic_out = gr.Markdown()
            telemetry_out = gr.Markdown()

    gr.Markdown("### Retrieved Keyframes")
    gallery_out = gr.Gallery(columns=5, height="auto")

    gr.Markdown("### Vision Agent Scene Timeline")
    timeline_out = gr.Dataframe(
        headers=["Frame ID", "Timestamp", "CLIP Score", "Scene Description"],
        wrap=True,
    )

    submit_btn.click(
        fn=run_demo_query,
        inputs=[video_in, question_in, cache_toggle, topk_slider],
        outputs=[answer_out, critic_out, gallery_out, timeline_out, telemetry_out],
    )


if __name__ == "__main__":
    # Set share=True when running on Kaggle/Colab to get a public browser link
    demo.launch(share=False)