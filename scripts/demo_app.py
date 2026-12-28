from pathlib import Path

import gradio as gr

from src.models import load_config
from src.pipeline import answer_question


CONFIG = load_config("configs/default.yaml")


def _normalize_path(file_input) -> str | None:
    if file_input is None:
        return None
    if isinstance(file_input, dict):
        return file_input.get("path") or file_input.get("name")
    return str(file_input)


def _cache_label(hit):
    return "HIT" if hit else "MISS"


def run_demo_query(video_input, audio_input, question: str, use_cache: bool, top_k: int):
    media_path = _normalize_path(video_input) or _normalize_path(audio_input)
    empty = ("", [], [], "", "")
    if not media_path:
        return ("Please upload a video or an audio file first.", *empty)
    if not question or not question.strip():
        return ("Please enter a question.", *empty)

    # Same code path as the CLI: probe -> visual and/or audio prep -> agents
    result = answer_question(
        media_path, question, CONFIG, use_cache=use_cache, top_k=int(top_k)
    )
    timings, media, audio = result["timings"], result["media"], result["audio"]
    observations = result["timeline"]

    route = result.get("route") or {}
    used = [name for name in ("visual", "audio") if route.get(f"use_{name}")]
    critic_md = (
        f"**File:** video=`{media['has_video']}` · audio=`{media['has_audio']}` · "
        f"speech found=`{media['has_speech']}`  \n"
        f"**Router:** `{' + '.join(used) or 'nothing'}` ({route.get('reason', '')})"
    )
    if not observations:
        return (result["answer"], critic_md + "  \n**Status:** `UNVERIFIED`", [], [], "", "")

    badge = "VERIFIED" if result["verified"] else "NEEDS REVIEW"
    critic_md += (
        f"  \n**Critic Status:** `{badge}`  \n"
        f"**Evidence Coverage:** `{result['evidence_coverage']:.1%}`  \n"
        f"**Unsupported Timestamps:** `{result['unsupported_timestamps'] or 'None'}`  \n"
        f"**Retries:** `{result['retry_count']}`"
    )

    frame_images = result["frame_images"]
    gallery_items = [
        (frame_images[obs["frame_id"]], f"Frame {obs['frame_id']} | t={obs['timestamp_sec']}s | sim={obs['score']:.3f}")
        for obs in observations
        if obs.get("modality") == "visual"
    ]

    timeline_rows = [
        [
            "HEAR" if obs.get("modality") == "audio" else "SEE",
            (
                f"{obs['timestamp_sec']}-{obs['end_sec']}s"
                if obs.get("modality") == "audio"
                else f"{obs['timestamp_sec']}s"
            ),
            round(obs["score"], 4),
            obs["description"],
        ]
        for obs in observations
    ]

    transcript_text = ""
    if audio is not None:
        transcript_text = "\n".join(
            f"[{s.start_sec:6.2f}-{s.end_sec:6.2f}s] {s.text}"
            for s in audio["transcript"]
        ) or "(no speech found)"

    # Only show the stages that ran for this file
    llm = result["llm_stats"]
    rows = [("Model load (first question only)", timings["model_load"])]
    if media["has_video"]:
        rows += [
            ("Frame extraction", timings["frame_extract"]),
            (f"CLIP embeddings ({_cache_label(result['embedding_cache_hit'])})", timings["clip"]),
            ("VLM cache setup", timings["cache_setup"]),
        ]
    if audio is not None:
        rows += [
            (f"Whisper transcript ({_cache_label(audio['transcript_cache_hit'])})", timings["transcribe"]),
            (f"Transcript embeddings ({audio['num_chunks']} chunks)", timings["audio_embed"]),
        ]
    rows.append(("Router", timings["routing"]))
    if "visual" in used:
        rows += [
            ("Retrieval Agent (CLIP + FAISS)", timings["retrieval"]),
            (f"Vision Agent (SmolVLM, {result['vlm_cache_hits']} cached / {result['vlm_cache_misses']} new)", timings["vision"]),
        ]
    if "audio" in used:
        rows.append(("Audio Retrieval Agent (bge + FAISS)", timings["audio_retrieval"]))
    rows += [
        (f"Reasoning Agent (Qwen2.5, {result['retry_count'] + 1} call(s))", timings["reasoning"]),
        (f"↳ Reading prompts ({llm['reused_tokens']} of {llm['prompt_tokens']} tokens reused)", llm["prefill_sec"]),
        (f"↳ Writing answers ({llm['generated_tokens']} tokens)", llm["decode_sec"]),
        ("Critic Agent", timings["critic"]),
    ]
    telemetry_md = "| Pipeline Stage | Latency (s) |\n| :--- | :--- |\n" + "".join(
        f"| {name} | `{seconds:.3f}s` |\n" for name, seconds in rows
    ) + f"| **Total End-to-End** | **`{timings['total']:.3f}s`** |"

    return result["answer"], critic_md, gallery_items, timeline_rows, transcript_text, telemetry_md


with gr.Blocks(title="AgentCache Demo") as demo:
    gr.Markdown("# AgentCache: Multimodal Multi-Agent Video QA")
    gr.Markdown(
        "Upload a video (with or without sound) **or** an audio file, ask a question, "
        "and see which evidence the router picked: frames (SEE), speech (HEAR), or both."
    )

    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="Upload Video (.mp4)")
            audio_in = gr.Audio(label="…or Upload Audio (.wav / .mp3 / .m4a)", type="filepath", sources=["upload"])
            question_in = gr.Textbox(
                label="Ask a Question",
                placeholder="e.g., What did they say to add to the water?",
                lines=2,
            )
            with gr.Row():
                cache_toggle = gr.Checkbox(label="Enable Caches (CLIP + VLM + Transcript + Prefix KV)", value=True)
                topk_slider = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Top-K Frames")
            submit_btn = gr.Button("Run Agents", variant="primary")

            sample_path = Path("data/sample_synthetic.mp4")
            if sample_path.exists():
                gr.Examples(
                    examples=[[str(sample_path), None, "What appears after the green forest?", True, 5]],
                    inputs=[video_in, audio_in, question_in, cache_toggle, topk_slider],
                )

        with gr.Column(scale=2):
            answer_out = gr.Textbox(label="Final Answer", lines=4)
            critic_out = gr.Markdown()
            telemetry_out = gr.Markdown()

    gr.Markdown("### Retrieved Keyframes")
    gallery_out = gr.Gallery(columns=5, height="auto")

    gr.Markdown("### Evidence Timeline (what was seen and heard)")
    timeline_out = gr.Dataframe(
        headers=["Type", "Time", "Score", "Evidence"],
        wrap=True,
    )

    transcript_out = gr.Textbox(label="Full Transcript (Whisper)", lines=6)

    submit_btn.click(
        fn=run_demo_query,
        inputs=[video_in, audio_in, question_in, cache_toggle, topk_slider],
        outputs=[answer_out, critic_out, gallery_out, timeline_out, transcript_out, telemetry_out],
    )


if __name__ == "__main__":
    # Set share=True when running on Kaggle/Colab to get a public browser link
    demo.launch(share=False)
