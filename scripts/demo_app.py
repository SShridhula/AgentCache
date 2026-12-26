import time
from pathlib import Path

import gradio as gr
import yaml

from src.agents import CriticAgent, ReasoningAgent, RetrievalAgent, VisionAgent
from src.cache.embedding_cache import EmbeddingCache
from src.preprocessing.embedder import CLIPEmbedder
from src.preprocessing.vector_store import FaissVectorStore, FrameMetadata
from src.preprocessing.video_loader import extract_frames


# Keep models loaded once per app session instead of reloading every question
_SESSION_MODELS = {}


def load_models(config_path: str = "configs/default.yaml") -> dict:
    if _SESSION_MODELS:
        return _SESSION_MODELS

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    print("Loading CLIP, VisionAgent, ReasoningAgent, and CriticAgent...")
    _SESSION_MODELS["config"] = cfg
    _SESSION_MODELS["embedder"] = CLIPEmbedder(
        model_name=cfg["clip"]["model_name"],
        pretrained=cfg["clip"]["pretrained"],
        device=cfg["clip"]["device"],
    )
    _SESSION_MODELS["vision_agent"] = VisionAgent()
    _SESSION_MODELS["reasoning_agent"] = ReasoningAgent()
    _SESSION_MODELS["critic_agent"] = CriticAgent()
    print("All models loaded.")
    return _SESSION_MODELS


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

    models = load_models()
    cfg = models["config"]
    embedder = models["embedder"]
    t_start = time.perf_counter()

    # 1. Frame Extraction + CLIP Embedding Cache
    t0 = time.perf_counter()
    frames = extract_frames(
        video_path,
        sample_fps=cfg["video"]["sample_fps"],
        max_frames=cfg["video"]["max_frames"],
    )
    cache = EmbeddingCache(cfg["cache"]["cache_dir"])
    cache_path = cache.get_cache_path(
        video_path=video_path,
        sample_fps=cfg["video"]["sample_fps"],
        max_frames=cfg["video"]["max_frames"],
        model_name=cfg["clip"]["model_name"],
        pretrained=cfg["clip"]["pretrained"],
    )

    cached_data = cache.load(cache_path) if use_cache else None
    if cached_data is None:
        cache_status = "MISS (computed CLIP + FAISS)"
        images = [f.image for f in frames]
        embeddings = embedder.encode_images(images, batch_size=cfg["clip"]["batch_size"])
        store = FaissVectorStore(dim=embeddings.shape[1])
        metadata = [
            FrameMetadata(frame_id=f.frame_id, timestamp_sec=f.timestamp_sec)
            for f in frames
        ]
        store.add(embeddings, metadata)
        if use_cache:
            cache.save(cache_path, store, embeddings)
    else:
        cache_status = "HIT (reused saved FAISS)"
        store, _ = cached_data
    t_preprocess = time.perf_counter() - t0

    # 2. Retrieval Agent
    t0 = time.perf_counter()
    retrieval_agent = RetrievalAgent(
        embedder=embedder,
        vector_store=store,
        frames=frames,
        top_k=int(top_k),
    )
    retrieved_frames = retrieval_agent.run(question)
    t_retrieval = time.perf_counter() - t0

    if not retrieved_frames:
        return "No relevant frames found.", "Status: UNVERIFIED", [], [], ""

    # 3. Vision Agent
    t0 = time.perf_counter()
    observations = models["vision_agent"].run(retrieved_frames)
    t_vision = time.perf_counter() - t0

    # 4. Reasoning Agent
    t0 = time.perf_counter()
    reasoning_result = models["reasoning_agent"].run(question, observations)
    t_reasoning = time.perf_counter() - t0

    # 5. Critic Agent
    t0 = time.perf_counter()
    verification = models["critic_agent"].run(reasoning_result)
    t_critic = time.perf_counter() - t0

    t_total = time.perf_counter() - t_start

    # Format outputs for UI
    badge = "VERIFIED" if verification["verified"] else "NEEDS REVIEW"
    critic_md = (
        f"**Critic Status:** `{badge}`  \n"
        f"**Evidence Coverage:** `{verification['evidence_coverage']:.1%}`  \n"
        f"**Unsupported Timestamps:** `{verification['unsupported_timestamps'] or 'None'}`"
    )

    gallery_items = [
        (f["image"], f"Frame {f['frame_id']} | t={f['timestamp_sec']}s | sim={f['score']:.3f}")
        for f in retrieved_frames
    ]

    timeline_rows = [
        [obs["frame_id"], f"{obs['timestamp_sec']}s", round(obs["score"], 4), obs["description"]]
        for obs in observations
    ]

    telemetry_md = (
        f"| Pipeline Stage | Latency (s) |\n"
        f"| :--- | :--- |\n"
        f"| Preprocessing + CLIP Cache (`{cache_status}`) | `{t_preprocess:.3f}s` |\n"
        f"| Retrieval Agent (FAISS) | `{t_retrieval:.3f}s` |\n"
        f"| Vision Agent (SmolVLM × {len(retrieved_frames)} frames) | `{t_vision:.3f}s` |\n"
        f"| Reasoning Agent (Qwen2.5) | `{t_reasoning:.3f}s` |\n"
        f"| Critic Agent | `{t_critic:.3f}s` |\n"
        f"| **Total End-to-End** | **`{t_total:.3f}s`** |"
    )

    return verification["answer"], critic_md, gallery_items, timeline_rows, telemetry_md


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
                cache_toggle = gr.Checkbox(label="Enable Embedding Cache", value=True)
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