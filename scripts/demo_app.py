from html import escape
from pathlib import Path

import gradio as gr

from src.models import get_audio_models, get_models, load_config
from src.pipeline import answer_question


CONFIG = load_config("configs/default.yaml")


CSS = """
.header h1 { margin-bottom: 0.2rem; }
.header p { margin-top: 0; opacity: 0.8; }
.flow { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 6px 0 2px; }
.flow span.step { padding: 2px 10px; border-radius: 999px; font-size: 0.82rem;
                  border: 1px solid rgba(99, 102, 241, 0.45); background: rgba(99, 102, 241, 0.10); }
.flow span.arrow { opacity: 0.5; }
.badges { display: flex; flex-wrap: wrap; gap: 8px; margin: 2px 0 4px; }
.badge { padding: 4px 12px; border-radius: 999px; font-size: 0.85rem; font-weight: 600;
         border: 1px solid transparent; }
.badge.ok   { background: rgba(34, 197, 94, 0.14);  border-color: rgba(34, 197, 94, 0.5); }
.badge.warn { background: rgba(245, 158, 11, 0.14); border-color: rgba(245, 158, 11, 0.55); }
.badge.bad  { background: rgba(239, 68, 68, 0.14);  border-color: rgba(239, 68, 68, 0.5); }
.badge.info { background: rgba(99, 102, 241, 0.12); border-color: rgba(99, 102, 241, 0.45); }
.answer-card { border: 1px solid rgba(99, 102, 241, 0.35); border-radius: 12px; padding: 4px 16px;
               min-height: 90px; }
.hint { font-size: 0.85rem; opacity: 0.75; }
"""

HEADER = """
<div class="header">
  <h1>AgentCache · Multimodal Video QA</h1>
  <p>Ask about what is <b>seen</b>, what is <b>heard</b>, or both. Upload a video (with or without sound) or an audio file.</p>
  <div class="flow">
    <span class="step">Probe</span><span class="arrow">→</span>
    <span class="step">Router</span><span class="arrow">→</span>
    <span class="step">SEE: CLIP + SmolVLM</span><span class="arrow">∥</span>
    <span class="step">HEAR: Whisper + bge</span><span class="arrow">→</span>
    <span class="step">Merge timeline</span><span class="arrow">→</span>
    <span class="step">Qwen</span><span class="arrow">→</span>
    <span class="step">Critic</span>
  </div>
</div>
"""

EXAMPLE_QUESTIONS = [
    ["What happens in the video, in order?"],
    ["What did they say?"],
    ["What color are the people wearing?"],
    ["What is said while the person is holding something?"],
]


def _normalize_path(file_input) -> str | None:
    if file_input is None:
        return None
    if isinstance(file_input, dict):
        return file_input.get("path") or file_input.get("name")
    return str(file_input)


def _badge(text, kind="info"):
    return f'<span class="badge {kind}">{escape(text)}</span>'


def _status_html(result, used):
    """One row of colored badges summarising the run."""
    timings, media = result["timings"], result["media"]
    badges = [_badge(f"⏱ {timings['total']:.1f}s total", "info")]

    route_label = " + ".join(
        {"visual": "👁 SEE", "audio": "🔊 HEAR"}[name] for name in used
    ) or "no evidence"
    badges.append(_badge(f"Router: {route_label}", "info"))

    if not result["timeline"]:
        badges.append(_badge("✗ No evidence found", "bad"))
    elif result.get("needs_retry"):
        badges.append(_badge("✗ Critic: unsupported claims", "bad"))
    elif result.get("low_coverage"):
        badges.append(_badge(f"⚠ Low evidence overlap ({result['evidence_coverage']:.0%})", "warn"))
    else:
        badges.append(_badge(f"✓ Verified ({result['evidence_coverage']:.0%} overlap)", "ok"))

    retries = result.get("retry_count", 0)
    badges.append(_badge(f"↻ {retries} retr{'y' if retries == 1 else 'ies'}", "ok" if retries == 0 else "warn"))

    if media["has_video"] and "visual" in used:
        hits, misses = result["vlm_cache_hits"], result["vlm_cache_misses"]
        badges.append(_badge(f"Frames cached {hits}/{hits + misses}", "ok" if misses == 0 else "info"))
    if result["audio"] is not None:
        hit = result["audio"]["transcript_cache_hit"]
        badges.append(_badge(f"Transcript {'cached' if hit else 'new'}", "ok" if hit else "info"))

    llm = result["llm_stats"]
    if llm["prompt_tokens"]:
        badges.append(_badge(f"KV reuse {llm['reused_tokens']}/{llm['prompt_tokens']} tokens", "info"))

    return f'<div class="badges">{"".join(badges)}</div>'


def _latency_table(result, used):
    """Only the stages that ran for this file."""
    timings, media, audio = result["timings"], result["media"], result["audio"]
    llm = result["llm_stats"]
    label = lambda hit: "cached" if hit else "computed"  # noqa: E731

    rows = [("Model load (first question only)", timings["model_load"])]
    if media["has_video"]:
        rows += [
            ("Frame extraction", timings["frame_extract"]),
            (f"CLIP embeddings ({label(result['embedding_cache_hit'])})", timings["clip"]),
        ]
    if audio is not None:
        rows += [
            (f"Whisper transcript ({label(audio['transcript_cache_hit'])})", timings["transcribe"]),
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
        (f"Reasoning Agent (Qwen2.5, {llm['calls']} call(s))", timings["reasoning"]),
        (f"↳ Reading prompts ({llm['reused_tokens']} of {llm['prompt_tokens']} tokens reused)", llm["prefill_sec"]),
        (f"↳ Writing answers ({llm['generated_tokens']} tokens)", llm["decode_sec"]),
        ("Critic Agent", timings["critic"]),
    ]
    return (
        "| Pipeline Stage | Latency |\n| :--- | ---: |\n"
        + "".join(f"| {name} | `{seconds:.2f}s` |\n" for name, seconds in rows)
        + f"| **Total End-to-End** | **`{timings['total']:.2f}s`** |"
    )


def run_demo_query(video_input, audio_input, question: str, use_cache: bool, top_k: int):
    media_path = _normalize_path(video_input) or _normalize_path(audio_input)
    if not media_path:
        return "*Upload a video or an audio file first.*", "", [], [], "", ""
    if not question or not question.strip():
        return "*Type a question first.*", "", [], [], "", ""

    # Same code path as the CLI: probe -> visual and/or audio prep -> agents
    result = answer_question(
        media_path, question, CONFIG, use_cache=use_cache, top_k=int(top_k)
    )

    route = result.get("route") or {}
    used = [name for name in ("visual", "audio") if route.get(f"use_{name}")]
    status = _status_html(result, used) + (
        f'<div class="hint">Router: {escape(route.get("reason", ""))}</div>'
    )

    observations = result["timeline"]
    frame_images = result["frame_images"]
    gallery_items = [
        (frame_images[obs["frame_id"]], f"t={obs['timestamp_sec']}s · sim {obs['score']:.2f}")
        for obs in observations
        if obs.get("modality") == "visual"
    ]

    timeline_rows = [
        [
            "🔊 HEAR" if obs.get("modality") == "audio" else "👁 SEE",
            (
                f"{obs['timestamp_sec']}–{obs['end_sec']}s"
                if obs.get("modality") == "audio"
                else f"{obs['timestamp_sec']}s"
            ),
            round(obs["score"], 3),
            obs["description"],
        ]
        for obs in observations
    ]

    transcript_text = ""
    if result["audio"] is not None:
        transcript_text = "\n".join(
            f"[{s.start_sec:6.2f}–{s.end_sec:6.2f}s] {s.text}"
            for s in result["audio"]["transcript"]
        ) or "(no speech found)"
    elif result["media"]["has_audio"]:
        transcript_text = "(audio is turned off in configs/default.yaml)"
    else:
        transcript_text = "(this file has no audio track)"

    return (
        result["answer"],
        status,
        gallery_items,
        timeline_rows,
        transcript_text,
        _latency_table(result, used),
    )


with gr.Blocks(title="AgentCache Demo") as demo:
    gr.HTML(HEADER)

    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=320):
            with gr.Tabs():
                with gr.Tab("🎬 Video"):
                    video_in = gr.Video(label="Video (.mp4), with or without sound", height=260)
                with gr.Tab("🎧 Audio"):
                    audio_in = gr.Audio(
                        label="Audio (.wav / .mp3 / .m4a)", type="filepath", sources=["upload"]
                    )
            gr.HTML('<div class="hint">If both are uploaded, the video is used.</div>')

            question_in = gr.Textbox(
                label="Question",
                placeholder="e.g. What did they say to add to the water?",
                lines=2,
            )
            gr.Examples(examples=EXAMPLE_QUESTIONS, inputs=[question_in], label="Try a question")

            with gr.Accordion("Advanced", open=False):
                cache_toggle = gr.Checkbox(
                    label="Use caches (CLIP + VLM + transcript + prefix KV)", value=True
                )
                topk_slider = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Frames to retrieve (top-k)")

            with gr.Row():
                submit_btn = gr.Button("Ask", variant="primary", scale=3)
                clear_btn = gr.ClearButton(value="Clear", scale=1)

            sample_path = Path("data/sample_synthetic.mp4")
            if sample_path.exists():
                gr.Examples(
                    examples=[[str(sample_path), "What appears after the green forest?"]],
                    inputs=[video_in, question_in],
                    label="Sample video",
                )

        with gr.Column(scale=3, min_width=420):
            gr.Markdown("### Answer")
            answer_out = gr.Markdown("*Your answer will appear here.*", elem_classes="answer-card")
            status_out = gr.HTML()

            with gr.Tabs():
                with gr.Tab("Evidence timeline"):
                    timeline_out = gr.Dataframe(
                        headers=["Type", "Time", "Score", "Evidence"],
                        column_widths=["12%", "14%", "10%", "64%"],
                        wrap=True,
                        interactive=False,
                    )
                with gr.Tab("Keyframes"):
                    gallery_out = gr.Gallery(columns=5, height="auto", show_label=False)
                with gr.Tab("Transcript"):
                    transcript_out = gr.Textbox(lines=10, show_label=False, interactive=False)
                with gr.Tab("Latency"):
                    telemetry_out = gr.Markdown()

    outputs = [answer_out, status_out, gallery_out, timeline_out, transcript_out, telemetry_out]

    submit_btn.click(
        fn=run_demo_query,
        inputs=[video_in, audio_in, question_in, cache_toggle, topk_slider],
        outputs=outputs,
    )
    question_in.submit(
        fn=run_demo_query,
        inputs=[video_in, audio_in, question_in, cache_toggle, topk_slider],
        outputs=outputs,
    )
    clear_btn.add([video_in, audio_in, question_in] + outputs)


if __name__ == "__main__":
    # Load every model before the page opens, so the first question is not the slow one
    get_models(CONFIG)
    if CONFIG.get("audio", {}).get("enabled", True):
        get_audio_models(CONFIG)

    # Set share=True when running on Kaggle/Colab to get a public browser link
    demo.launch(
        share=False,
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="violet"),
        css=CSS,
    )
