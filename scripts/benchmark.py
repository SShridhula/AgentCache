"""Time the pipeline in three situations on one video or audio file.

1. cold:         no caches for this video (first question ever)
2. new_question: caches exist, different question (realistic follow-up)
3. repeat:       exact same question as the cold run

Models are loaded once before timing, so model load is reported on its own
line and is not counted in any run. Pass --no-prefix-cache to measure without
Qwen's prefix KV cache; the CLIP, VLM and transcript caches stay on.
"""

import argparse
import json
import shutil
from pathlib import Path

from src.cache.embedding_cache import EmbeddingCache
from src.models import get_models, load_config
from src.pipeline import make_vlm_cache, run_pipeline
from src.preprocessing.video_loader import compute_video_hash


STAGES = [
    "frame_extract", "clip", "cache_setup", "transcribe", "audio_embed",
    "routing", "retrieval", "vision", "audio_retrieval",
    "reasoning", "critic", "total",
]


def clear_video_caches(video_path, config, vision_agent):
    """Delete this file's CLIP, VLM description and transcript caches."""
    emb_cache = EmbeddingCache(config["cache"]["cache_dir"])
    emb_path = emb_cache.get_cache_path(
        video_path=video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"],
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"]["pretrained"],
    )
    if emb_path.exists():
        shutil.rmtree(emb_path)

    vlm_cache, key = make_vlm_cache(video_path, config, vision_agent)
    vlm_cache.clear(key)

    # Imported here so visual-only setups do not need the audio packages
    from src.cache.transcript_cache import TranscriptCache
    TranscriptCache(config["cache"]["cache_dir"]).clear(compute_video_hash(video_path))


def benchmark(
    video_path, question, followup, config_path, output=None, prefix_cache=True
):
    config = load_config(config_path)
    models, load_time = get_models(config)

    clear_video_caches(video_path, config, models.vision_agent)
    models.reasoning_agent.prefix_cache.clear()

    runs = {}
    for name, q in [
        ("cold", question),
        ("new_question", followup),
        ("repeat", question),
    ]:
        print(f"\n--- {name} run ---")
        result = run_pipeline(
            video_path, q, config_path, models=models, verbose=False,
            prefix_cache=prefix_cache,
        )
        runs[name] = {
            "question": q,
            "answer": result["answer"],
            "retries": result.get("retry_count", 0),
            "embedding_cache_hit": result["embedding_cache_hit"],
            "vlm_cache_hits": result["vlm_cache_hits"],
            "vlm_cache_misses": result["vlm_cache_misses"],
            "transcript_cache_hit": (result["audio"] or {}).get("transcript_cache_hit"),
            "route": result.get("route"),
            "llm_stats": {k: round(v, 3) for k, v in result["llm_stats"].items()},
            "timings": {k: round(v, 3) for k, v in result["timings"].items()},
        }

    print("\n" + "=" * 62)
    print("BENCHMARK RESULTS (seconds)")
    print("=" * 62)
    print(f"Model load (once per process): {load_time:.2f}s")
    print("(Whisper's first load is inside the cold run's model_load)\n")
    print(f"{'stage':14s}" + "".join(f"{n:>16s}" for n in runs))
    for stage in ["model_load"] + STAGES:
        if not any(r["timings"].get(stage) for r in runs.values()):
            continue  # stage did not run for this file (e.g. no audio)
        print(
            f"{stage:14s}"
            + "".join(f"{r['timings'].get(stage, 0.0):16.2f}" for r in runs.values())
        )
    for label, key in [("  qwen read", "prefill_sec"), ("  qwen write", "decode_sec")]:
        print(
            f"{label:14s}"
            + "".join(f"{r['llm_stats'][key]:16.2f}" for r in runs.values())
        )
    print(
        f"{'tokens reused':14s}"
        + "".join(
            f"{str(r['llm_stats']['reused_tokens']) + '/' + str(r['llm_stats']['prompt_tokens']):>16s}"
            for r in runs.values()
        )
    )
    print(
        f"{'route':14s}"
        + "".join(
            f"{'+'.join(k[4:] for k in ('use_visual', 'use_audio') if (r['route'] or {}).get(k)):>16s}"
            for r in runs.values()
        )
    )
    print(f"{'retries':14s}" + "".join(f"{r['retries']:16d}" for r in runs.values()))
    print(
        f"{'vlm hits/miss':14s}"
        + "".join(
            f"{str(r['vlm_cache_hits']) + '/' + str(r['vlm_cache_misses']):>16s}"
            for r in runs.values()
        )
    )

    cold = runs["cold"]["timings"]["total"]
    for name in ("new_question", "repeat"):
        warm = runs[name]["timings"]["total"]
        if warm > 0:
            print(f"\nSpeedup cold -> {name}: {cold / warm:.2f}x")

    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "model_load_sec": round(load_time, 3),
                    "prefix_cache": prefix_cache,
                    "runs": runs,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved results to {out_path}")

    return runs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True, help="Video or audio file")
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--followup",
        default="What objects are visible at the end of the video?",
        help="Different question used for the new_question run",
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--output", default="results/benchmark.json")
    parser.add_argument("--no-prefix-cache", action="store_true")

    args = parser.parse_args()

    benchmark(
        args.video,
        args.question,
        args.followup,
        args.config,
        args.output,
        prefix_cache=not args.no_prefix_cache,
    )
