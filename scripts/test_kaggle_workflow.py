import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from datasets import Video, load_dataset

from src.agents import AgentOrchestrator, RetrievalAgent
from src.metrics.gpu_profiler import GPUProfiler
from src.models import get_models
from src.pipeline import make_vlm_cache, prefix_cache_enabled, prepare_video

LETTERS = ["A", "B", "C", "D", "E"]


def load_test_videos(num_videos: int = 5, max_q: int = 3, out_dir: str = "data/nextqa_test"):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    ds = load_dataset("lmms-lab/NExTQA", "MC", split="validation", streaming=True)
    ds = ds.cast_column("video", Video(decode=False))

    grouped = defaultdict(list)
    for row in ds:
        vid = str(row.get("video_id", row.get("video", {}).get("path", "")))
        if len(grouped) >= num_videos and vid not in grouped:
            continue
        if len(grouped[vid]) >= max_q:
            if len(grouped) >= num_videos and all(len(v) >= max_q for v in grouped.values()):
                break
            continue

        mp4_path = Path(out_dir) / f"{vid}.mp4"
        if not mp4_path.exists():
            vinfo = row["video"]
            if vinfo.get("bytes"):
                mp4_path.write_bytes(vinfo["bytes"])
            else:
                continue

        options = [row[f"a{i}"] for i in range(5)]
        ans_idx = int(row["answer"])
        grouped[vid].append({
            "video_id": vid,
            "video_path": str(mp4_path),
            "question": row["question"],
            "options": options,
            "answer_letter": LETTERS[ans_idx],
            "answer_text": options[ans_idx],
        })

    items = [q for qs in grouped.values() for q in qs]
    print(f"Loaded {len(grouped)} videos ({len(items)} questions total).")
    return items


def format_mc_prompt(item: dict) -> str:
    opts = "\n".join(f"{LETTERS[i]}) {o}" for i, o in enumerate(item["options"]))
    return (
        f"{item['question']}\nChoices:\n{opts}\n"
        "Start your answer with the best option letter (A, B, C, D, or E), then explain briefly."
    )


def check_correct(pred: str, item: dict) -> bool:
    clean = pred.strip()
    m = re.match(r"^\s*(?:option\s*)?([A-E])\b", clean, re.IGNORECASE)
    if not m:
        m = re.search(r"\b([A-E])\)", clean)
    if m:
        return m.group(1).upper() == item["answer_letter"]
    return item["answer_text"].lower() in clean.lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--num-videos", type=int, default=5)
    parser.add_argument("--max-q", type=int, default=3)
    parser.add_argument("--output", default="results/kaggle_test_outputs.json")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    items = load_test_videos(num_videos=args.num_videos, max_q=args.max_q)

    models, model_load_sec = get_models(cfg)

    # One VLM cache for the whole run; each video gets its own key inside it
    vlm_cache = None

    profiler = GPUProfiler(device_index=0)
    profiler.start()

    logs = []
    latencies = []
    cold_latencies = []
    warm_latencies = []
    clip_hits = 0
    correct_count = 0
    verified_count = 0
    retries_total = 0
    stage_totals = defaultdict(float)
    llm_totals = defaultdict(float)

    t_all = time.perf_counter()

    for idx, item in enumerate(items, start=1):
        t0 = time.perf_counter()
        vpath = item["video_path"]

        # 1. Extract + Embedding Cache
        frames, store, is_clip_hit, timings = prepare_video(vpath, cfg, models.embedder)
        clip_hits += int(is_clip_hit)

        # 2. VLM cache key for this video (shared cache instance keeps run-wide stats)
        t_setup = time.perf_counter()
        vlm_cache, vlm_key = make_vlm_cache(vpath, cfg, models.vision_agent, vlm_cache=vlm_cache)
        timings["cache_setup"] = time.perf_counter() - t_setup
        vlm_hits_before = vlm_cache.stats.hits
        vlm_misses_before = vlm_cache.stats.misses

        # 3. Run Multi-Agent Orchestrator
        ret_agent = RetrievalAgent(models.embedder, store, frames, top_k=cfg["retrieval"]["top_k"])
        orchestrator = AgentOrchestrator(
            ret_agent, models.vision_agent, models.reasoning_agent, models.critic_agent,
            use_prefix_cache=prefix_cache_enabled(cfg),
        )
        res = orchestrator.run(format_mc_prompt(item), vlm_cache=vlm_cache, vlm_cache_key=vlm_key)
        timings.update(res.get("timings", {}))
        vlm_hits = vlm_cache.stats.hits - vlm_hits_before
        vlm_misses = vlm_cache.stats.misses - vlm_misses_before

        dt = time.perf_counter() - t0
        timings["total"] = dt
        for stage, seconds in timings.items():
            stage_totals[stage] += seconds
        for name, value in res["llm_stats"].items():
            llm_totals[name] += value
        latencies.append(dt)
        (warm_latencies if is_clip_hit else cold_latencies).append(dt)

        pred_ans = res.get("answer", "")
        is_correct = check_correct(pred_ans, item)
        is_verified = bool(res.get("verified", False))
        retries = int(res.get("retry_count", 0))

        correct_count += int(is_correct)
        verified_count += int(is_verified)
        retries_total += retries

        print("\n" + "-" * 70)
        print(f"[{idx}/{len(items)}] Video={item['video_id']} | CLIP_Hit={is_clip_hit} | Time={dt:.2f}s")
        print(f"Q: {item['question']}")
        print(f"Ground Truth: {item['answer_letter']}) {item['answer_text']}")
        print(f"Model Output: {pred_ans}")
        print(f"Correct={is_correct} | Critic_Verified={is_verified} | Coverage={res.get('evidence_coverage')} | Retries={retries}")

        logs.append({
            "video_id": item["video_id"],
            "question": item["question"],
            "ground_truth": f"{item['answer_letter']}) {item['answer_text']}",
            "model_answer": pred_ans,
            "correct": is_correct,
            "verified": is_verified,
            "evidence_coverage": res.get("evidence_coverage"),
            "retries": retries,
            "clip_cache_hit": is_clip_hit,
            "vlm_cache_hits": vlm_hits,
            "vlm_cache_misses": vlm_misses,
            "llm_stats": {k: round(v, 3) for k, v in res["llm_stats"].items()},
            "latency_sec": round(dt, 3),
            "timings": {k: round(v, 3) for k, v in timings.items()},
        })

    total_time = time.perf_counter() - t_all
    gpu_stats = profiler.stop()
    n = len(items)

    summary = {
        "num_questions": n,
        "model_load_sec": round(model_load_sec, 2),
        "total_time_sec": round(total_time, 2),
        "avg_latency_sec": round(float(np.mean(latencies)), 2),
        "p95_latency_sec": round(float(np.percentile(latencies, 95)), 2),
        "cold_avg_sec": round(float(np.mean(cold_latencies)), 2) if cold_latencies else 0.0,
        "warm_avg_sec": round(float(np.mean(warm_latencies)), 2) if warm_latencies else 0.0,
        "throughput_qpm": round((n / total_time) * 60.0, 2),
        "accuracy_pct": round((correct_count / n) * 100.0, 1),
        "clip_cache_hit_rate": round(clip_hits / n, 3),
        "critic_verified_rate": round(verified_count / n, 3),
        "avg_retries_per_query": round(retries_total / n, 2),
        "vlm_cache_hits": vlm_cache.stats.hits if vlm_cache else 0,
        "vlm_cache_misses": vlm_cache.stats.misses if vlm_cache else 0,
        "vlm_cache_hit_rate": round(vlm_cache.stats.hit_rate, 3) if vlm_cache else 0.0,
        "prefix_tokens_reused_rate": round(
            llm_totals["reused_tokens"] / max(llm_totals["prompt_tokens"], 1), 3
        ),
        "avg_prefill_sec": round(llm_totals["prefill_sec"] / n, 3),
        "avg_decode_sec": round(llm_totals["decode_sec"] / n, 3),
        "avg_stage_sec": {k: round(v / n, 3) for k, v in stage_totals.items()},
        **gpu_stats,
        "outputs": logs,
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("KAGGLE WORKFLOW SUMMARY")
    print("=" * 70)
    for k, v in summary.items():
        if k != "outputs":
            print(f"  {k:28s}: {v}")
    print(f"Full outputs saved to: {out_path}")


if __name__ == "__main__":
    main()