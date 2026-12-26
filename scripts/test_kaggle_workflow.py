import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from datasets import Video, load_dataset

from src.agents import CriticAgent, ReasoningAgent, RetrievalAgent, VisionAgent
from src.cache.embedding_cache import EmbeddingCache
from src.metrics.gpu_profiler import GPUProfiler
from src.preprocessing.embedder import CLIPEmbedder
from src.preprocessing.vector_store import FaissVectorStore, FrameMetadata
from src.preprocessing.video_loader import extract_frames

try:
    from src.agents.orchestrator import LangGraphOrchestrator as OrchestratorCls
except ImportError:
    from src.agents.orchestrator import AgentOrchestrator as OrchestratorCls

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

    print("Loading CLIP, VisionAgent, ReasoningAgent, and CriticAgent on GPU...")
    embedder = CLIPEmbedder(
        model_name=cfg["clip"]["model_name"],
        pretrained=cfg["clip"]["pretrained"],
        device=cfg["clip"]["device"],
    )
    vision_agent = VisionAgent()
    reasoning_agent = ReasoningAgent()
    critic_agent = CriticAgent()
    emb_cache = EmbeddingCache(cfg["cache"]["cache_dir"])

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

    t_all = time.perf_counter()

    for idx, item in enumerate(items, start=1):
        t0 = time.perf_counter()
        vpath = item["video_path"]

        # 1. Extract + Embedding Cache
        frames = extract_frames(vpath, cfg["video"]["sample_fps"], cfg["video"]["max_frames"])
        cpath = emb_cache.get_cache_path(
            vpath, cfg["video"]["sample_fps"], cfg["video"]["max_frames"],
            cfg["clip"]["model_name"], cfg["clip"]["pretrained"],
        )
        cached = emb_cache.load(cpath) if cfg["cache"]["enabled"] else None
        if cached is None:
            is_clip_hit = False
            embs = embedder.encode_images([f.image for f in frames], batch_size=cfg["clip"]["batch_size"])
            store = FaissVectorStore(dim=embs.shape[1])
            store.add(embs, [FrameMetadata(f.frame_id, f.timestamp_sec) for f in frames])
            if cfg["cache"]["enabled"]:
                emb_cache.save(cpath, store, embs)
        else:
            is_clip_hit = True
            clip_hits += 1
            store, _ = cached

        # 2. Run Multi-Agent Orchestrator
        ret_agent = RetrievalAgent(embedder, store, frames, top_k=cfg["retrieval"]["top_k"])
        orchestrator = OrchestratorCls(ret_agent, vision_agent, reasoning_agent, critic_agent)
        res = orchestrator.run(format_mc_prompt(item))

        dt = time.perf_counter() - t0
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
            "latency_sec": round(dt, 3),
        })

    total_time = time.perf_counter() - t_all
    gpu_stats = profiler.stop()
    n = len(items)

    summary = {
        "num_questions": n,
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