"""Evaluate AgentCache on Video-MME: accuracy and speed under several settings.

Video-MME (lmms-lab/Video-MME on Hugging Face) has 900 videos with audio and
2,700 four-choice questions, 3 per video, split into short (< 2 min),
medium and long videos. Chance accuracy is 25%.

Settings (each starts with its own empty cache folder, so none is sped up
by work an earlier setting did):
  visual   frames only (audio off), caches on        -> baseline
  router   frames + speech, keyword router, caches on -> what audio adds
  both     frames + speech always (no router)         -> audio without the router
  nocache  same as router, every cache off            -> what caching saves

The default run is small on purpose: 20 short videos (60 questions) picked
evenly across the whole benchmark, so every domain is represented, and
nocache (a speed measurement) on only 5 of them. Videos are pulled one by one
out of the dataset's 5 GB zip files, so only the chosen ones are downloaded
(about 10 MB each). Results are written per question as they finish;
rerunning the same command continues where it stopped.

Example (Kaggle GPU):
  python -m scripts.eval_videomme                      # 20 videos, about 0.2 GB
  python -m scripts.eval_videomme --reasoning-model Qwen/Qwen2.5-3B-Instruct
  python -m scripts.eval_videomme --num-videos 50      # tighter accuracy numbers
  python -m scripts.eval_videomme --answer-mode generate   # old way: read the letter from text
"""

import argparse
import copy
import json
import re
import shutil
import statistics
import time
import zipfile
from collections import defaultdict
from pathlib import Path

from src.metrics.gpu_profiler import GPUProfiler
from src.models import get_audio_models, get_models, load_config
from src.pipeline import answer_question


REPO = "lmms-lab/Video-MME"
QUESTIONS_FILE = "videomme/test-00000-of-00001.parquet"
LETTERS = "ABCD"

SETTINGS = {
    "visual": dict(audio=False, cache=True, force_both=False,
                   desc="Frames only (audio off), caches on"),
    "router": dict(audio=True, cache=True, force_both=False,
                   desc="Frames + speech, keyword router, caches on"),
    "both": dict(audio=True, cache=True, force_both=True,
                 desc="Frames + speech on every question, caches on"),
    "nocache": dict(audio=True, cache=False, force_both=False,
                    desc="Frames + speech, keyword router, all caches off"),
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_questions(duration, num_videos, offset=0):
    """num_videos videos of one duration, evenly spaced over the sorted ids
    (the ids are grouped by domain, so the first N would cover few topics),
    with all their questions. offset shifts the picks to get a new sample."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, QUESTIONS_FILE, repo_type="dataset")
    df = pd.read_parquet(path)
    df = df[df["duration"] == duration].sort_values(["video_id", "question_id"])

    all_ids = list(dict.fromkeys(df["videoID"]))
    num_videos = min(num_videos, len(all_ids))
    step = len(all_ids) / num_videos
    video_ids = [all_ids[(int(i * step) + offset) % len(all_ids)] for i in range(num_videos)]
    df = df[df["videoID"].isin(video_ids)]

    return [
        {
            "question_id": row.question_id,
            "videoID": row.videoID,
            "task_type": row.task_type,
            "domain": row.domain,
            "question": row.question,
            "options": list(row.options),
            "answer": row.answer,
        }
        for row in df.itertuples()
    ]


def build_zip_map(data_dir, fs):
    """videoID -> [zip path, member name]. Reads only each zip's index."""
    path = data_dir / "zip_map.json"
    if path.exists():
        return json.loads(path.read_text())

    print("Indexing the Video-MME zip files (reads only their file lists)...")
    zip_map = {}
    zips = sorted(
        name for name in fs.ls(f"datasets/{REPO}", detail=False)
        if "videos_chunked" in name and name.endswith(".zip")
    )
    for name in zips:
        with fs.open(name, "rb") as f:
            for info in zipfile.ZipFile(f).infolist():
                if info.filename.endswith(".mp4"):
                    zip_map[Path(info.filename).stem] = [name, info.filename]

    data_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(zip_map))
    print(f"Indexed {len(zip_map)} videos in {len(zips)} zip files.")
    return zip_map


def fetch_videos(video_ids, data_dir):
    """Download only the needed .mp4 files. Returns {videoID: path}."""
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    video_dir = data_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    paths = {v: video_dir / f"{v}.mp4" for v in video_ids}
    missing = [v for v, p in paths.items() if not (p.exists() and p.stat().st_size > 0)]
    if missing:
        zip_map = build_zip_map(data_dir, fs)
        by_zip = defaultdict(list)
        for v in missing:
            if v in zip_map:
                by_zip[zip_map[v][0]].append(v)
            else:
                print(f"  {v}: not found in any zip, skipping")

        start = time.perf_counter()
        print(f"Downloading {len(missing)} videos from {len(by_zip)} zip files...")
        for zip_path, ids in sorted(by_zip.items()):
            for attempt in range(3):
                try:
                    with fs.open(zip_path, "rb", block_size=8 * 2 ** 20) as f, zipfile.ZipFile(f) as z:
                        for v in ids:
                            if paths[v].exists():
                                continue
                            part = paths[v].with_suffix(".part")
                            with z.open(zip_map[v][1]) as src, part.open("wb") as dst:
                                shutil.copyfileobj(src, dst, 8 * 2 ** 20)
                            part.rename(paths[v])
                    break
                except Exception as exc:  # network hiccups: retry this zip
                    print(f"  {Path(zip_path).name}: attempt {attempt + 1} failed ({exc})")
        size_gb = sum(p.stat().st_size for p in paths.values() if p.exists()) / 1e9
        print(f"Videos ready: {size_gb:.2f} GB in {time.perf_counter() - start:.0f}s")

    return {v: p for v, p in paths.items() if p.exists()}


# ---------------------------------------------------------------------------
# Prompt and answer checking
# ---------------------------------------------------------------------------

def format_prompt(item):
    options = "\n".join(item["options"])
    return (
        f"{item['question']}\nOptions:\n{options}\n"
        "Answer with the option letter (A, B, C, or D) first, then explain briefly."
    )


def parse_letter(answer, options):
    """Return the chosen letter, or None if the answer names no option."""
    text = answer.strip()

    # "C", "C.", "(C)", "C)", "C: ..." at the start
    m = re.match(r"^\W*\(?([A-D])(?:\s*[\.\):]|\s*$)", text)
    if m:
        return m.group(1)

    # "C  The evidence...", "B 4": a lone B, C or D can only be an option.
    # "A" also needs a line break or two spaces after it, because
    # "A man walks..." starts with the article, not option A.
    m = re.match(r"^\W*([B-D])\s+\S|^\W*(A)(?:\n|\s{2,})", text)
    if m:
        return m.group(1) or m.group(2)

    m = re.search(r"\b(?:answer|option|choice)\s*(?:is|:)?\s*\(?([A-D])\b", text, re.I)
    if m:
        return m.group(1).upper()

    # Fall back to the option text itself, if exactly one appears
    lowered = text.lower()
    hits = [
        LETTERS[i] for i, option in enumerate(options)
        if (body := re.sub(r"^[A-D]\.\s*", "", option).strip(" .").lower())
        and len(body) > 3 and body in lowered
    ]
    return hits[0] if len(hits) == 1 else None


# ---------------------------------------------------------------------------
# Running one setting
# ---------------------------------------------------------------------------

def setting_config(base_config, name, out_dir):
    s = SETTINGS[name]
    cfg = copy.deepcopy(base_config)
    cfg["audio"]["enabled"] = s["audio"]
    cfg["audio"]["force_both"] = s["force_both"]
    cfg["cache"]["enabled"] = s["cache"]
    # A separate, initially empty cache per setting keeps the comparison fair
    cfg["cache"]["cache_dir"] = str(out_dir / f"cache_{name}")
    return cfg


def read_log(path):
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["question_id"]] = row
    return rows


def run_setting(name, items, videos, base_config, models, out_dir, max_videos=None,
                answer_mode="score"):
    cfg = setting_config(base_config, name, out_dir)
    if max_videos:
        keep = list(dict.fromkeys(it["videoID"] for it in items))[:max_videos]
        items = [it for it in items if it["videoID"] in keep]
    log_path = out_dir / f"{name}.jsonl"
    done = read_log(log_path)
    todo = [it for it in items if it["question_id"] not in done and it["videoID"] in videos]

    print("\n" + "=" * 78)
    print(f"SETTING {name}: {SETTINGS[name]['desc']}")
    print(f"{len(done)} questions already done, {len(todo)} to run")
    print("=" * 78)

    if cfg["audio"]["enabled"]:
        get_audio_models(cfg)  # load Whisper before timing starts
    models.reasoning_agent.prefix_cache.clear()

    # A video's first question pays for frames, CLIP, Whisper and new VLM
    # descriptions; later questions on it can reuse the caches
    seen_videos = {row["videoID"] for row in done.values()}
    correct_so_far = sum(row["correct"] for row in done.values())

    profiler = GPUProfiler(device_index=0)
    profiler.start()

    with log_path.open("a", encoding="utf-8") as log:
        for i, item in enumerate(todo, start=1):
            first_for_video = item["videoID"] not in seen_videos
            seen_videos.add(item["videoID"])

            start = time.perf_counter()
            if answer_mode == "score":
                # Qwen scores the option letters; retrieval and the router read
                # the bare question
                question, options = item["question"], item["options"]
            else:
                # Qwen writes an answer and parse_letter reads the letter from it
                question, options = format_prompt(item), None
            try:
                result = answer_question(
                    videos[item["videoID"]], question, cfg,
                    models=models, use_cache=SETTINGS[name]["cache"],
                    # The router reads the bare question: the prompt's options and
                    # "explain briefly" would otherwise look like audio words
                    route_text=item["question"],
                    options=options,
                )
                error = None
            except Exception as exc:  # keep going; the row records the error
                result, error = None, f"{type(exc).__name__}: {exc}"
            latency = time.perf_counter() - start

            if result is None:
                row = {"question_id": item["question_id"], "videoID": item["videoID"],
                       "task_type": item["task_type"], "setting": name, "error": error,
                       "correct": False, "parsed": False, "first_for_video": first_for_video,
                       "latency_sec": round(latency, 3)}
            else:
                pred = result.get("choice") or parse_letter(result["answer"], item["options"])
                route = result.get("route") or {}
                audio = result.get("audio") or {}
                row = {
                    "question_id": item["question_id"],
                    "videoID": item["videoID"],
                    "task_type": item["task_type"],
                    "setting": name,
                    "answer_letter": item["answer"],
                    "pred_letter": pred,
                    "parsed": pred is not None,
                    "correct": pred == item["answer"],
                    "first_for_video": first_for_video,
                    "latency_sec": round(latency, 3),
                    "used_visual": bool(route.get("use_visual")),
                    "used_audio": bool(route.get("use_audio")),
                    "has_speech": result["media"]["has_speech"],
                    "retries": result.get("retry_count", 0),
                    "verified": bool(result.get("verified")),
                    "embedding_cache_hit": result.get("embedding_cache_hit"),
                    "vlm_cache_hits": result["vlm_cache_hits"],
                    "vlm_cache_misses": result["vlm_cache_misses"],
                    "transcript_cache_hit": audio.get("transcript_cache_hit"),
                    "llm_stats": {k: round(v, 3) for k, v in result["llm_stats"].items()},
                    "timings": {k: round(v, 3) for k, v in result["timings"].items()},
                    "model_answer": result["answer"][:500],
                    "option_probs": result.get("option_probs"),
                }

            log.write(json.dumps(row) + "\n")
            log.flush()

            correct_so_far += row["correct"]
            n_done = len(done) + i
            print(
                f"[{name} {n_done}/{len(items)}] {item['question_id']} "
                f"{'✓' if row['correct'] else '✗'} pred={row.get('pred_letter')} gold={item['answer']} "
                f"{latency:5.1f}s {'(1st q)' if first_for_video else ''} "
                f"| running acc {correct_so_far / n_done:.1%}"
                + (f" | ERROR {error}" if error else "")
            )

    gpu = profiler.stop()
    return list(read_log(log_path).values()), gpu


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def _mean(values):
    values = list(values)
    return round(statistics.fmean(values), 3) if values else None


def _pct(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return round(values[lo] + (values[hi] - values[lo]) * (k - lo), 3)


def summarize(rows):
    ok = [r for r in rows if not r.get("error")]
    lat = [r["latency_sec"] for r in ok]
    first = [r["latency_sec"] for r in ok if r["first_for_video"]]
    follow = [r["latency_sec"] for r in ok if not r["first_for_video"]]
    vlm_hits = sum(r["vlm_cache_hits"] for r in ok)
    vlm_total = vlm_hits + sum(r["vlm_cache_misses"] for r in ok)
    prompt_tokens = sum(r["llm_stats"]["prompt_tokens"] for r in ok)
    reused_tokens = sum(r["llm_stats"]["reused_tokens"] for r in ok)

    stage_names = sorted({k for r in ok for k in r["timings"]})
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task_type"]].append(r["correct"])

    return {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4) if rows else None,
        "answer_parsed_rate": round(sum(r["parsed"] for r in rows) / len(rows), 4) if rows else None,
        "latency_mean_sec": _mean(lat),
        "latency_p50_sec": _pct(lat, 50),
        "latency_p95_sec": _pct(lat, 95),
        "first_question_mean_sec": _mean(first),
        "follow_up_mean_sec": _mean(follow),
        "vlm_cache_hit_rate": round(vlm_hits / vlm_total, 3) if vlm_total else None,
        "kv_tokens_reused_rate": round(reused_tokens / prompt_tokens, 3) if prompt_tokens else None,
        "avg_retries": _mean(r["retries"] for r in ok),
        "used_audio_rate": _mean(float(r["used_audio"]) for r in ok),
        "speech_found_rate": _mean(float(r["has_speech"]) for r in ok),
        "stage_mean_sec": {s: _mean(r["timings"].get(s, 0.0) for r in ok) for s in stage_names},
        "accuracy_by_task": {
            task: round(sum(v) / len(v), 3) for task, v in sorted(by_task.items())
        },
    }


def _fmt(value, kind):
    if value is None:
        return "–"
    if kind == "pct":
        return f"{value:.1%}"
    if kind == "sec":
        return f"{value:.2f}s"
    return str(value)


def report(summaries, meta):
    names = list(summaries)
    lines = [
        f"# Video-MME results ({meta['duration']} videos)",
        "",
        f"{meta['num_videos']} videos, {meta['num_questions']} questions, 4 choices "
        f"(chance = 25%). Models: SmolVLM-500M, {meta['reasoning_model']}, CLIP ViT-B/32, "
        f"Whisper {meta['whisper']}, bge-small. GPU: {meta['gpu']}.",
        "",
        f"Answers: {meta['answer_mode_desc']}. Frames per question: up to "
        f"{meta['top_k']} picked by CLIP + {meta['uniform_frames']} spread evenly over the video.",
        "",
        "| Setting | Accuracy | Mean latency | p95 | 1st question / video | Follow-ups | VLM cache hits | KV tokens reused | Used audio | Retries |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        s = summaries[name]
        lines.append(
            f"| **{name}**: {SETTINGS[name]['desc']} | {_fmt(s['accuracy'], 'pct')} | "
            f"{_fmt(s['latency_mean_sec'], 'sec')} | {_fmt(s['latency_p95_sec'], 'sec')} | "
            f"{_fmt(s['first_question_mean_sec'], 'sec')} | {_fmt(s['follow_up_mean_sec'], 'sec')} | "
            f"{_fmt(s['vlm_cache_hit_rate'], 'pct')} | {_fmt(s['kv_tokens_reused_rate'], 'pct')} | "
            f"{_fmt(s['used_audio_rate'], 'pct')} | {_fmt(s['avg_retries'], '')} |"
        )

    lines += ["", "## Headline comparisons", ""]
    if "visual" in summaries:
        base = summaries["visual"]["accuracy"]
        for name in ("router", "both"):
            if name in summaries:
                gain = summaries[name]["accuracy"] - base
                lines.append(f"- **Audio adds {gain * 100:+.1f} points** ({name} vs visual): "
                             f"{base:.1%} → {summaries[name]['accuracy']:.1%}")
    if "nocache" in summaries and "router_on_nocache_videos" in meta:
        # Same videos and questions as nocache, so the comparison is fair
        cold, warm = summaries["nocache"], meta["router_on_nocache_videos"]
        lines.append(f"- Cache comparison uses the {cold['questions']} questions nocache ran on")
        lines.append(f"- **Caching: mean latency {cold['latency_mean_sec']:.2f}s → "
                     f"{warm['latency_mean_sec']:.2f}s** "
                     f"({cold['latency_mean_sec'] / warm['latency_mean_sec']:.2f}x faster)")
        if warm["follow_up_mean_sec"]:
            lines.append(f"- **Follow-up questions: {cold['follow_up_mean_sec']:.2f}s → "
                         f"{warm['follow_up_mean_sec']:.2f}s** "
                         f"({cold['follow_up_mean_sec'] / warm['follow_up_mean_sec']:.2f}x faster)")
        lines.append(f"- Accuracy with and without caches: {warm['accuracy']:.1%} vs "
                     f"{cold['accuracy']:.1%} (should match: caching must not change answers)")
    for name, s in summaries.items():
        if s["answer_parsed_rate"] is not None and s["answer_parsed_rate"] < 0.95:
            lines.append(f"- ⚠ {name}: only {s['answer_parsed_rate']:.0%} of answers named an option")

    tasks = sorted({t for s in summaries.values() for t in s["accuracy_by_task"]})
    lines += ["", "## Accuracy by question type", "",
              "| Task type | " + " | ".join(names) + " |",
              "| :--- |" + " ---: |" * len(names)]
    for task in tasks:
        lines.append(f"| {task} | " + " | ".join(
            _fmt(summaries[n]["accuracy_by_task"].get(task), "pct") for n in names) + " |")

    lines += ["", "## Mean seconds per stage", "",
              "| Stage | " + " | ".join(names) + " |",
              "| :--- |" + " ---: |" * len(names)]
    stages = [s for s in ["frame_extract", "clip", "cache_setup", "transcribe", "audio_embed",
                          "routing", "retrieval", "vision", "audio_retrieval", "reasoning",
                          "critic", "total"]
              if any(s in summaries[n]["stage_mean_sec"] for n in names)]
    for stage in stages:
        lines.append(f"| {stage} | " + " | ".join(
            _fmt(summaries[n]["stage_mean_sec"].get(stage), "sec") for n in names) + " |")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Video-MME accuracy and speed evaluation")
    parser.add_argument("--duration", default="short", choices=["short", "medium", "long"])
    parser.add_argument("--num-videos", type=int, default=20,
                        help="3 questions per video, spread across the benchmark")
    parser.add_argument("--offset", type=int, default=0,
                        help="Shift the evenly spaced picks to get a different sample")
    parser.add_argument("--nocache-videos", type=int, default=5,
                        help="nocache measures speed only, so it runs on this many videos")
    parser.add_argument("--settings", default="visual,router,nocache",
                        help=f"Comma-separated, from: {', '.join(SETTINGS)}")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--audio-device", default=None, choices=["auto", "cpu", "cuda"],
                        help="Override audio.device (Whisper + bge), e.g. cpu if Whisper's CUDA libs are missing")
    parser.add_argument("--reasoning-model", default=None,
                        help="Override reasoning.model_name, e.g. Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--answer-mode", default="score", choices=["score", "generate"],
                        help="score: pick the option letter Qwen scores highest (default); "
                             "generate: Qwen writes an answer and the letter is read from it")
    parser.add_argument("--data-dir", default="data/videomme")
    parser.add_argument("--output-dir", default="results/videomme")
    args = parser.parse_args()

    names = [s.strip() for s in args.settings.split(",") if s.strip()]
    unknown = [s for s in names if s not in SETTINGS]
    if unknown:
        parser.error(f"unknown settings {unknown}; choose from {list(SETTINGS)}")


    items = load_questions(args.duration, args.num_videos, args.offset)
    video_ids = list(dict.fromkeys(it["videoID"] for it in items))
    print(f"Video-MME {args.duration}: {len(video_ids)} videos, {len(items)} questions")
    videos = fetch_videos(video_ids, Path(args.data_dir))

    base_config = load_config(args.config)
    if args.audio_device:
        base_config["audio"]["device"] = args.audio_device
    if args.reasoning_model:
        base_config["reasoning"]["model_name"] = args.reasoning_model
    reasoning_model = base_config["reasoning"]["model_name"]
    retrieval = base_config["retrieval"]

    # One folder per sample + model + answer mode + frame count, so a rerun with
    # different choices starts fresh instead of resuming the old answers
    tag = (f"{reasoning_model.split('/')[-1].lower().replace('-instruct', '')}"
           f"_{args.answer_mode}_k{retrieval['top_k']}u{retrieval.get('uniform_frames', 0)}")
    out_dir = Path(args.output_dir) / f"{args.duration}_{args.offset}_{args.num_videos}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results folder: {out_dir}")
    models, load_time = get_models(base_config)
    print(f"Models loaded in {load_time:.1f}s")

    summaries, gpu_stats, all_rows = {}, {}, {}
    for name in names:
        rows, gpu_stats[name] = run_setting(
            name, items, videos, base_config, models, out_dir,
            max_videos=args.nocache_videos if name == "nocache" else None,
            answer_mode=args.answer_mode,
        )
        all_rows[name] = rows
        summaries[name] = {**summarize(rows), **gpu_stats[name]}
        print(f"\n{name}: accuracy {summaries[name]['accuracy']:.1%}, "
              f"mean latency {summaries[name]['latency_mean_sec']}s")

    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU)"
    except Exception:
        gpu = "unknown"
    meta = {
        "duration": args.duration, "offset": args.offset,
        "num_videos": len(videos), "num_questions": len(items),
        "whisper": base_config["audio"]["whisper_model"], "gpu": gpu,
        "reasoning_model": reasoning_model, "answer_mode": args.answer_mode,
        "answer_mode_desc": ("the option letter Qwen scores highest (no text generated)"
                             if args.answer_mode == "score"
                             else "Qwen writes an answer; the option letter is read from it"),
        "top_k": retrieval["top_k"], "uniform_frames": retrieval.get("uniform_frames", 0),
        "settings": {n: SETTINGS[n]["desc"] for n in names},
    }

    if "nocache" in all_rows and "router" in all_rows:
        ids = {r["question_id"] for r in all_rows["nocache"]}
        meta["router_on_nocache_videos"] = summarize(
            [r for r in all_rows["router"] if r["question_id"] in ids]
        )

    markdown = report(summaries, meta)
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "summaries": summaries}, indent=2), encoding="utf-8"
    )
    print("\n" + markdown)
    print(f"Saved {out_dir / 'summary.md'} and summary.json (per-question logs: *.jsonl)")


if __name__ == "__main__":
    main()
