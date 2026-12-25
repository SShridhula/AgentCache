import argparse
import shutil
import time

import yaml

from src.cache.embedding_cache import EmbeddingCache
from src.pipeline import run_pipeline


def benchmark(video_path, question, config_path):
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    cache = EmbeddingCache(config["cache"]["cache_dir"])

    cache_path = cache.get_cache_path(
        video_path=video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"],
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"]["pretrained"],
    )

    # Remove this video's cache to guarantee a cold run
    if cache_path.exists():
        shutil.rmtree(cache_path)

    print("\n--- Cold run: cache miss ---")
    start = time.perf_counter()

    run_pipeline(video_path, question, config_path)

    cold_time = time.perf_counter() - start

    print("\n--- Warm run: cache hit ---")
    start = time.perf_counter()

    run_pipeline(video_path, question, config_path)

    warm_time = time.perf_counter() - start

    print("\n--- Benchmark Results ---")
    print(f"Cold run: {cold_time:.2f} seconds")
    print(f"Warm run: {warm_time:.2f} seconds")

    if warm_time > 0:
        speedup = cold_time / warm_time
        print(f"Speedup: {speedup:.2f}x")

    print(f"Time saved: {cold_time - warm_time:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument(
        "--config",
        default="configs/default.yaml"
    )

    args = parser.parse_args()

    benchmark(
        args.video,
        args.question,
        args.config
    )
