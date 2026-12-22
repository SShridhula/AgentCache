import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.cache.clip_cache import CLIPCacheManager
from src.preprocessing.embedder import CLIPEmbedder


def create_synthetic_video(output_path: Path, seconds: int = 6, fps: int = 10) -> None:
    """Create a simple synthetic MP4 with colored scenes for local testing."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (320, 240))

    colors_bgr = [
        ("BLUE SKY", (255, 100, 50)),
        ("GREEN FOREST", (50, 200, 50)),
        ("RED CAR", (30, 30, 240)),
    ]
    for sec in range(seconds):
        label, color = colors_bgr[(sec // 2) % len(colors_bgr)]
        for _ in range(fps):
            frame = np.full((240, 320, 3), color, dtype=np.uint8)
            cv2.putText(frame, f"{label} t={sec}s", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(frame)
    writer.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=None, help="Path to an .mp4 file")
    parser.add_argument("--query", type=str, default="a red scene", help="Search query")
    args = parser.parse_args()

    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.video is None:
        video_path = Path("data/sample_synthetic.mp4")
        if not video_path.exists():
            print("Creating synthetic test video at data/sample_synthetic.mp4...")
            create_synthetic_video(video_path)
    else:
        video_path = Path(args.video)

    print("Loading CLIP model (first run downloads weights ~600MB)...")
    embedder = CLIPEmbedder(
        model_name=cfg["clip"]["model_name"],
        pretrained=cfg["clip"]["pretrained"],
        device=cfg["clip"]["device"],
    )
    clip_cache = CLIPCacheManager(
        cache_dir=cfg["cache"]["cache_dir"],
        enabled=cfg["cache"]["enabled"],
    )

    # --- RUN 1: Cold Start (Cache Miss) ---
    store, frames, info1 = clip_cache.get_or_build_index(
        video_path=video_path,
        embedder=embedder,
        sample_fps=cfg["video"]["sample_fps"],
        max_frames=cfg["video"]["max_frames"],
        batch_size=cfg["clip"]["batch_size"],
    )
    print(f"\n[Run 1] {info1} | Extracted frames: {len(frames)}")

    # --- RUN 2: Warm Query (Cache Hit) ---
    store, frames, info2 = clip_cache.get_or_build_index(
        video_path=video_path,
        embedder=embedder,
        sample_fps=cfg["video"]["sample_fps"],
        max_frames=cfg["video"]["max_frames"],
        batch_size=cfg["clip"]["batch_size"],
    )
    print(f"[Run 2] {info2} | Cache hit rate: {clip_cache.stats.hit_rate:.0%}")

    # --- Search FAISS ---
    q_emb = embedder.encode_text(args.query)
    results = store.search(q_emb, top_k=cfg["retrieval"]["top_k"])
    print(f"\nTop frames for query: '{args.query}'")
    for r in results:
        print(f"  - frame_id={r.frame_id}, timestamp={r.timestamp_sec}s, cosine_score={r.score:.4f}")


if __name__ == "__main__":
    main()