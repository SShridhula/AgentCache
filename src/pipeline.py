import argparse
import time

from .preprocessing.video_loader import extract_frames
from .preprocessing.vector_store import FaissVectorStore, FrameMetadata
from .cache.embedding_cache import EmbeddingCache
from .cache.vlm_cache import VLMCache
from .agents import RetrievalAgent, AgentOrchestrator
from .models import get_models, load_config


def prepare_video(video_path, config, embedder, use_cache=True):
    """Extract frames and build (or load) the CLIP FAISS index.

    Returns (frames, store, embedding_cache_hit, timings).
    """
    use_cache = use_cache and config["cache"]["enabled"]
    timings = {}

    # 1. Extract video frames.
    start = time.perf_counter()
    frames = extract_frames(
        video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"]
    )
    timings["frame_extract"] = time.perf_counter() - start

    if not frames:
        raise ValueError("No frames extracted from video.")

    print(f"Extracted {len(frames)} frames.")

    # 2. Load the CLIP embeddings and FAISS index from cache, or build them.
    start = time.perf_counter()
    cache = EmbeddingCache(config["cache"]["cache_dir"])
    cache_path = cache.get_cache_path(
        video_path=video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"],
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"]["pretrained"]
    )

    cached_data = cache.load(cache_path) if use_cache else None

    if cached_data is None:
        print("\nEmbedding cache MISS. Generating image embeddings...")

        embeddings = embedder.encode_images(
            [frame.image for frame in frames],
            batch_size=config["clip"]["batch_size"]
        )
        print(f"Generated embeddings: {embeddings.shape}")

        store = FaissVectorStore(dim=embeddings.shape[1])
        store.add(
            embeddings,
            [
                FrameMetadata(
                    frame_id=frame.frame_id,
                    timestamp_sec=frame.timestamp_sec
                )
                for frame in frames
            ]
        )

        if use_cache:
            cache.save(cache_path, store, embeddings)

    else:
        print("\nEmbedding cache HIT. Reusing saved embeddings and FAISS index.")
        store, embeddings = cached_data
        print(f"Loaded embeddings: {embeddings.shape}")

    timings["clip"] = time.perf_counter() - start

    return frames, store, cached_data is not None, timings


def make_vlm_cache(video_path, config, vision_agent, use_cache=True, vlm_cache=None):
    """Return (vlm_cache, cache_key) for this video.

    Pass an existing vlm_cache to share one instance (and its hit stats)
    across many videos, as the Kaggle script does.
    """
    if vlm_cache is None:
        vlm_cache = VLMCache(
            cache_root=config["cache"]["cache_dir"],
            enabled=use_cache and config["cache"]["enabled"],
        )
    cache_key = vlm_cache.get_cache_key(
        video_path=video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"],
        vlm_model_name=vision_agent.model_name,
        prompt_version=vision_agent.PROMPT_VERSION,
    )
    return vlm_cache, cache_key


def prefix_cache_enabled(config, use_cache=True):
    """Whether Qwen should reuse KV states between prompts."""
    cache_config = config["cache"]
    return (
        use_cache
        and cache_config["enabled"]
        and cache_config.get("prefix_cache", True)
    )


def run_pipeline(
    video_path,
    question,
    config_path="configs/default.yaml",
    models=None,
    use_cache=True,
    verbose=True,
    prefix_cache=True,
):
    """Answer one question about one video.

    Models load on the first call and stay in memory for later calls in the
    same process. result["timings"] holds seconds per stage.
    """
    t_total = time.perf_counter()
    config = load_config(config_path)

    # 1. Load models (instant after the first call).
    if models is None:
        models, model_load = get_models(config)
    else:
        model_load = 0.0

    # 2. Frames + CLIP index.
    frames, store, embedding_hit, timings = prepare_video(
        video_path, config, models.embedder, use_cache=use_cache
    )
    timings = {"model_load": model_load, **timings}

    # 3. VLM description cache (hashes the video file).
    start = time.perf_counter()
    vlm_cache, vlm_cache_key = make_vlm_cache(
        video_path, config, models.vision_agent, use_cache=use_cache
    )
    timings["cache_setup"] = time.perf_counter() - start

    # 4. Run the agents.
    retrieval_agent = RetrievalAgent(
        embedder=models.embedder,
        vector_store=store,
        frames=frames,
        top_k=config["retrieval"]["top_k"]
    )
    orchestrator = AgentOrchestrator(
        retrieval_agent=retrieval_agent,
        vision_agent=models.vision_agent,
        reasoning_agent=models.reasoning_agent,
        critic_agent=models.critic_agent,
        use_prefix_cache=(
            prefix_cache and prefix_cache_enabled(config, use_cache)
        )
    )
    result = orchestrator.run(
        question,
        vlm_cache=vlm_cache,
        vlm_cache_key=vlm_cache_key,
    )

    timings.update(result["timings"])
    timings["total"] = time.perf_counter() - t_total
    result["timings"] = timings
    result["embedding_cache_hit"] = embedding_hit
    result["vlm_cache_hits"] = vlm_cache.stats.hits
    result["vlm_cache_misses"] = vlm_cache.stats.misses

    if verbose:
        print_result(result)

    return result


def print_result(result):
    print("\n" + "=" * 50)
    print("AGENTCACHE FINAL RESULT")
    print("=" * 50)

    print("\nQuestion:", result["question"])
    print("\nAnswer:", result["answer"])
    print("\nVerified:", result["verified"])
    print("\nEvidence Coverage:", result.get("evidence_coverage"))
    print("Retries:", result.get("retry_count", 0))

    print("\nSupporting Frames:")
    for observation in result["timeline"]:
        print(
            f"{observation['timestamp_sec']}s: "
            f"{observation['description']}"
        )

    total_lookups = result["vlm_cache_hits"] + result["vlm_cache_misses"]
    hit_rate = result["vlm_cache_hits"] / total_lookups if total_lookups else 0.0
    print(
        f"\nEmbedding Cache: {'HIT' if result['embedding_cache_hit'] else 'MISS'}"
        f" | VLM Cache -> Hits: {result['vlm_cache_hits']} | "
        f"Misses: {result['vlm_cache_misses']} ({hit_rate:.0%})"
    )

    llm = result["llm_stats"]
    print(
        f"Prefix KV Cache -> Reused {llm['reused_tokens']} of "
        f"{llm['prompt_tokens']} prompt tokens in {llm['calls']} Qwen call(s) | "
        f"Reading: {llm['prefill_sec']:.2f}s | Writing: {llm['decode_sec']:.2f}s"
    )

    print("\nStage timings (s):")
    for stage, seconds in result["timings"].items():
        print(f"  {stage:14s} {seconds:8.2f}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="AgentCache Multi-Agent Video Analysis"
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--config", default="configs/default.yaml")

    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        question=args.question,
        config_path=args.config,
    )
