import argparse

import yaml

from .preprocessing.video_loader import extract_frames
from .preprocessing.embedder import CLIPEmbedder
from .preprocessing.vector_store import FaissVectorStore, FrameMetadata
from .cache.embedding_cache import EmbeddingCache
from .cache.vlm_cache import VLMCache

from .agents import (
    RetrievalAgent,
    VisionAgent,
    ReasoningAgent,
    CriticAgent,
    AgentOrchestrator
)


def run_pipeline(
    video_path,
    question,
    config_path="configs/default.yaml"
):

    # 1. Load configuration.
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # 2. Extract video frames.
    frames = extract_frames(
        video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"]
    )

    if not frames:
        raise ValueError("No frames extracted from video.")

    print(f"Extracted {len(frames)} frames.")

    # 3. Initialize CLIP.
    embedder = CLIPEmbedder(
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"]["pretrained"],
        device=config["clip"]["device"]
    )

    # 4. Initialize embedding cache.
    cache = EmbeddingCache(
        config["cache"]["cache_dir"]
    )

    cache_path = cache.get_cache_path(
        video_path=video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"],
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"]["pretrained"]
    )

    cached_data = None

    # 5. Check for previously cached embeddings.
    if config["cache"]["enabled"]:
        cached_data = cache.load(cache_path)

    # 6. Cache miss: generate embeddings and build FAISS index.
    if cached_data is None:

        print("\nEmbedding cache MISS.")
        print("Generating image embeddings...")

        images = [frame.image for frame in frames]

        embeddings = embedder.encode_images(
            images,
            batch_size=config["clip"]["batch_size"]
        )

        print(f"Generated embeddings: {embeddings.shape}")

        store = FaissVectorStore(
            dim=embeddings.shape[1]
        )

        metadata = [
            FrameMetadata(
                frame_id=frame.frame_id,
                timestamp_sec=frame.timestamp_sec
            )
            for frame in frames
        ]

        store.add(embeddings, metadata)

        # Save embeddings and FAISS index.
        if config["cache"]["enabled"]:
            cache.save(
                cache_path,
                store,
                embeddings
            )

    # 7. Cache hit: reuse saved embeddings and FAISS index.
    else:

        print("\nEmbedding cache HIT.")
        print("Reusing saved embeddings and FAISS index.")

        store, embeddings = cached_data

        print(f"Loaded embeddings: {embeddings.shape}")

    print("\nVideo preprocessing complete.")

    # 8. Initialize Retrieval Agent.
    retrieval_agent = RetrievalAgent(
        embedder=embedder,
        vector_store=store,
        frames=frames,
        top_k=config["retrieval"]["top_k"]
    )

    # 9. Initialize Vision Agent.
    vision_agent = VisionAgent()
    vlm_cache = VLMCache(
        cache_root=config["cache"]["cache_dir"],
        enabled=config["cache"]["enabled"],
    )
    vlm_cache_key = vlm_cache.get_cache_key(
        video_path=video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"],
        vlm_model_name=vision_agent.model_name,
        prompt_version=vision_agent.PROMPT_VERSION,
    )

    # 10. Initialize Reasoning Agent.
    reasoning_agent = ReasoningAgent()

    # 11. Initialize Critic Agent.
    critic_agent = CriticAgent()

    # 12. Initialize orchestrator.
    orchestrator = AgentOrchestrator(
        retrieval_agent=retrieval_agent,
        vision_agent=vision_agent,
        reasoning_agent=reasoning_agent,
        critic_agent=critic_agent
    )

    # 13. Execute the multi-agent system.
    result = orchestrator.run(
        question,
        vlm_cache=vlm_cache,
        vlm_cache_key=vlm_cache_key,
    )

    # 14. Display final result.
    print("\n" + "=" * 50)
    print("AGENTCACHE FINAL RESULT")
    print("=" * 50)

    print("\nQuestion:", result["question"])
    print("\nAnswer:", result["answer"])
    print("\nVerified:", result["verified"])

    print("\nEvidence Coverage:", result.get("evidence_coverage"))

    print("\nSupporting Frames:")

    for observation in result["timeline"]:
        print(
            f"{observation['timestamp_sec']}s: "
            f"{observation['description']}"
        )
    print(
        f"\nVLM Cache -> Hits: {vlm_cache.stats.hits} | "
        f"Misses: {vlm_cache.stats.misses} | "
        f"Calls Avoided: {vlm_cache.stats.calls_avoided} "
        f"({vlm_cache.stats.hit_rate:.0%})"
    )

    return result


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="AgentCache Multi-Agent Video Analysis"
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--question", required=True)

    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        question=args.question
    )
