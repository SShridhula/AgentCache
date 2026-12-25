import argparse
from pathlib import Path

import yaml

from .preprocessing.video_loader import extract_frames
from .preprocessing.embedder import CLIPEmbedder
from .preprocessing.vector_store import FaissVectorStore, FrameMetadata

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

    # 4. Generate image embeddings.
    images = [frame.image for frame in frames]

    embeddings = embedder.encode_images(
        images,
        batch_size=config["clip"]["batch_size"]
    )

    print(f"Generated embeddings: {embeddings.shape}")

    # 5. Create FAISS vector store.
    store = FaissVectorStore(dim=embeddings.shape[1])

    metadata = [
        FrameMetadata(
            frame_id=frame.frame_id,
            timestamp_sec=frame.timestamp_sec
        )
        for frame in frames
    ]

    store.add(embeddings, metadata)

    # 6. Save FAISS index and metadata.
    if config["cache"]["enabled"]:
        store.save(config["cache"]["cache_dir"])

    print("\nVideo preprocessing complete.")

    # 7. Initialize Retrieval Agent.
    retrieval_agent = RetrievalAgent(
        embedder=embedder,
        vector_store=store,
        frames=frames,
        top_k=config["retrieval"]["top_k"]
    )

    # 8. Initialize Vision Agent.
    vision_agent = VisionAgent()

    # 9. Initialize Reasoning Agent.
    reasoning_agent = ReasoningAgent()

    # 10. Initialize Critic Agent.
    critic_agent = CriticAgent()

    # 11. Initialize orchestrator.
    orchestrator = AgentOrchestrator(
        retrieval_agent=retrieval_agent,
        vision_agent=vision_agent,
        reasoning_agent=reasoning_agent,
        critic_agent=critic_agent
    )

    # 12. Execute the multi-agent system.
    result = orchestrator.run(question)

    # 13. Display final result.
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
