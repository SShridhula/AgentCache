
import argparse
from pathlib import Path

import yaml

from .preprocessing.video_loader import extract_frames
from .preprocessing.embedder import CLIPEmbedder
from .preprocessing.vector_store import FaissVectorStore, FrameMetadata


def run_pipeline(video_path, question, config_path="configs/default.yaml"):
    #Load configuration
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    #Extract frames from video
    frames = extract_frames(
        video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"]
    )

    if not frames:
        raise ValueError("No frames extracted from video.")

    print(f"Extracted {len(frames)} frames.")

    #Initialize CLIP
    embedder = CLIPEmbedder(
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"]["pretrained"],
        device=config["clip"]["device"]
    )

    #Generate image embeddings
    images = [frame.image for frame in frames]

    embeddings = embedder.encode_images(
        images,
        batch_size=config["clip"]["batch_size"]
    )

    print(f"Generated embeddings: {embeddings.shape}")

    #Create FAISS vector store
    store = FaissVectorStore(dim=embeddings.shape[1])

    metadata = [
        FrameMetadata(
            frame_id=frame.frame_id,
            timestamp_sec=frame.timestamp_sec
        )
        for frame in frames
    ]

    store.add(embeddings, metadata)

    #Convert question into text embedding
    query_embedding = embedder.encode_text(question)

    #Retrieve relevant frames
    results = store.search(
        query_embedding,
        top_k=config["retrieval"]["top_k"]
    )

    #Display results and save retrieved images
    output_dir = Path("results/retrieved_frames")
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_lookup = {
        frame.frame_id: frame
        for frame in frames
    }

    print("\nRetrieved Frames:")
    for result in results:
        frame = frame_lookup[result.frame_id]

        print(
            f"Frame: {result.frame_id} | "
            f"Timestamp: {result.timestamp_sec}s | "
            f"Similarity: {result.score:.4f}"
        )

        frame.image.save(
            output_dir / f"frame_{result.frame_id}.jpg"
        )

    #Save FAISS index and metadata
    if config["cache"]["enabled"]:
        store.save(config["cache"]["cache_dir"])

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="AgentCache Video Retrieval Pipeline"
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--question", required=True)

    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        question=args.question
    )
