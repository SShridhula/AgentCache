class RetrievalAgent:

    def __init__(self, embedder, vector_store, frames, top_k=5):
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k

        # Map frame IDs to their original FrameData objects.
        self.frame_lookup = {
            frame.frame_id: frame
            for frame in frames
        }

    def run(self, question):

        # Generate CLIP text embedding.
        query_embedding = self.embedder.encode_text(question)

        # Search the existing FAISS index.
        results = self.vector_store.search(
            query_embedding,
            top_k=self.top_k
        )

        retrieved_frames = []

        for result in results:

            frame = self.frame_lookup.get(result.frame_id)

            if frame is None:
                continue

            retrieved_frames.append({
                "frame_id": result.frame_id,
                "timestamp_sec": result.timestamp_sec,
                "score": result.score,
                "image": frame.image
            })

        return retrieved_frames
