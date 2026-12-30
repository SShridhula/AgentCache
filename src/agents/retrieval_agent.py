class RetrievalAgent:

    def __init__(self, embedder, vector_store, frames, top_k=5, uniform_frames=0):
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k

        # Map frame IDs to their original FrameData objects.
        self.frame_lookup = {
            frame.frame_id: frame
            for frame in frames
        }

        # Frames spread evenly over the video, added to every question's
        # CLIP matches. CLIP finds frames that look like the question; these
        # give whole-video questions ("what is the video about", counting,
        # "what happens after") the rest of the story. They are the same
        # for every question on a video, so their descriptions get cached.
        ordered = sorted(frames, key=lambda f: f.timestamp_sec)
        count = min(uniform_frames, len(ordered))
        self.uniform = [
            ordered[int((i + 0.5) * len(ordered) / count)] for i in range(count)
        ] if count else []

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

        chosen = {item["frame_id"] for item in retrieved_frames}
        for frame in self.uniform:
            if frame.frame_id not in chosen:
                retrieved_frames.append({
                    "frame_id": frame.frame_id,
                    "timestamp_sec": frame.timestamp_sec,
                    "score": 0.0,  # not a CLIP match
                    "image": frame.image
                })

        return retrieved_frames
