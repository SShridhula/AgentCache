"""Find the transcript chunks that best match a question.

Returns observations in the same shape as the Vision Agent's, plus
modality="audio" and the chunk's end time, so the reasoning and critic agents
can treat speech and frames as one timeline.
"""


class AudioRetrievalAgent:

    def __init__(self, text_embedder, transcript_index, top_k=3):
        self.text_embedder = text_embedder
        self.transcript_index = transcript_index
        self.top_k = top_k

    def run(self, question):
        query_embedding = self.text_embedder.encode_query(question)
        hits = self.transcript_index.search(query_embedding, top_k=self.top_k)

        return [
            {
                "modality": "audio",
                "chunk_id": chunk.chunk_id,
                "timestamp_sec": chunk.start_sec,
                "end_sec": chunk.end_sec,
                "score": score,
                "description": chunk.text,
            }
            for chunk, score in hits
        ]
