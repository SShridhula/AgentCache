class AgentOrchestrator:

    def __init__(
        self,
        retrieval_agent,
        vision_agent,
        reasoning_agent,
        critic_agent
    ):

        self.retrieval_agent = retrieval_agent
        self.vision_agent = vision_agent
        self.reasoning_agent = reasoning_agent
        self.critic_agent = critic_agent

    def run(self, question, vlm_cache=None, vlm_cache_key=None):
        print("\n[1/4] Retrieval Agent running...")
        retrieved_frames = self.retrieval_agent.run(question)
        if not retrieved_frames:
            return {
                "question": question,
                "answer": "No relevant frames found.",
                "verified": False,
                "timeline": [],
            }
        print(f"Retrieved {len(retrieved_frames)} frames.")

        print("\n[2/4] Vision Agent running...")
        observations = self.vision_agent.run(
            retrieved_frames,
            vlm_cache=vlm_cache,
            cache_key=vlm_cache_key,
        )
        print(f"Analyzed {len(observations)} frames.")

        print("\n[3/4] Reasoning Agent running...")
        reasoning_result = self.reasoning_agent.run(question, observations)

        print("\n[4/4] Critic Agent running...")
        verification = self.critic_agent.run(reasoning_result)

        return {
            "question": question,
            "answer": verification["answer"],
            "verified": verification["verified"],
            "evidence_coverage": verification["evidence_coverage"],
            "unsupported_timestamps": verification["unsupported_timestamps"],
            "timeline": observations,
            "supporting_frames": verification["supporting_frames"],
        }