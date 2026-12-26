from typing import TypedDict, Any
from langgraph.graph import StateGraph, START, END

MAX_RETRIES = 2

class AgentState(TypedDict, total=False):
    question: str
    retrieved_frames: list
    observations: list
    reasoning_result: dict
    critic_result: dict
    feedback: str
    retry_count: int
    vlm_cache: Any
    vlm_cache_key: Any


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

        self.graph = self._build_graph()

    # Node 1: Retrieve relevant frames
    def retrieve(self, state):
        print("\n[1/4] Retrieval Agent running...")

        retrieved_frames = self.retrieval_agent.run(
            state["question"]
        )

        print(f"Retrieved {len(retrieved_frames)} frames.")

        return {"retrieved_frames": retrieved_frames}

    # Node 2: Analyze retrieved frames
    def analyze(self, state):
        print("\n[2/4] Vision Agent running...")

        observations = self.vision_agent.run(
            state["retrieved_frames"],
            vlm_cache=state.get("vlm_cache"),
            cache_key=state.get("vlm_cache_key"),
        )

        print(f"Analyzed {len(observations)} frames.")

        return {"observations": observations}

    # Node 3: Generate an answer using visual evidence
    def reason(self, state):
        print("\n[3/4] Reasoning Agent running...")

        reasoning_result = self.reasoning_agent.run(
            question=state["question"],
            observations=state["observations"],
            feedback=state.get("feedback"),
            previous_answer=(
                state.get("reasoning_result", {}).get("answer")
            ),
        )

        return {"reasoning_result": reasoning_result}

    # Node 4: Verify the generated answer
    def verify(self, state):
        print("\n[4/4] Critic Agent running...")

        critic_result = self.critic_agent.run(
            state["reasoning_result"]
        )

        updates = {"critic_result": critic_result}

        if not critic_result["verified"]:
            print("Answer not verified. Preparing retry...")

            updates["feedback"] = critic_result["feedback"]
            updates["retry_count"] = state.get("retry_count", 0) + 1

        else:
            print("Answer verified.")

        return updates

    # Decide whether retrieval found any frames
    def check_retrieval(self, state):
        if not state.get("retrieved_frames"):
            return "no_frames"

        return "continue"

    # Decide whether to approve, retry, or stop
    def check_critic(self, state):
        if state["critic_result"]["verified"]:
            return "approved"

        if state.get("retry_count", 0) <= MAX_RETRIES:
            return "retry"

        return "exhausted"

    def _build_graph(self):
        builder = StateGraph(AgentState)

        builder.add_node("retrieve", self.retrieve)
        builder.add_node("analyze", self.analyze)
        builder.add_node("reason", self.reason)
        builder.add_node("verify", self.verify)

        builder.add_edge(START, "retrieve")

        builder.add_conditional_edges(
            "retrieve",
            self.check_retrieval,
            {
                "continue": "analyze",
                "no_frames": END,
            },
        )

        builder.add_edge("analyze", "reason")
        builder.add_edge("reason", "verify")

        builder.add_conditional_edges(
            "verify",
            self.check_critic,
            {
                "approved": END,
                "retry": "reason",
                "exhausted": END,
            },
        )

        return builder.compile()

    def run(self, question, vlm_cache=None, vlm_cache_key=None):

        initial_state = {
            "question": question,
            "retry_count": 0,
            "vlm_cache": vlm_cache,
            "vlm_cache_key": vlm_cache_key,
        }

        result = self.graph.invoke(
            initial_state,
            config={"recursion_limit": 20},
        )

        # Handle the case where retrieval found no frames
        if not result.get("retrieved_frames"):
            return {
                "question": question,
                "answer": "No relevant frames found.",
                "verified": False,
                "timeline": [],
            }

        reasoning_result = result["reasoning_result"]
        verification = result["critic_result"]

        return {
            "question": question,
            "answer": verification["answer"],
            "verified": verification["verified"],
            "evidence_coverage": verification["evidence_coverage"],
            "unsupported_timestamps": verification["unsupported_timestamps"],
            "timeline": result["observations"],
            "supporting_frames": verification["supporting_frames"],
        }
