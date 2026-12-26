
from typing import TypedDict
from langgraph.graph import StateGraph, START, END


MAX_RETRIES = 2


class AgentState(TypedDict, total=False):

    # User input
    question: str
    cache_key: str

    # Agent outputs
    retrieved_frames: list
    observations: list
    reasoning_result: dict
    critic_result: dict

    # Feedback loop
    feedback: str
    retry_count: int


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

        self.graph = self.build_graph()

    # ----------------------------------
    # NODE 1: RETRIEVAL AGENT
    # ----------------------------------

    def retrieve(self, state: AgentState):

        frames = self.retrieval_agent.run(
            state["question"]
        )

        return {
            "retrieved_frames": frames
        }

    # ----------------------------------
    # NODE 2: VISION AGENT
    # ----------------------------------

    def describe(self, state: AgentState):

        observations = self.vision_agent.run(
            retrieved_frames=state["retrieved_frames"],

            # Pass VLM cache into Vision Agent
            vlm_cache=state.get("vlm_cache"),

            # Identify the correct video's cache
            cache_key=state.get("cache_key")
        )

        return {
            "observations": observations
        }

    # ----------------------------------
    # NODE 3: REASONING AGENT
    # ----------------------------------

    def reason(self, state: AgentState):

        result = self.reasoning_agent.run(
            question=state["question"],
            observations=state["observations"],
            feedback=state.get("feedback"),
            previous_answer=state.get("reasoning_result")
        )

        return {
            "reasoning_result": result
        }

    # ----------------------------------
    # NODE 4: CRITIC AGENT
    # ----------------------------------

    def verify(self, state: AgentState):

        result = self.critic_agent.run(
            state["question"],
            state["reasoning_result"],
            state["observations"]
        )

        updates = {
            "critic_result": result
        }

        if not result.get("verified", False):

            feedback = result.get(
                "feedback",
                "The answer is not sufficiently supported by "
                "the visual evidence. Reconsider the observations "
                "and revise the answer."
            )

            updates["feedback"] = feedback

            updates["retry_count"] = (
                state.get("retry_count", 0) + 1
            )

        return updates

    # ----------------------------------
    # CONDITIONAL ROUTING: RETRIEVAL
    # ----------------------------------

    def check_retrieval(self, state: AgentState):

        if not state.get("retrieved_frames"):
            return "no_frames"

        return "continue"

    # ----------------------------------
    # CONDITIONAL ROUTING: CRITIC
    # ----------------------------------

    def check_critic(self, state: AgentState):

        if state["critic_result"].get("verified", False):
            return "approved"

        if state.get("retry_count", 0) <= MAX_RETRIES:
            return "retry"

        return "exhausted"

    # ----------------------------------
    # BUILD LANGGRAPH
    # ----------------------------------

    def build_graph(self):

        builder = StateGraph(AgentState)

        builder.add_node("retrieve", self.retrieve)
        builder.add_node("describe", self.describe)
        builder.add_node("reason", self.reason)
        builder.add_node("verify", self.verify)

        builder.add_edge(START, "retrieve")

        builder.add_conditional_edges(
            "retrieve",
            self.check_retrieval,
            {
                "continue": "describe",
                "no_frames": END
            }
        )

        builder.add_edge("describe", "reason")
        builder.add_edge("reason", "verify")

        builder.add_conditional_edges(
            "verify",
            self.check_critic,
            {
                "approved": END,
                "retry": "reason",
                "exhausted": END
            }
        )

        return builder.compile()

    # ----------------------------------
    # RUN GRAPH
    # ----------------------------------

    def run(
        self,
        question: str,
        vlm_cache=None,
        vlm_cache_key=None
    ):

        initial_state = {
            "question": question,
            "retry_count": 0,

            # VLM caching context
            "vlm_cache": vlm_cache,
            "cache_key": vlm_cache_key,
        }

        result = self.graph.invoke(
            initial_state,
            config={"recursion_limit": 15}
        )

        # Handle empty retrieval
        if not result.get("retrieved_frames"):

            return {
                "question": question,
                "answer": "No relevant frames found.",
                "verified": False,
                "evidence_coverage": 0,
                "unsupported_timestamps": [],
                "timeline": [],
                "supporting_frames": []
            }

        # Combine reasoning and critic outputs
        final_result = {
            **result["reasoning_result"],
            **result["critic_result"],
            "supporting_frames": result["retrieved_frames"]
        }

        return final_result
