
import time
from typing import Any, TypedDict
from langgraph.graph import StateGraph, START, END


MAX_RETRIES = 2


class AgentState(TypedDict, total=False):

    # User input
    question: str

    # VLM caching context (LangGraph drops keys not declared here)
    vlm_cache: Any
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
        critic_agent,
        use_prefix_cache=True
    ):

        self.retrieval_agent = retrieval_agent
        self.vision_agent = vision_agent
        self.reasoning_agent = reasoning_agent
        self.critic_agent = critic_agent

        # Reuse Qwen's KV cache between prompts that start the same way
        self.use_prefix_cache = use_prefix_cache

        # Qwen token counts and times, added up over retries
        self._llm_stats = {}

        # Seconds spent in each agent during the current run()
        self._timings = {}

        self.graph = self.build_graph()

    def _add_time(self, stage, start):
        # Retries call reason/verify again, so add instead of overwrite
        self._timings[stage] = (
            self._timings.get(stage, 0.0) + time.perf_counter() - start
        )

    # ----------------------------------
    # NODE 1: RETRIEVAL AGENT
    # ----------------------------------

    def retrieve(self, state: AgentState):

        print("\n[1/4] Retrieval Agent running...")
        start = time.perf_counter()

        frames = self.retrieval_agent.run(
            state["question"]
        )

        self._add_time("retrieval", start)
        print(f"Retrieved {len(frames)} frames.")

        return {
            "retrieved_frames": frames
        }

    # ----------------------------------
    # NODE 2: VISION AGENT
    # ----------------------------------

    def describe(self, state: AgentState):

        print("\n[2/4] Vision Agent running...")
        start = time.perf_counter()

        observations = self.vision_agent.run(
            retrieved_frames=state["retrieved_frames"],

            # Pass VLM cache into Vision Agent
            vlm_cache=state.get("vlm_cache"),

            # Identify the correct video's cache
            cache_key=state.get("cache_key")
        )
        self._add_time("vision", start)

        return {
            "observations": observations
        }

    # ----------------------------------
    # NODE 3: REASONING AGENT
    # ----------------------------------

    def reason(self, state: AgentState):

        print("\n[3/4] Reasoning Agent running...")
        start = time.perf_counter()

        result = self.reasoning_agent.run(
            question=state["question"],
            observations=state["observations"],
            feedback=state.get("feedback"),
            previous_answer=state.get("reasoning_result", {}).get("answer"),
            use_prefix_cache=self.use_prefix_cache
        )
        self._add_time("reasoning", start)

        for name, value in result["llm_stats"].items():
            self._llm_stats[name] = self._llm_stats.get(name, 0) + value

        return {
            "reasoning_result": result
        }

    # ----------------------------------
    # NODE 4: CRITIC AGENT
    # ----------------------------------

    def verify(self, state: AgentState):

        print("\n[4/4] Critic Agent running...")
        start = time.perf_counter()

        # reasoning_result already carries the answer and observations
        result = self.critic_agent.run(
            state["reasoning_result"]
        )
        self._add_time("critic", start)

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

        self._llm_stats = {
            "calls": 0,
            "prompt_tokens": 0,
            "reused_tokens": 0,
            "generated_tokens": 0,
            "prefill_sec": 0.0,
            "decode_sec": 0.0,
        }

        self._timings = {
            "retrieval": 0.0,
            "vision": 0.0,
            "reasoning": 0.0,
            "critic": 0.0,
        }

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
                "supporting_frames": [],
                "retry_count": 0,
                "timings": dict(self._timings),
                "llm_stats": dict(self._llm_stats)
            }

        # Combine reasoning and critic outputs
        final_result = {
            "question": question,
            **result["critic_result"],
            "timeline": result["observations"],

            # The state counts failed checks; the last one is not retried
            "retry_count": min(
                result.get("retry_count", 0),
                MAX_RETRIES
            ),
            "timings": dict(self._timings),
            "llm_stats": dict(self._llm_stats)
        }

        return final_result
