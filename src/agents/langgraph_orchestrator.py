
import time
from typing import Any, TypedDict
from langgraph.graph import StateGraph, START, END

from .router_agent import RouterAgent


# One retry is enough to fix a made-up timestamp; each retry is a full Qwen call
MAX_RETRIES = 1


class AgentState(TypedDict, total=False):

    # User input
    question: str
    route_text: str   # what the router reads (the plain question by default)
    options: list     # multiple-choice options ("A. ..."): pick one instead of writing

    # Which evidence the file has
    has_visual: bool
    has_audio: bool

    # VLM caching context (LangGraph drops keys not declared here)
    vlm_cache: Any
    cache_key: str

    # Agent outputs
    route: dict
    visual_observations: list
    audio_observations: list
    observations: list
    reasoning_result: dict
    critic_result: dict

    # Feedback loop
    feedback: str
    retry_count: int


class AgentOrchestrator:
    """route -> see and/or hear (in parallel) -> merge -> reason -> verify.

    retrieval_agent and vision_agent may be None for audio-only files, and
    audio_agent is None for silent videos; the router only picks what exists.
    """

    def __init__(
        self,
        retrieval_agent,
        vision_agent,
        reasoning_agent,
        critic_agent,
        use_prefix_cache=True,
        audio_agent=None,
        router_agent=None
    ):

        self.retrieval_agent = retrieval_agent
        self.vision_agent = vision_agent
        self.reasoning_agent = reasoning_agent
        self.critic_agent = critic_agent
        self.audio_agent = audio_agent
        self.router_agent = router_agent or RouterAgent()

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
    # NODE 1: ROUTER
    # ----------------------------------

    def route(self, state: AgentState):

        start = time.perf_counter()
        route = self.router_agent.run(
            state.get("route_text") or state["question"],
            has_visual=state.get("has_visual", False),
            has_audio=state.get("has_audio", False),
        )
        self._add_time("routing", start)

        used = [
            name for name, on in
            [("visual", route["use_visual"]), ("audio", route["use_audio"])]
            if on
        ]
        print(f"\n[Router] Using {' + '.join(used) or 'nothing'} ({route['reason']})")

        return {"route": route}

    def pick_branches(self, state: AgentState):

        branches = []
        if state["route"]["use_visual"]:
            branches.append("see")
        if state["route"]["use_audio"]:
            branches.append("hear")

        # Nothing to search: merge finds no evidence and ends the run
        return branches or ["merge"]

    # ----------------------------------
    # NODE 2a: SEE (Retrieval + Vision Agents)
    # ----------------------------------

    def see(self, state: AgentState):

        print("\n[Visual] Retrieval Agent running...")
        start = time.perf_counter()
        frames = self.retrieval_agent.run(state["question"])
        self._add_time("retrieval", start)
        print(f"Retrieved {len(frames)} frames.")

        if not frames:
            return {"visual_observations": []}

        print("\n[Visual] Vision Agent running...")
        start = time.perf_counter()
        observations = self.vision_agent.run(
            retrieved_frames=frames,

            # Pass VLM cache into Vision Agent
            vlm_cache=state.get("vlm_cache"),

            # Identify the correct video's cache
            cache_key=state.get("cache_key")
        )
        self._add_time("vision", start)

        return {
            "visual_observations": [
                {**item, "modality": "visual"} for item in observations
            ]
        }

    # ----------------------------------
    # NODE 2b: HEAR (Audio Retrieval Agent)
    # ----------------------------------

    def hear(self, state: AgentState):

        print("\n[Audio] Transcript search running...")
        start = time.perf_counter()
        observations = self.audio_agent.run(state["question"])
        self._add_time("audio_retrieval", start)
        print(f"Retrieved {len(observations)} transcript chunks.")

        return {"audio_observations": observations}

    # ----------------------------------
    # NODE 3: MERGE INTO ONE TIMELINE
    # ----------------------------------

    def merge(self, state: AgentState):

        observations = sorted(
            state.get("visual_observations", [])
            + state.get("audio_observations", []),
            key=lambda item: item["timestamp_sec"]
        )

        return {"observations": observations}

    def check_evidence(self, state: AgentState):

        if not state.get("observations"):
            return "no_evidence"

        return "continue"

    # ----------------------------------
    # NODE 4: REASONING AGENT
    # ----------------------------------

    def reason(self, state: AgentState):

        print("\n[Reasoning] Reasoning Agent running...")
        start = time.perf_counter()

        if state.get("options"):
            result = self.reasoning_agent.choose_option(
                question=state["question"],
                options=state["options"],
                observations=state["observations"],
                use_prefix_cache=self.use_prefix_cache
            )
        else:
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
    # NODE 5: CRITIC AGENT
    # ----------------------------------

    def verify(self, state: AgentState):

        print("\n[Critic] Critic Agent running...")
        start = time.perf_counter()

        # reasoning_result already carries the answer and observations
        result = self.critic_agent.run(
            state["reasoning_result"]
        )
        self._add_time("critic", start)

        updates = {
            "critic_result": result
        }

        # Only problems feedback can fix trigger a retry (see CriticAgent)
        if result.get("needs_retry", False):

            feedback = result.get(
                "feedback",
                "The answer is not sufficiently supported by "
                "the evidence. Reconsider the observations "
                "and revise the answer."
            )

            updates["feedback"] = feedback

            updates["retry_count"] = (
                state.get("retry_count", 0) + 1
            )

        return updates

    # ----------------------------------
    # CONDITIONAL ROUTING: CRITIC
    # ----------------------------------

    def check_critic(self, state: AgentState):

        # A picked option has no timestamps for feedback to fix, and asking
        # again with the same evidence would pick the same letter
        if state.get("options"):
            return "approved"

        if not state["critic_result"].get("needs_retry", False):
            return "approved"

        if state.get("retry_count", 0) <= MAX_RETRIES:
            return "retry"

        return "exhausted"

    # ----------------------------------
    # BUILD LANGGRAPH
    # ----------------------------------

    def build_graph(self):

        builder = StateGraph(AgentState)

        builder.add_node("route", self.route)
        builder.add_node("see", self.see)
        builder.add_node("hear", self.hear)
        builder.add_node("merge", self.merge)
        builder.add_node("reason", self.reason)
        builder.add_node("verify", self.verify)

        builder.add_edge(START, "route")

        # Returning ["see", "hear"] runs both branches in the same step
        builder.add_conditional_edges(
            "route",
            self.pick_branches,
            ["see", "hear", "merge"]
        )

        # merge runs once, after every branch that was started has finished
        builder.add_edge("see", "merge")
        builder.add_edge("hear", "merge")

        builder.add_conditional_edges(
            "merge",
            self.check_evidence,
            {
                "continue": "reason",
                "no_evidence": END
            }
        )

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
        vlm_cache_key=None,
        route_text=None,
        options=None
    ):
        """route_text: what the router reads instead of the full prompt, e.g.
        the bare question without answer options or "explain briefly".
        options: multiple-choice options like ["A. a dog", "B. a cat"]; the
        answer is then the option Qwen scores highest (see choose_option)."""

        self._llm_stats = {
            "calls": 0,
            "prompt_tokens": 0,
            "reused_tokens": 0,
            "generated_tokens": 0,
            "prefill_sec": 0.0,
            "decode_sec": 0.0,
        }

        self._timings = {
            "routing": 0.0,
            "retrieval": 0.0,
            "vision": 0.0,
            "audio_retrieval": 0.0,
            "reasoning": 0.0,
            "critic": 0.0,
        }

        initial_state = {
            "question": question,
            "route_text": route_text,
            "options": options,
            "retry_count": 0,
            "has_visual": (
                self.retrieval_agent is not None
                and self.vision_agent is not None
            ),
            "has_audio": self.audio_agent is not None,

            # VLM caching context
            "vlm_cache": vlm_cache,
            "cache_key": vlm_cache_key,
        }

        result = self.graph.invoke(
            initial_state,
            config={"recursion_limit": 15}
        )

        # Handle empty retrieval
        if not result.get("observations"):

            return {
                "question": question,
                "answer": "No relevant evidence found.",
                "choice": None,
                "verified": False,
                "evidence_coverage": 0,
                "unsupported_timestamps": [],
                "timeline": [],
                "supporting_frames": [],
                "retry_count": 0,
                "route": result.get("route"),
                "timings": dict(self._timings),
                "llm_stats": dict(self._llm_stats)
            }

        # Combine reasoning and critic outputs
        final_result = {
            "question": question,
            **result["critic_result"],
            "choice": result["reasoning_result"].get("choice"),
            "option_probs": result["reasoning_result"].get("option_probs"),
            "timeline": result["observations"],
            "route": result["route"],

            # The state counts failed checks; the last one is not retried
            "retry_count": min(
                result.get("retry_count", 0),
                MAX_RETRIES
            ),
            "timings": dict(self._timings),
            "llm_stats": dict(self._llm_stats)
        }

        return final_result
