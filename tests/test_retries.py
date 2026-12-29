"""Phase 1: the critic retries only for fixable problems, at most once."""

from src.agents import AgentOrchestrator, CriticAgent, ReasoningAgent
from src.agents.langgraph_orchestrator import MAX_RETRIES

OBS = [{"modality": "visual", "frame_id": 0, "timestamp_sec": 2.0, "score": 0.3,
        "description": "a man walking into a kitchen"}]


def critic(answer, observations=OBS):
    return CriticAgent().run({"answer": answer, "observations": observations})


def test_paraphrased_answer_is_not_retried():
    # Low word overlap with the evidence, but nothing wrong to fix
    result = critic("Someone strolls toward the counter.")
    assert result["low_coverage"] is True
    assert result["needs_retry"] is False
    assert result["verified"] is False  # still shown as a warning in the UI


def test_made_up_timestamp_is_retried_with_feedback():
    result = critic("At 9 seconds a man walks into a kitchen.")
    assert result["needs_retry"] is True
    assert "timestamps" in result["feedback"]


def test_empty_answer_and_no_evidence_are_retried():
    assert critic("   ")["needs_retry"] is True
    assert critic("A man walks.", observations=[])["needs_retry"] is True


def test_grounded_answer_is_verified():
    result = critic("At 2.0 seconds a man is walking into a kitchen.")
    assert (result["verified"], result["needs_retry"], result["feedback"]) == (True, False, None)


class Retrieval:
    def run(self, question):
        return [{"frame_id": 0, "timestamp_sec": 2.0, "score": 0.3}]


class Vision:
    def run(self, retrieved_frames, **kwargs):
        return OBS


class Reasoner:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def run(self, question, observations, **kwargs):
        self.calls += 1
        answer = self.answers[min(self.calls - 1, len(self.answers) - 1)]
        return {"question": question, "answer": answer, "observations": observations,
                "llm_stats": {"calls": 1, "prompt_tokens": 1, "reused_tokens": 0,
                              "generated_tokens": 1, "prefill_sec": 0.0, "decode_sec": 0.0}}


def run_with(answers):
    reasoner = Reasoner(answers)
    result = AgentOrchestrator(Retrieval(), Vision(), reasoner, CriticAgent()).run("What happens?")
    return result, reasoner.calls


def test_paraphrase_costs_one_qwen_call():
    result, calls = run_with(["Someone strolls toward the counter."])
    assert (calls, result["retry_count"]) == (1, 0)


def test_bad_timestamp_is_fixed_by_one_retry():
    result, calls = run_with(["At 9 seconds he walks in.", "At 2.0 seconds a man walks into a kitchen."])
    assert (calls, result["retry_count"], result["verified"]) == (2, 1, True)


def test_never_more_than_one_retry():
    result, calls = run_with(["At 9 seconds he walks in."])
    assert MAX_RETRIES == 1
    assert (calls, result["retry_count"]) == (2, 1)


def test_cut_off_answers_are_trimmed_to_the_last_sentence():
    trim = ReasoningAgent.trim_to_last_sentence
    assert trim("He boils water. Then he adds salt and") == "He boils water."
    assert trim("He boils water.") == "He boils water."
    assert trim("no full sentence") == "no full sentence"
