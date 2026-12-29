"""Prefix KV cache tests on a tiny random Qwen2 model (no downloads)."""

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.agents import AgentOrchestrator, CriticAgent, ReasoningAgent
from src.agents.langgraph_orchestrator import MAX_RETRIES


class CharTokenizer:
    """One token per character, with the small API ReasoningAgent uses."""

    def apply_chat_template(self, messages, **kwargs):
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def __call__(self, text, return_tensors=None):
        ids = torch.tensor([[ord(c) % 256 for c in text]])

        class Batch(dict):
            def to(self, device):
                return self

        return Batch(input_ids=ids, attention_mask=torch.ones_like(ids))

    def decode(self, ids, **kwargs):
        return " ".join(str(int(i)) for i in ids)


@pytest.fixture
def agent():
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=256, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=4096, bos_token_id=None, eos_token_id=None,
    )).eval()
    return ReasoningAgent(model=model, tokenizer=CharTokenizer(), device="cpu")


OBS = [
    {"timestamp_sec": 4.0, "description": "A dog runs."},
    {"timestamp_sec": 1.0, "description": "A man waves."},
]


def ask(agent, question="What happens?", observations=OBS, **kwargs):
    return agent.run(question, observations, **kwargs)


def test_answers_match_uncached_answers(agent):
    calls = [
        dict(),
        dict(feedback="Fix it", previous_answer="A cat"),
        dict(question="Who waves?"),
        dict(observations=[{"timestamp_sec": 9.0, "description": "Rain."}]),
        dict(),
        dict(),
    ]
    expected = [ask(agent, use_prefix_cache=False, **c)["answer"] for c in calls]
    actual = [ask(agent, **c) for c in calls]

    assert [r["answer"] for r in actual] == expected
    assert actual[0]["llm_stats"]["reused_tokens"] == 0
    assert all(r["llm_stats"]["reused_tokens"] > 0 for r in actual[1:])


def test_retry_and_new_question_reuse_the_captions(agent):
    captions_end = agent.build_prompt("What happens?", OBS).index("Question:")
    ask(agent)
    retry = ask(agent, feedback="Fix it", previous_answer="A cat")
    follow_up = ask(agent, question="Who waves?")

    assert retry["llm_stats"]["reused_tokens"] > captions_end
    assert follow_up["llm_stats"]["reused_tokens"] >= captions_end


def test_captions_are_in_time_order(agent):
    prompt = agent.build_prompt("Q", OBS)
    assert prompt.index("A man waves.") < prompt.index("A dog runs.")
    assert prompt == agent.build_prompt("Q", OBS[::-1])


def test_same_prompt_leaves_one_token_to_process(agent):
    ask(agent)
    stats = ask(agent)["llm_stats"]
    assert stats["reused_tokens"] == stats["prompt_tokens"] - 1


def test_turning_it_off_and_clearing(agent):
    ask(agent)
    assert ask(agent, use_prefix_cache=False)["llm_stats"]["reused_tokens"] == 0
    agent.prefix_cache.clear()
    assert ask(agent)["llm_stats"]["reused_tokens"] == 0


def test_failed_generation_does_not_leave_a_broken_cache(agent, monkeypatch):
    expected = ask(agent)["answer"]

    def fail(*args, **kwargs):
        raise RuntimeError("out of memory")

    with monkeypatch.context() as m:
        m.setattr(agent.model, "generate", fail)
        with pytest.raises(RuntimeError):
            ask(agent)

    result = ask(agent)
    assert result["llm_stats"]["reused_tokens"] == 0
    assert result["answer"] == expected


@pytest.mark.parametrize("enabled", [True, False])
def test_orchestrator_adds_up_stats_over_retries(agent, enabled):
    class Retrieval:
        def run(self, question):
            return [{"frame_id": 0}]

    class Vision:
        def run(self, **kwargs):
            return OBS

    class AlwaysRetryCritic(CriticAgent):
        # Low word overlap no longer causes retries, so force a fixable problem
        def run(self, reasoning_result):
            return {**super().run(reasoning_result), "needs_retry": True,
                    "verified": False, "feedback": "Fix the timestamps."}

    result = AgentOrchestrator(
        Retrieval(), Vision(), agent, AlwaysRetryCritic(), use_prefix_cache=enabled
    ).run("What happens?")
    stats = result["llm_stats"]

    assert result["retry_count"] == MAX_RETRIES == 1
    assert stats["calls"] == MAX_RETRIES + 1
    assert (stats["reused_tokens"] > 0) == enabled
    assert stats["prefill_sec"] > 0 and stats["decode_sec"] > 0
