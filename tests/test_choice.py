"""Multiple-choice letter scoring and evenly spaced frames (no downloads)."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.agents import AgentOrchestrator, CriticAgent, ReasoningAgent
from src.agents.retrieval_agent import RetrievalAgent

from tests.test_prefix_cache import CharTokenizer


class LetterTokenizer(CharTokenizer):
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 256 for c in text]


@pytest.fixture
def agent():
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=256, hidden_size=32, intermediate_size=64,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=4096, bos_token_id=None, eos_token_id=None,
    )).eval()
    return ReasoningAgent(model=model, tokenizer=LetterTokenizer(), device="cpu")


OBS = [{"timestamp_sec": 1.0, "description": "A man waves."}]
OPTIONS = ["A. a dog", "B. a cat", "C. a man", "D. a car"]


def test_choice_is_one_of_the_options(agent):
    result = agent.choose_option("Who waves?", OPTIONS, OBS)
    assert result["choice"] in "ABCD"
    assert result["answer"] == OPTIONS["ABCD".index(result["choice"])]
    assert sum(result["option_probs"].values()) == pytest.approx(1.0, abs=1e-3)
    assert result["llm_stats"]["generated_tokens"] == 0


def test_prefix_cache_gives_the_same_scores(agent):
    plain = agent.choose_option("Who waves?", OPTIONS, OBS, use_prefix_cache=False)
    agent.choose_option("What is shown?", OPTIONS, OBS)   # fills the cache
    cached = agent.choose_option("Who waves?", OPTIONS, OBS)

    assert cached["llm_stats"]["reused_tokens"] > 0
    assert cached["choice"] == plain["choice"]
    for letter in "ABCD":
        assert cached["option_probs"][letter] == pytest.approx(
            plain["option_probs"][letter], abs=1e-3)


def test_orchestrator_picks_an_option_without_retrying(agent):
    retrieval = SimpleNamespace(run=lambda q: [{"frame_id": 0, "timestamp_sec": 1.0,
                                               "score": 1.0, "image": None}])
    vision = SimpleNamespace(run=lambda **k: [{"frame_id": 0, "timestamp_sec": 1.0,
                                              "description": "A man waves."}])
    orch = AgentOrchestrator(retrieval, vision, agent, CriticAgent())
    result = orch.run("Who waves?", options=OPTIONS)

    assert result["choice"] in "ABCD"
    assert result["retry_count"] == 0
    assert result["llm_stats"]["calls"] == 1


def _frames(n):
    return [SimpleNamespace(frame_id=i, timestamp_sec=float(i), image=None) for i in range(n)]


def test_uniform_frames_cover_the_video_and_skip_duplicates():
    store = SimpleNamespace(search=lambda emb, top_k: [
        SimpleNamespace(frame_id=12, timestamp_sec=12.0, score=0.9)])
    embedder = SimpleNamespace(encode_text=lambda q: None)
    agent = RetrievalAgent(embedder, store, _frames(100), top_k=1, uniform_frames=4)

    times = [f["timestamp_sec"] for f in agent.run("q")]
    assert times == [12.0, 37.0, 62.0, 87.0]   # 12 is both a CLIP match and evenly spaced


def test_uniform_frames_on_a_short_video():
    store = SimpleNamespace(search=lambda emb, top_k: [])
    agent = RetrievalAgent(SimpleNamespace(encode_text=lambda q: None), store,
                           _frames(2), top_k=5, uniform_frames=4)
    assert len(agent.run("q")) == 2
