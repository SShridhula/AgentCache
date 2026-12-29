"""Benchmark scoring and routing details that would silently skew results."""

import pytest

from scripts.eval_videomme import format_prompt, parse_letter
from src.agents import AgentOrchestrator, CriticAgent

OPTIONS = ["A. Apples.", "B. Candles.", "C. Berries.", "D. The three kinds are of the same number."]


@pytest.mark.parametrize("answer, expected", [
    ("C. Berries.", "C"),
    ("C  The evidence shows apples and berries", "C"),   # seen from Qwen on Video-MME
    ("B. 4.  Explanation: four stockings", "B"),
    ("B 4", "B"),
    ("(B) because", "B"),
    ("A. It is a news report", "A"),
    ("A\nBecause the video", "A"),
    ("D", "D"),
    ("The answer is D.", "D"),
    ("A man decorates the tree with berries.", "C"),     # article "A", not option A
    ("Berries are the most common.", "C"),
    ("I cannot tell.", None),
])
def test_parse_letter(answer, expected):
    assert parse_letter(answer, OPTIONS) == expected


def test_router_reads_route_text_not_the_full_prompt():
    item = {"question": "Which decoration has the largest number?", "options": OPTIONS}
    prompt = format_prompt(item)
    assert "explain" in prompt  # an audio word for the router

    seen = {}

    class Router:
        def run(self, text, has_visual, has_audio):
            seen["text"] = text
            return {"use_visual": False, "use_audio": False, "reason": "test"}

    orchestrator = AgentOrchestrator(None, None, None, CriticAgent(), router_agent=Router())
    orchestrator.run(prompt, route_text=item["question"])
    assert seen["text"] == item["question"]

    orchestrator.run(prompt)  # without route_text the router gets the prompt
    assert seen["text"] == prompt
