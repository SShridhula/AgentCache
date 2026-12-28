"""Load the models once per process and reuse them for every question.

Loading CLIP, SmolVLM and Qwen takes tens of seconds, so the CLI, demo,
benchmark and Kaggle script all get their models from here instead of
constructing them per call.
"""

from dataclasses import dataclass
import json
import time

import yaml

from .agents import CriticAgent, ReasoningAgent, VisionAgent
from .preprocessing.embedder import CLIPEmbedder


@dataclass
class Models:
    embedder: CLIPEmbedder
    vision_agent: VisionAgent
    reasoning_agent: ReasoningAgent
    critic_agent: CriticAgent
    load_time_sec: float


# One entry per distinct CLIP config, so a changed config still gets its own models
_LOADED: dict[str, Models] = {}


def load_config(config_path="configs/default.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_models(config: dict) -> tuple[Models, float]:
    """Return (models, seconds spent loading in this call).

    The second value is 0.0 when the models were already in memory.
    """
    key = json.dumps(config["clip"], sort_keys=True)
    if key in _LOADED:
        return _LOADED[key], 0.0

    print("Loading CLIP, VisionAgent, ReasoningAgent, and CriticAgent...")
    start = time.perf_counter()
    embedder = CLIPEmbedder(
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"]["pretrained"],
        device=config["clip"]["device"],
    )
    vision_agent = VisionAgent()
    reasoning_agent = ReasoningAgent()
    critic_agent = CriticAgent()
    load_time = time.perf_counter() - start
    print(f"All models loaded in {load_time:.1f}s.")

    models = Models(
        embedder=embedder,
        vision_agent=vision_agent,
        reasoning_agent=reasoning_agent,
        critic_agent=critic_agent,
        load_time_sec=load_time,
    )
    _LOADED[key] = models
    return models, load_time
