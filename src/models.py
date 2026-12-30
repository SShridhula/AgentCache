"""Load the models once per process and reuse them for every question.

Loading CLIP, SmolVLM and Qwen takes tens of seconds, so the CLI, demo,
benchmark and Kaggle script all get their models from here instead of
constructing them per call.
"""

from dataclasses import dataclass
import json
import time
from typing import TYPE_CHECKING

import yaml

from .agents import CriticAgent, ReasoningAgent, VisionAgent
from .preprocessing.embedder import CLIPEmbedder

if TYPE_CHECKING:
    from .preprocessing.text_embedder import TextEmbedder
    from .preprocessing.transcriber import Transcriber


@dataclass
class Models:
    embedder: CLIPEmbedder
    vision_agent: VisionAgent
    reasoning_agent: ReasoningAgent
    critic_agent: CriticAgent
    load_time_sec: float


# One entry per distinct CLIP + reasoning config, so a changed config gets its own models
_LOADED: dict[str, Models] = {}


def load_config(config_path="configs/default.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_models(config: dict) -> tuple[Models, float]:
    """Return (models, seconds spent loading in this call).

    The second value is 0.0 when the models were already in memory.
    """
    key = json.dumps(
        {"clip": config["clip"], "reasoning": config.get("reasoning", {})},
        sort_keys=True,
    )
    if key in _LOADED:
        return _LOADED[key], 0.0

    print(f"Loading CLIP, SmolVLM, {config.get('reasoning', {}).get('model_name', 'Qwen')} "
          f"and the critic...")
    start = time.perf_counter()
    embedder = CLIPEmbedder(
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"]["pretrained"],
        device=config["clip"]["device"],
    )
    vision_agent = VisionAgent()
    reasoning = config.get("reasoning", {})
    reasoning_agent = ReasoningAgent(
        model_name=reasoning.get("model_name", "Qwen/Qwen2.5-1.5B-Instruct"),
        max_new_tokens=reasoning.get("max_new_tokens", 128),
    )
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


@dataclass
class AudioModels:
    transcriber: "Transcriber"
    text_embedder: "TextEmbedder"
    load_time_sec: float


_LOADED_AUDIO: dict[str, AudioModels] = {}


def get_audio_models(config: dict) -> tuple[AudioModels, float]:
    """Return (Whisper + text embedder, seconds spent loading in this call).

    Kept apart from get_models so silent videos never pay for loading Whisper.
    """
    # Imported here so the visual-only path does not need the audio packages
    from .preprocessing.text_embedder import TextEmbedder
    from .preprocessing.transcriber import Transcriber

    audio = config["audio"]
    # Only settings that change the loaded models; top_k, force_both etc. do not
    model_fields = ("whisper_model", "device", "compute_type", "beam_size",
                    "vad_filter", "language", "text_model")
    key = json.dumps({k: audio.get(k) for k in model_fields}, sort_keys=True)
    if key in _LOADED_AUDIO:
        return _LOADED_AUDIO[key], 0.0

    print(f"Loading Whisper ({audio['whisper_model']}) and {audio['text_model']}...")
    start = time.perf_counter()
    transcriber = Transcriber(
        model_size=audio["whisper_model"],
        device=audio["device"],
        compute_type=audio["compute_type"],
        beam_size=audio["beam_size"],
        vad_filter=audio["vad_filter"],
        language=audio["language"],
    )
    text_embedder = TextEmbedder(
        model_name=audio["text_model"], device=audio["device"]
    )
    load_time = time.perf_counter() - start
    print(f"Audio models loaded in {load_time:.1f}s.")

    models = AudioModels(
        transcriber=transcriber,
        text_embedder=text_embedder,
        load_time_sec=load_time,
    )
    _LOADED_AUDIO[key] = models
    return models, load_time
