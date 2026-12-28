"""Audio pipeline tests that need no model downloads."""

import threading
import time
import wave

import numpy as np
import pytest

from src.agents import AgentOrchestrator, CriticAgent, ReasoningAgent, RouterAgent
from src.cache.transcript_cache import TranscriptCache
from src.preprocessing.media_probe import load_audio, probe_media
from src.preprocessing.transcriber import TranscriptSegment
from src.preprocessing.transcript_index import TranscriptIndex, chunk_segments


def seg(i, start, end, text=None):
    return TranscriptSegment(i, start, end, text or f"segment {i}")


# ---------- media probe ----------

def write_wav(path, seconds=1.0, rate=16000):
    samples = (np.sin(np.linspace(0, 440 * 2 * np.pi * seconds, int(rate * seconds))) * 8000).astype("int16")
    with wave.open(str(path), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())


def test_probe_audio_only_file(tmp_path):
    path = tmp_path / "tone.wav"
    write_wav(path, seconds=1.0, rate=8000)

    info = probe_media(path)
    assert (info.has_video, info.has_audio) == (False, True)
    assert info.duration_sec == pytest.approx(1.0, abs=0.05)

    # Resampled to Whisper's 16 kHz mono float32
    audio = load_audio(path)
    assert audio.dtype == np.float32
    assert len(audio) == pytest.approx(16000, rel=0.02)
    assert np.abs(audio).max() <= 1.0


def test_probe_rejects_missing_and_non_media_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        probe_media(tmp_path / "missing.mp4")

    text_file = tmp_path / "notes.mp4"
    text_file.write_text("not a video")
    with pytest.raises(ValueError):
        probe_media(text_file)


# ---------- chunking ----------

def test_chunks_respect_max_length_and_overlap():
    segments = [seg(i, i * 4.0, i * 4.0 + 4.0) for i in range(5)]  # 0-20s, 4s each
    chunks = chunk_segments(segments, max_chunk_sec=10.0, overlap_segments=1)

    assert [(c.start_sec, c.end_sec) for c in chunks] == [(0.0, 8.0), (4.0, 12.0), (8.0, 16.0), (12.0, 20.0)]
    assert all(c.end_sec - c.start_sec <= 10.0 for c in chunks)
    assert chunks[0].text == "segment 0 segment 1"


def test_long_segment_still_becomes_a_chunk():
    chunks = chunk_segments([seg(0, 0, 30.0), seg(1, 30.0, 32.0)], max_chunk_sec=10.0)
    assert [(c.start_sec, c.end_sec) for c in chunks] == [(0, 30.0), (30.0, 32.0)]


def test_no_segments_means_no_chunks():
    assert chunk_segments([]) == []


# ---------- index + cache ----------

def test_transcript_index_search_and_save_load(tmp_path):
    chunks = chunk_segments([seg(i, i * 5.0, i * 5.0 + 5.0) for i in range(3)], max_chunk_sec=5.0)
    vectors = np.eye(3, 4, dtype=np.float32)
    index = TranscriptIndex(dim=4)
    index.add(vectors, chunks)

    index.save(tmp_path / "idx")
    loaded = TranscriptIndex.load(tmp_path / "idx")

    hits = loaded.search(vectors[2:3], top_k=2)
    assert hits[0][0].chunk_id == 2 and hits[0][1] == pytest.approx(1.0)
    assert len(hits) == 2


def test_transcript_cache_round_trip_and_clear(tmp_path):
    cache = TranscriptCache(tmp_path)
    key = cache.transcript_key("ab" * 32, {"whisper_model": "base"})
    assert cache.load_transcript(key) is None

    cache.save_transcript(key, [seg(0, 0.0, 2.5, "hello there")], "en")
    segments, language = cache.load_transcript(key)
    assert (segments[0].text, segments[0].end_sec, language) == ("hello there", 2.5, "en")

    # Different Whisper settings -> different key -> cache miss
    assert cache.transcript_key("ab" * 32, {"whisper_model": "small"}) != key

    cache.clear("ab" * 32)
    assert cache.load_transcript(key) is None


def test_disabled_cache_never_saves(tmp_path):
    cache = TranscriptCache(tmp_path, enabled=False)
    key = cache.transcript_key("cd" * 32, {})
    cache.save_transcript(key, [seg(0, 0, 1)], "en")
    assert cache.load_transcript(key) is None


# ---------- router ----------

@pytest.mark.parametrize("question, expected", [
    ("What did the chef say about salt?", (False, True)),
    ("What color is the car?", (True, False)),
    ("What happens in the video?", (True, True)),
    ("What does she say while holding the cup?", (True, True)),
    ("What's left to do after boiling?", (True, True)),  # "left" is not a visual word
])
def test_router_reads_the_question(question, expected):
    route = RouterAgent().run(question, has_visual=True, has_audio=True)
    assert (route["use_visual"], route["use_audio"]) == expected
    assert route["reason"]


def test_router_only_uses_what_the_file_has():
    router = RouterAgent()
    assert router.run("What did he say?", has_visual=True, has_audio=False)["use_audio"] is False
    assert router.run("What color is it?", has_visual=False, has_audio=True)["use_visual"] is False


# ---------- critic ----------

def critic(answer, observations):
    return CriticAgent().run({"answer": answer, "observations": observations})


def test_critic_accepts_times_inside_a_speech_chunk():
    obs = [{"modality": "audio", "timestamp_sec": 3.0, "end_sec": 8.0, "description": "boil water and add salt"}]
    assert critic("At 6 seconds they add salt to boil water.", obs)["unsupported_timestamps"] == []
    assert critic("At 20 seconds they add salt to boil water.", obs)["unsupported_timestamps"] == [20.0]


def test_critic_keeps_exact_check_for_frames():
    obs = [{"modality": "visual", "timestamp_sec": 2.0, "description": "a man waves"}]
    assert critic("At 2.0 seconds a man waves.", obs)["unsupported_timestamps"] == []
    assert critic("At 3 seconds a man waves.", obs)["unsupported_timestamps"] == [3.0]


# ---------- reasoning prompt ----------

def test_prompt_labels_see_and_hear_in_time_order():
    lines = [
        ReasoningAgent.format_evidence(item)
        for item in sorted([
            {"modality": "visual", "timestamp_sec": 5.0, "description": "A man pours salt."},
            {"modality": "audio", "timestamp_sec": 3.2, "end_sec": 7.8, "description": "add a pinch of salt"},
        ], key=lambda item: item["timestamp_sec"])
    ]
    assert lines == [
        '- 3.2 to 7.8 seconds | HEAR: "add a pinch of salt"',
        "- 5.0 seconds | SEE: A man pours salt.",
    ]
    # Observations without a modality (older callers) are treated as frames
    assert "SEE:" in ReasoningAgent.format_evidence({"timestamp_sec": 1.0, "description": "x"})


# ---------- orchestrator ----------

class Reasoner:
    def __init__(self):
        self.seen = []

    def run(self, question, observations, **kwargs):
        self.seen.append([(o["modality"], o["timestamp_sec"]) for o in observations])
        text = " ".join(o["description"] for o in observations)
        return {
            "question": question, "answer": text, "observations": observations,
            "llm_stats": {"calls": 1, "prompt_tokens": 1, "reused_tokens": 0,
                          "generated_tokens": 1, "prefill_sec": 0.0, "decode_sec": 0.0},
        }


class SlowRetrieval:
    def __init__(self, starts):
        self.starts = starts

    def run(self, question):
        self.starts.append((time.perf_counter(), threading.get_ident()))
        time.sleep(0.2)
        return [{"frame_id": 0, "timestamp_sec": 5.0, "score": 0.3}]


class Vision:
    def run(self, retrieved_frames, **kwargs):
        return [{**f, "description": "a man pours salt into boiling water"} for f in retrieved_frames]


class SlowAudio:
    def __init__(self, starts):
        self.starts = starts

    def run(self, question):
        self.starts.append((time.perf_counter(), threading.get_ident()))
        time.sleep(0.2)
        return [{"modality": "audio", "timestamp_sec": 1.0, "end_sec": 4.0, "score": 0.6,
                 "description": "boiling water with salt"}]


def test_both_branches_run_in_parallel_and_merge_once_in_time_order():
    starts, reasoner = [], Reasoner()
    orchestrator = AgentOrchestrator(
        SlowRetrieval(starts), Vision(), reasoner, CriticAgent(), audio_agent=SlowAudio(starts)
    )

    began = time.perf_counter()
    result = orchestrator.run("What happens?")
    elapsed = time.perf_counter() - began

    assert (result["route"]["use_visual"], result["route"]["use_audio"]) == (True, True)
    assert starts[0][1] != starts[1][1]          # two threads
    assert elapsed < 0.35                         # 0.2s + 0.2s overlapped, not added
    assert reasoner.seen == [[("audio", 1.0), ("visual", 5.0)]]  # merged once, sorted
    assert result["verified"] is True


def test_audio_only_file_skips_the_visual_branch():
    starts, reasoner = [], Reasoner()
    result = AgentOrchestrator(
        None, None, reasoner, CriticAgent(), audio_agent=SlowAudio(starts)
    ).run("What happens?")

    assert [o["modality"] for o in result["timeline"]] == ["audio"]
    assert result["timings"]["retrieval"] == 0.0


def test_no_evidence_ends_without_calling_the_model():
    reasoner = Reasoner()
    result = AgentOrchestrator(None, None, reasoner, CriticAgent()).run("Anything?")
    assert result["answer"] == "No relevant evidence found."
    assert reasoner.seen == []
