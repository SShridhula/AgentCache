# AgentCache

Ask questions about a video or audio file and get an answer backed by timestamps. AgentCache runs entirely on small open models, and caches the slow steps so follow-up questions on the same file are much faster.

It handles videos with sound, silent videos, and audio-only files (`.wav`, `.mp3`, `.m4a`).

## How it works

```mermaid
flowchart LR
    F[Video or audio file] --> P[Probe streams]
    P --> R{Router}
    R -->|seen| S[SEE<br/>CLIP search + SmolVLM captions]
    R -->|heard| H[HEAR<br/>Whisper transcript + bge search]
    S --> M[Merge into one timeline]
    H --> M
    M --> Q[Qwen writes the answer]
    Q --> C{Critic}
    C -->|unsupported timestamp| Q
    C -->|ok| A[Answer + evidence]
```

1. **Router:** keyword rules decide whether a question needs the frames, the speech, or both.
2. **SEE:** CLIP finds the frames closest to the question, and SmolVLM describes them.
3. **HEAR:** Whisper transcribes the speech, and bge finds the closest transcript chunks.
4. **Reason:** Qwen answers using only that evidence, in time order.
5. **Critic:** a rule-based check. It sends the answer back once if it cites a timestamp that isn't in the evidence, and flags answers that share few words with it.

The flow is a [LangGraph](https://github.com/langchain-ai/langgraph) graph, defined in [`langgraph_orchestrator.py`](src/agents/langgraph_orchestrator.py).

| Job | Model |
|---|---|
| Frame search | CLIP ViT-B-32 (LAION-2B) |
| Frame captions | SmolVLM-500M-Instruct |
| Speech to text | Whisper base (faster-whisper) |
| Transcript search | bge-small-en-v1.5 |
| Answers | Qwen2.5-1.5B-Instruct (3B on a GPU, via `reasoning.model_name`) |

## What is cached

| Cache | Skips | Stored | Reused when |
|---|---|---|---|
| Frame embeddings | Running CLIP on every frame | Disk | Same file, sampling settings and CLIP model |
| Frame captions | One SmolVLM call per frame | Disk | The same frame is retrieved again |
| Transcript and index | Running Whisper | Disk | Same file and Whisper settings |
| Prefix KV | Qwen re-reading the start of a prompt | Memory | The next prompt starts with the same tokens |

Disk caches are keyed by a hash of the file's contents plus the settings that affect the result, so renaming a file still hits the cache and changing a setting never returns stale data.

## Setup

You need about 10 GB of free memory and 6 GB of disk space for the models, which download on first use. An NVIDIA GPU is used if there is one; otherwise everything runs on the CPU.

```bash
git clone https://github.com/SShridhula/AgentCache.git
cd AgentCache
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Run every command from the repository root.

**Web demo**, at http://127.0.0.1:7860 once the models have loaded:

```bash
python -m scripts.demo_app
```

**Command line:**

```bash
python -m src.pipeline --video talk.mp4 --question "What did they say to add to the water?"
```

**Benchmark**, comparing a cold run, a new question and a repeated question on one file:

```bash
python -m scripts.benchmark --video talk.mp4 \
  --question "What is happening in the video?" \
  --followup "What did they say to add to the water?"
```

Add `--no-prefix-cache` to measure without prefix KV reuse. Results are saved to `results/benchmark.json`.

**NExTQA evaluation**, best run on a GPU. It currently tests frames only, not speech:

```bash
python -m scripts.test_kaggle_workflow --num-videos 5 --max-q 3
```

## Results

Seconds per stage on an Apple silicon Mac (CPU only), for one 8-second test video with speech:

| Stage | First question | Same question again |
|---|---:|---:|
| CLIP frame embeddings | 0.27 | 0.00 |
| Whisper transcript | 1.34 | 0.00 |
| SmolVLM captions (5 frames) | 5.92 | 0.00 |
| Qwen answer | 4.05 | 2.54 |

These come from a single run on a small synthetic clip, so treat them as an illustration rather than a benchmark. Part of Qwen's improvement is first-run warm-up. Accuracy and GPU results are still to come.

Prefix KV reuse speeds up reading the prompt, not writing the answer. It helps most on retries and on follow-up questions that use the same evidence.

## Configuration

Settings are in [`configs/default.yaml`](configs/default.yaml). The most useful ones:

| Setting | Default | Effect |
|---|---|---|
| `video.max_frames` | 120 | At 1 frame per second, only the first 2 minutes of video are searched |
| `retrieval.top_k` | 8 | Frames CLIP picks as closest to the question |
| `retrieval.uniform_frames` | 4 | Frames spread evenly over the video, added for whole-video questions |
| `reasoning.model_name` | Qwen/Qwen2.5-1.5B-Instruct | Qwen2.5-3B-Instruct answers better if you have a GPU |
| `audio.enabled` | true | Turn off to answer from frames only |
| `audio.whisper_model` | base | Larger models are slower but more accurate |
| `reasoning.max_new_tokens` | 128 | Longest answer Qwen can write |
| `cache.enabled` | true | Turns all four caches on or off |

## Tests

```bash
python -m pytest tests
```

The tests use tiny or fake models, so they need no downloads.

## Limitations

- Frames after the first 2 minutes are ignored by default, although the whole audio track is transcribed.
- The router matches keywords, so an unusually worded question can be sent to the wrong kind of evidence.
- The critic checks timestamps and word overlap. "Verified" does not guarantee that an answer is correct.
- Cached captions and transcripts stay in `./cache` until you delete them.

## Project layout

```
configs/    settings
scripts/    demo, benchmark and NExTQA evaluation
src/
  agents/          router, retrieval, vision, audio, reasoning, critic, LangGraph flow
  cache/           the four caches
  preprocessing/   frames, audio, embeddings and search indexes
  metrics/         GPU profiler
  models.py        loads each model once per process
  pipeline.py      answers one question end to end
tests/
```
