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

### Video-MME on a Kaggle T4 GPU

[Video-MME](https://video-mme.github.io/) is a public video question-answering benchmark. This run used a sample of it: 20 short videos (under 2 minutes each), picked evenly across the benchmark's topics, with 3 questions per video, so 60 questions in all. The hardware was one Tesla T4 GPU. The models were SmolVLM-500M, Qwen2.5-1.5B, CLIP ViT-B/32, Whisper base and bge-small.

Each setting starts with an empty cache. Within a setting, a video's first question pays for frame embeddings, the transcript and new captions; its later questions can reuse them.

| Setting | Mean latency | p95 | 1st question per video | Follow-up questions | Caption cache hits | Qwen prompt tokens reused | Questions that used audio | Retries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `visual`: frames only, caches on | 15.10s | 20.43s | 17.27s | 14.02s | 14.3% | 24.3% | 0% | 0.0 |
| `router`: frames + speech, caches on | 14.69s | 21.48s | 16.85s | 13.61s | 14.6% | 22.7% | 46.7% | 0.0 |
| `nocache`: frames + speech, caches off | 16.96s | 20.77s | 15.08s | 17.91s | 0% | 0% | 66.7% | 0.0 |

`nocache` ran on 5 of the 20 videos (15 questions). On those same 15 questions:

| | Caches off | Caches on | Speed-up |
|---|---:|---:|---:|
| Mean latency | 16.96s | 14.16s | 1.20x |
| Follow-up questions | 17.91s | 13.80s | 1.30x |

Both runs gave the same answers on those 15 questions, so caching changed only the speed.

**Mean seconds per stage:**

| Stage | Caches on (`router`) | Caches off (`nocache`) |
|---|---:|---:|
| Frame extraction | 3.40 | 3.04 |
| CLIP frame embeddings | 0.45 | 1.30 |
| Whisper transcript | 0.29 | 1.14 |
| Transcript embeddings | 0.01 | 0.02 |
| SmolVLM captions | 8.22 | 9.19 |
| Qwen answer | 2.23 | 2.20 |
| Routing, retrieval and critic | 0.02 | 0.03 |
| **Total** | **14.69** | **16.96** |

The `router` column averages all 60 questions and `nocache` its 15, so compare individual stages rather than small differences in the totals.

**What the numbers show:**

- **The embedding and transcript caches work.** Cached CLIP embeddings cut that stage from 1.30s to 0.45s, and cached transcripts cut Whisper from 1.14s to 0.29s per question.
- **Captions are the bottleneck.** SmolVLM takes over half of each question's time. Only about 14% of captions came from the cache, because each question retrieves mostly different frames.
- **Frames are decoded again for every question,** at 3.4s each time, even with caching on. The cache stores frame embeddings, but not the decoded frames.
- **There were no critic retries,** so Qwen ran once per question at about 2.2s. About a quarter of its prompt tokens were reused from the prefix KV cache.
- **The router used speech on 47% of questions** and skipped Whisper's evidence on the rest.

The next speed-ups follow from this:

- Cache the decoded frames.
- Caption frames in batches on the GPU.
- Add frames that are spread evenly over the video. Every question on that video reuses them, which raises the caption cache hit rate.

This run used 5 frames per question and generated answers as text. The current defaults are 8 CLIP frames plus 4 evenly spaced frames, with answers picked by letter score.

To reproduce, run [`notebooks/kaggle_eval.ipynb`](notebooks/kaggle_eval.ipynb) on Kaggle, or run `python -m scripts.eval_videomme` on any GPU machine.

### Single clip on a Mac

Seconds per stage on an Apple silicon Mac (CPU only), for one 8-second test video with speech:

| Stage | First question | Same question again |
|---|---:|---:|
| CLIP frame embeddings | 0.27 | 0.00 |
| Whisper transcript | 1.34 | 0.00 |
| SmolVLM captions (5 frames) | 5.92 | 0.00 |
| Qwen answer | 4.05 | 2.54 |

These come from a single run on a small synthetic clip, so treat them as an illustration rather than a benchmark. Part of Qwen's improvement is first-run warm-up.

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
