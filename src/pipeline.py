import argparse
import time

from .preprocessing.media_probe import probe_media
from .preprocessing.video_loader import compute_video_hash, extract_frames
from .preprocessing.vector_store import FaissVectorStore, FrameMetadata
from .cache.embedding_cache import EmbeddingCache
from .cache.vlm_cache import VLMCache
from .agents import AgentOrchestrator, AudioRetrievalAgent, RetrievalAgent, RouterAgent
from .models import get_audio_models, get_models, load_config


def prepare_video(video_path, config, embedder, use_cache=True):
    """Extract frames and build (or load) the CLIP FAISS index.

    Returns (frames, store, embedding_cache_hit, timings).
    """
    use_cache = use_cache and config["cache"]["enabled"]
    timings = {}

    # 1. Extract video frames.
    start = time.perf_counter()
    frames = extract_frames(
        video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"]
    )
    timings["frame_extract"] = time.perf_counter() - start

    if not frames:
        raise ValueError("No frames extracted from video.")

    print(f"Extracted {len(frames)} frames.")

    # 2. Load the CLIP embeddings and FAISS index from cache, or build them.
    start = time.perf_counter()
    cache = EmbeddingCache(config["cache"]["cache_dir"])
    cache_path = cache.get_cache_path(
        video_path=video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"],
        model_name=config["clip"]["model_name"],
        pretrained=config["clip"]["pretrained"]
    )

    cached_data = cache.load(cache_path) if use_cache else None

    if cached_data is None:
        print("\nEmbedding cache MISS. Generating image embeddings...")

        embeddings = embedder.encode_images(
            [frame.image for frame in frames],
            batch_size=config["clip"]["batch_size"]
        )
        print(f"Generated embeddings: {embeddings.shape}")

        store = FaissVectorStore(dim=embeddings.shape[1])
        store.add(
            embeddings,
            [
                FrameMetadata(
                    frame_id=frame.frame_id,
                    timestamp_sec=frame.timestamp_sec
                )
                for frame in frames
            ]
        )

        if use_cache:
            cache.save(cache_path, store, embeddings)

    else:
        print("\nEmbedding cache HIT. Reusing saved embeddings and FAISS index.")
        store, embeddings = cached_data
        print(f"Loaded embeddings: {embeddings.shape}")

    timings["clip"] = time.perf_counter() - start

    return frames, store, cached_data is not None, timings


def make_vlm_cache(video_path, config, vision_agent, use_cache=True, vlm_cache=None):
    """Return (vlm_cache, cache_key) for this video.

    Pass an existing vlm_cache to share one instance (and its hit stats)
    across many videos, as the Kaggle script does.
    """
    if vlm_cache is None:
        vlm_cache = VLMCache(
            cache_root=config["cache"]["cache_dir"],
            enabled=use_cache and config["cache"]["enabled"],
        )
    cache_key = vlm_cache.get_cache_key(
        video_path=video_path,
        sample_fps=config["video"]["sample_fps"],
        max_frames=config["video"]["max_frames"],
        vlm_model_name=vision_agent.model_name,
        prompt_version=vision_agent.PROMPT_VERSION,
    )
    return vlm_cache, cache_key


def prefix_cache_enabled(config, use_cache=True):
    """Whether Qwen should reuse KV states between prompts."""
    cache_config = config["cache"]
    return (
        use_cache
        and cache_config["enabled"]
        and cache_config.get("prefix_cache", True)
    )


def prepare_audio(media_path, config, audio_models, use_cache=True, media_hash=None):
    """Transcribe the audio and build (or load) the transcript search index.

    Returns (transcript_index or None if no speech, audio_info, timings).
    """
    # Imported here so the visual-only path does not need the audio packages
    from .cache.transcript_cache import TranscriptCache
    from .preprocessing.transcript_index import TranscriptIndex, chunk_segments

    audio_config = config["audio"]
    cache = TranscriptCache(
        config["cache"]["cache_dir"],
        enabled=use_cache and config["cache"]["enabled"],
    )
    media_hash = media_hash or compute_video_hash(media_path)
    transcript_key = cache.transcript_key(
        media_hash, audio_models.transcriber.settings()
    )
    timings = {}

    # 1. Speech to text (Whisper), cached per file + Whisper settings.
    start = time.perf_counter()
    cached = cache.load_transcript(transcript_key)
    if cached is None:
        print("\nTranscript cache MISS. Running Whisper...")
        segments, language = audio_models.transcriber.transcribe(media_path)
        cache.save_transcript(transcript_key, segments, language)
    else:
        print("\nTranscript cache HIT. Reusing saved transcript.")
        segments, language = cached
    timings["transcribe"] = time.perf_counter() - start
    print(f"Transcript: {len(segments)} segments, language={language}")

    audio_info = {
        "transcript_cache_hit": cached is not None,
        "language": language,
        "transcript": segments,
        "num_chunks": 0,
    }

    if not segments:
        timings["audio_embed"] = 0.0
        return None, audio_info, timings

    # 2. Chunks -> text embeddings -> FAISS, cached per transcript + settings.
    start = time.perf_counter()
    index_dir = cache.index_dir(
        transcript_key,
        {
            "chunk_max_sec": audio_config["chunk_max_sec"],
            "chunk_overlap_segments": audio_config["chunk_overlap_segments"],
            "text_model": audio_config["text_model"],
        },
    )
    index = cache.load_index(index_dir)
    if index is None:
        chunks = chunk_segments(
            segments,
            max_chunk_sec=audio_config["chunk_max_sec"],
            overlap_segments=audio_config["chunk_overlap_segments"],
        )
        embedder = audio_models.text_embedder
        index = TranscriptIndex(dim=embedder.dim)
        index.add(embedder.encode_passages([c.text for c in chunks]), chunks)
        cache.save_index(index_dir, index)
    timings["audio_embed"] = time.perf_counter() - start

    audio_info["num_chunks"] = len(index.chunks)
    return index, audio_info, timings


def answer_question(
    media_path,
    question,
    config,
    models=None,
    use_cache=True,
    prefix_cache=True,
    top_k=None,
    route_text=None,
    options=None,
):
    """Answer one question about a video, a silent video or an audio file.

    route_text: what the router reads, when the question carries extra text
    such as answer options or instructions (benchmarks pass the bare question).
    options: multiple-choice options ("A. ...", "B. ..."). When given, the
    answer is the option Qwen scores highest and result["choice"] its letter.

    Models load on the first call and stay in memory for later calls in the
    same process. result["timings"] holds seconds per stage.
    """
    t_total = time.perf_counter()
    timings = {}

    # 1. What is in the file?
    start = time.perf_counter()
    media = probe_media(media_path)
    use_audio = media.has_audio and config.get("audio", {}).get("enabled", True)
    timings["probe"] = time.perf_counter() - start

    if not media.has_video and not use_audio:
        raise ValueError(f"{media_path} has no video stream and no usable audio.")

    # 2. Load models (instant after the first call). Qwen and the critic are
    # needed for every file, so the visual models load with them.
    if models is None:
        models, model_load = get_models(config)
    else:
        model_load = 0.0

    # 3. Visual side: frames + CLIP index + VLM description cache.
    retrieval_agent = vision_agent = vlm_cache = vlm_cache_key = None
    frames, embedding_hit = [], None

    if media.has_video:
        frames, store, embedding_hit, video_timings = prepare_video(
            media_path, config, models.embedder, use_cache=use_cache
        )
        timings.update(video_timings)

        start = time.perf_counter()
        vlm_cache, vlm_cache_key = make_vlm_cache(
            media_path, config, models.vision_agent, use_cache=use_cache
        )
        timings["cache_setup"] = time.perf_counter() - start

        retrieval_agent = RetrievalAgent(
            embedder=models.embedder,
            vector_store=store,
            frames=frames,
            top_k=top_k or config["retrieval"]["top_k"],
            uniform_frames=config["retrieval"].get("uniform_frames", 0),
        )
        vision_agent = models.vision_agent

    # 4. Audio side: Whisper transcript + text index (Whisper loads on first use).
    audio_agent, audio_info = None, None

    if use_audio:
        audio_models, audio_load = get_audio_models(config)
        model_load += audio_load

        transcript_index, audio_info, audio_timings = prepare_audio(
            media_path, config, audio_models, use_cache=use_cache
        )
        timings.update(audio_timings)

        if transcript_index is not None:
            audio_agent = AudioRetrievalAgent(
                text_embedder=audio_models.text_embedder,
                transcript_index=transcript_index,
                top_k=config["audio"]["top_k"],
            )

    # 5. Run the agents: route -> see / hear -> merge -> reason -> verify.
    orchestrator = AgentOrchestrator(
        retrieval_agent=retrieval_agent,
        vision_agent=vision_agent,
        reasoning_agent=models.reasoning_agent,
        critic_agent=models.critic_agent,
        use_prefix_cache=(
            prefix_cache and prefix_cache_enabled(config, use_cache)
        ),
        audio_agent=audio_agent,
        router_agent=RouterAgent(
            force_both=config.get("audio", {}).get("force_both", False)
        ),
    )
    result = orchestrator.run(
        question,
        vlm_cache=vlm_cache,
        vlm_cache_key=vlm_cache_key,
        route_text=route_text,
        options=options,
    )

    timings = {"model_load": model_load, **timings, **result["timings"]}
    timings["total"] = time.perf_counter() - t_total

    result["timings"] = timings
    result["media"] = {
        "has_video": media.has_video,
        "has_audio": media.has_audio,
        "has_speech": audio_agent is not None,
        "duration_sec": media.duration_sec,
    }
    result["embedding_cache_hit"] = embedding_hit
    result["vlm_cache_hits"] = vlm_cache.stats.hits if vlm_cache else 0
    result["vlm_cache_misses"] = vlm_cache.stats.misses if vlm_cache else 0
    result["audio"] = audio_info
    # In-memory frames for UIs (the demo's gallery); not printed or saved
    result["frame_images"] = {f.frame_id: f.image for f in frames}

    return result


def run_pipeline(
    video_path,
    question,
    config_path="configs/default.yaml",
    models=None,
    use_cache=True,
    verbose=True,
    prefix_cache=True,
):
    """CLI entry point: load the config file, answer, and print the result."""
    result = answer_question(
        video_path,
        question,
        load_config(config_path),
        models=models,
        use_cache=use_cache,
        prefix_cache=prefix_cache,
    )

    if verbose:
        print_result(result)

    return result


def print_result(result):
    print("\n" + "=" * 50)
    print("AGENTCACHE FINAL RESULT")
    print("=" * 50)

    media = result["media"]
    print(
        f"\nFile: video={media['has_video']} | audio={media['has_audio']} "
        f"| speech={media['has_speech']}"
    )
    if result.get("route"):
        print(f"Router: {result['route']['reason']}")

    print("\nQuestion:", result["question"])
    print("\nAnswer:", result["answer"])
    print("\nVerified:", result["verified"])
    print("\nEvidence Coverage:", result.get("evidence_coverage"))
    print("Retries:", result.get("retry_count", 0))

    print("\nEvidence timeline:")
    for item in result["timeline"]:
        if item.get("modality") == "audio":
            print(
                f"  {item['timestamp_sec']}-{item['end_sec']}s HEAR: "
                f"\"{item['description']}\""
            )
        else:
            print(f"  {item['timestamp_sec']}s SEE: {item['description']}")

    if media["has_video"]:
        total_lookups = result["vlm_cache_hits"] + result["vlm_cache_misses"]
        hit_rate = result["vlm_cache_hits"] / total_lookups if total_lookups else 0.0
        print(
            f"\nEmbedding Cache: {'HIT' if result['embedding_cache_hit'] else 'MISS'}"
            f" | VLM Cache -> Hits: {result['vlm_cache_hits']} | "
            f"Misses: {result['vlm_cache_misses']} ({hit_rate:.0%})"
        )

    if result["audio"] is not None:
        audio = result["audio"]
        print(
            f"Transcript Cache: {'HIT' if audio['transcript_cache_hit'] else 'MISS'}"
            f" | {len(audio['transcript'])} segments, {audio['num_chunks']} chunks"
            f" | language={audio['language']}"
        )

    llm = result["llm_stats"]
    print(
        f"Prefix KV Cache -> Reused {llm['reused_tokens']} of "
        f"{llm['prompt_tokens']} prompt tokens in {llm['calls']} Qwen call(s) | "
        f"Reading: {llm['prefill_sec']:.2f}s | Writing: {llm['decode_sec']:.2f}s"
    )

    print("\nStage timings (s):")
    for stage, seconds in result["timings"].items():
        print(f"  {stage:16s} {seconds:8.2f}")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="AgentCache Multi-Agent Video Analysis"
    )

    parser.add_argument("--video", required=True, help="Video (.mp4) or audio (.wav/.mp3/.m4a) file")
    parser.add_argument("--question", required=True)
    parser.add_argument("--config", default="configs/default.yaml")

    args = parser.parse_args()

    run_pipeline(
        video_path=args.video,
        question=args.question,
        config_path=args.config,
    )
