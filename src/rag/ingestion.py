import glob
import logging
import os
from pathlib import Path

from src import config
from src.helpers import save_json

logger = logging.getLogger(__name__)


def download_youtube_audio(url: str, output_dir: str = config.DOWNLOADS_DIR) -> str:
    import yt_dlp

    download_folder = Path(output_dir)
    download_folder.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": str(download_folder / "%(title)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    logger.info("Downloading YouTube audio: %s", url)
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info)


def convert_to_wav(input_path: str, output_path: str | None = None) -> str:
    from pydub import AudioSegment

    if output_path is None:
        base, _ = os.path.splitext(input_path)
        output_path = f"{base}_converted.wav"

    logger.info("Converting to 16kHz mono WAV: %s", input_path)
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)
    audio.export(output_path, format="wav")
    return output_path


def split_audio(
    input_path: str,
    output_folder: str | None = None,
    chunk_minutes: int = config.AUDIO_CHUNK_MINUTES,
    progress_callback=None,
) -> list[str]:
    from pydub import AudioSegment

    audio = AudioSegment.from_file(input_path)
    chunk_length = chunk_minutes * 60 * 1000

    out_dir = Path(output_folder) if output_folder else Path(input_path).parent / "audio_chunks"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Clear leftover chunks from previous runs before exporting new ones
    for old_file in glob.glob(str(out_dir / "*.wav")):
        try:
            os.remove(old_file)
        except OSError:
            pass

    chunk_files = []
    total_chunks = (len(audio) + chunk_length - 1) // chunk_length
    for i, start in enumerate(range(0, len(audio), chunk_length)):
        chunk = audio[start : min(start + chunk_length, len(audio))]
        chunk_path = out_dir / f"chunk_{i + 1:03d}.wav"
        chunk.export(chunk_path, format="wav")
        chunk_files.append(str(chunk_path))
        if progress_callback:
            progress_callback(i + 1, total_chunks, f"Chunk {i + 1}/{total_chunks} created")

    return chunk_files


def transcribe_chunks(
    chunks_dir: str = config.AUDIO_CHUNKS_DIR,
    output_file: str | None = config.TRANSCRIPTION_FILE,
    model_name: str = config.WHISPER_MODEL,
    task: str = config.WHISPER_TASK,
    language: str | None = None,
    progress_callback=None,
) -> list[dict]:
    import whisper

    files = sorted(glob.glob(os.path.join(chunks_dir, "*.wav")))
    if not files:
        raise FileNotFoundError(f"No WAV chunks found in directory: {chunks_dir}")

    if progress_callback:
        progress_callback(0, len(files), f"Loading Whisper model '{model_name}'...")

    logger.info("Loading Whisper '%s' model (%d chunk(s))", model_name, len(files))
    model = whisper.load_model(model_name)
    all_segments = []
    current_offset = 0.0

    for index, file_path in enumerate(files):
        if progress_callback:
            progress_callback(index, len(files), f"Transcribing chunk {index + 1}/{len(files)}...")

        kwargs = {"fp16": False, "task": task}
        if language and language != "auto":
            kwargs["language"] = language

        result = model.transcribe(file_path, **kwargs)
        for seg in result["segments"]:
            all_segments.append(
                {
                    "start": round(seg["start"] + current_offset, 2),
                    "end": round(seg["end"] + current_offset, 2),
                    "text": seg["text"].strip(),
                }
            )

        # Track actual duration of each chunk so timestamps stay aligned across chunks
        try:
            from pydub import AudioSegment

            current_offset += len(AudioSegment.from_file(file_path)) / 1000.0
        except Exception:
            current_offset += config.AUDIO_CHUNK_MINUTES * 60.0

    if progress_callback:
        progress_callback(len(files), len(files), "Saving transcription JSON...")

    if output_file:
        save_json(all_segments, output_file)
    return all_segments


def ingest(
    audio_file: str | None = None,
    youtube_url: str | None = None,
    model_name: str = config.WHISPER_MODEL,
    task: str = config.WHISPER_TASK,
    on_step=None,
) -> list[dict]:
    step = on_step or (lambda msg: None)

    if youtube_url and not audio_file:
        step("Downloading YouTube Audio...")
        audio_file = download_youtube_audio(youtube_url)
    if not audio_file:
        raise ValueError("Provide a YouTube URL or an audio/video file.")

    step("Converting & Splitting Audio Chunks...")
    wav_file = convert_to_wav(audio_file)
    split_audio(wav_file, output_folder=config.AUDIO_CHUNKS_DIR)

    step("Transcribing with Whisper AI...")
    return transcribe_chunks(model_name=model_name, task=task)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.rag.ingestion <youtube_url | audio_file>")
        sys.exit(1)
    src_arg = sys.argv[1]
    is_url = src_arg.startswith("http")
    segs = ingest(audio_file=None if is_url else src_arg, youtube_url=src_arg if is_url else None, on_step=print)
    print(f"Done: {len(segs)} segments -> {config.TRANSCRIPTION_FILE}")
