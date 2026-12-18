#!/usr/bin/env python3
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path


AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a"}


def ensure_ffmpeg():
    if shutil.which("ffmpeg"):
        return

    apt_get = shutil.which("apt-get")
    if not apt_get:
        raise RuntimeError("ffmpeg tidak ditemukan dan apt-get tidak tersedia.")

    if os.geteuid() == 0:
        prefix = []
    else:
        sudo = shutil.which("sudo")
        if not sudo:
            raise RuntimeError("ffmpeg tidak ditemukan dan sudo tidak tersedia untuk instalasi.")
        prefix = [sudo, "-A"]

    subprocess.run(prefix + [apt_get, "update"], check=True)
    subprocess.run(prefix + [apt_get, "install", "-y", "ffmpeg"], check=True)

    if not shutil.which("ffmpeg"):
        raise RuntimeError("Instalasi selesai, tetapi ffmpeg tetap tidak ditemukan.")


def format_duration(seconds):
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}"


def main():
    workspace = Path(__file__).resolve().parent
    audio_files = sorted(
        (
            path
            for path in workspace.iterdir()
            if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
        ),
        key=lambda path: path.name,
    )
    if not audio_files:
        raise RuntimeError(f"Tidak ada file audio ({', '.join(sorted(AUDIO_EXTENSIONS))}) di {workspace}.")

    ensure_ffmpeg()

    output_dir = workspace / "output_dataset"
    chunks_dir = output_dir / "chunks"
    output_dir.mkdir(exist_ok=True)
    chunks_dir.mkdir(exist_ok=True)

    dataset_path = output_dir / "mama_ghufron_dataset.wav"
    inputs = []
    for index, path in enumerate(audio_files):
        inputs.extend(["-i", str(path)])

    audio_streams = "".join(f"[{index}:a:0]" for index in range(len(audio_files)))
    filters = (
        f"{audio_streams}concat=n={len(audio_files)}:v=0:a=1,"
        "silenceremove=start_periods=1:start_duration=0.4:"
        "start_threshold=-35dB:start_silence=0.4:"
        "stop_periods=-1:stop_duration=0.4:"
        "stop_threshold=-35dB:stop_silence=0.4,"
        "loudnorm=I=-16:LRA=11:TP=-1.5,"
        "aresample=40000,aformat=sample_fmts=s16:channel_layouts=mono[out]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            *inputs,
            "-filter_complex",
            filters,
            "-map",
            "[out]",
            "-vn",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "40000",
            "-ac",
            "1",
            str(dataset_path),
        ],
        check=True,
    )

    for stale_chunk in chunks_dir.glob("chunk_[0-9][0-9][0-9].wav"):
        stale_chunk.unlink()

    with wave.open(str(dataset_path), "rb") as source:
        params = source.getparams()
        frames_per_chunk = params.framerate * 10
        chunk_number = 1
        while frames := source.readframes(frames_per_chunk):
            frame_size = params.nchannels * params.sampwidth
            frame_count = len(frames) // frame_size
            chunk_path = chunks_dir / f"chunk_{chunk_number:03d}.wav"
            with wave.open(str(chunk_path), "wb") as chunk:
                chunk.setparams(
                    (
                        params.nchannels,
                        params.sampwidth,
                        params.framerate,
                        frame_count,
                        params.comptype,
                        params.compname,
                    )
                )
                chunk.writeframes(frames)
            chunk_number += 1

    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe tidak ditemukan setelah ffmpeg tersedia.")
    probe = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(dataset_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    duration = float(probe.stdout.strip())
    chunk_count = sum(1 for _ in chunks_dir.glob("chunk_[0-9][0-9][0-9].wav"))

    print(f"File audio digabung: {len(audio_files)}")
    print(f"Durasi akhir: {format_duration(duration)}")
    print(f"File dataset: {dataset_path}")
    print(f"Jumlah klip 10 detik: {chunk_count}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
