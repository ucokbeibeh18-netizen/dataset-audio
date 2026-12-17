#!/usr/bin/env python3
import asyncio
import gc
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from pathlib import Path

import edge_tts
import gradio as gr
import infer_rvc_python.main as rvc_backend
import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from infer_rvc_python import BaseLoader
from safetensors.torch import save_file


TITLE = "Studio Dubbing AI - Mama Ghufron (RVC v2)"
WORKSPACE = Path(__file__).resolve().parent
RVC_MODEL = WORKSPACE / "rvc_model" / "mama_ghufron_250e_19000s.pth"
RVC_INDEX = WORKSPACE / "rvc_model" / "mama_ghufron.index"
PRETRAINED_DIR = WORKSPACE / "pretrained"
RMVPE_PATH = PRETRAINED_DIR / "rmvpe.pt"
RMVPE_URL = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt"
CONTENTVEC_REPO = "lengyue233/content-vec-best"
CONTENTVEC_DIR = PRETRAINED_DIR / "contentvec"
TAG = "mama_ghufron"
CONVERTER = None
CONVERTER_LOCK = threading.Lock()
MAX_EDGE_CHARS = 3500
ORIGINAL_TORCH_LOAD = torch.load
ORIGINAL_RVC_MODEL_LOADER = rvc_backend.load_trained_model


def load_mapped_checkpoint(file, *args, **kwargs):
    model_paths = {RVC_MODEL.resolve(), RMVPE_PATH.resolve()}
    if isinstance(file, (str, Path)) and Path(file).resolve() in model_paths:
        kwargs.setdefault("mmap", True)
    return ORIGINAL_TORCH_LOAD(file, *args, **kwargs)


def load_rvc_model_without_checkpoint_copy(model_path, config):
    checkpoint = load_mapped_checkpoint(model_path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "config" not in checkpoint:
        raise ValueError(f"Invalid RVC checkpoint: {model_path}")

    checkpoint_config = checkpoint["config"]
    checkpoint_config[-3] = checkpoint["weight"]["emb_g.weight"].shape[0]
    sample_rate = checkpoint_config[-1]
    pitch_enabled = checkpoint.get("f0", 1)
    version = checkpoint.get("version", "v1")

    if version == "v1":
        model_type = (
            rvc_backend.SynthesizerTrnMs256NSFsid
            if pitch_enabled
            else rvc_backend.SynthesizerTrnMs256NSFsid_nono
        )
    elif version == "v2":
        model_type = (
            rvc_backend.SynthesizerTrnMs768NSFsid
            if pitch_enabled
            else rvc_backend.SynthesizerTrnMs768NSFsid_nono
        )
    else:
        raise ValueError(f"Unsupported RVC version: {version}")

    with torch.device("meta"):
        net_g = model_type(*checkpoint_config, is_half=config.is_half)
    del net_g.enc_q
    net_g.load_state_dict(checkpoint["weight"], strict=False, assign=True)
    checkpoint["weight"].clear()
    net_g.eval().to(config.device)
    if config.is_half:
        net_g.half()
    else:
        net_g.float()

    speaker_count = checkpoint_config[-3]
    pipe = rvc_backend.VC(sample_rate, config)
    del checkpoint
    gc.collect()
    return speaker_count, sample_rate, net_g, pipe, {"f0": pitch_enabled}, version


rvc_backend.load_trained_model = load_rvc_model_without_checkpoint_copy


def download_if_missing(path, url):
    if path.is_file() and path.stat().st_size:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".download")
    try:
        urllib.request.urlretrieve(url, temporary_path)
        if not temporary_path.stat().st_size:
            raise RuntimeError(f"File pretrained kosong: {path.name}")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def ensure_pretrained_models():
    download_if_missing(RMVPE_PATH, RMVPE_URL)


def get_contentvec_path():
    CONTENTVEC_DIR.mkdir(parents=True, exist_ok=True)
    config_path = CONTENTVEC_DIR / "config.json"
    weights_path = CONTENTVEC_DIR / "model.safetensors"
    if config_path.is_file() and weights_path.is_file():
        return str(CONTENTVEC_DIR)

    cache_dir = PRETRAINED_DIR / ".hf-cache"
    snapshot_path = Path(
        snapshot_download(
            repo_id=CONTENTVEC_REPO,
            cache_dir=str(cache_dir),
            allow_patterns=["config.json", "pytorch_model.bin"],
        )
    )

    if not config_path.exists():
        shutil.copy2(snapshot_path / "config.json", config_path)
    if not weights_path.exists():
        temporary_weights = weights_path.with_suffix(".safetensors.tmp")
        state_dict = torch.load(
            snapshot_path / "pytorch_model.bin",
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        save_file(state_dict, str(temporary_weights))
        del state_dict
        gc.collect()
        temporary_weights.replace(weights_path)
    shutil.rmtree(cache_dir, ignore_errors=True)

    return str(CONTENTVEC_DIR)


def get_converter():
    global CONVERTER

    if CONVERTER is None:
        if not RVC_MODEL.is_file():
            raise gr.Error(f"Model RVC tidak ditemukan: {RVC_MODEL}")
        if not RVC_INDEX.is_file():
            raise gr.Error(f"Index RVC tidak ditemukan: {RVC_INDEX}")
        ensure_pretrained_models()
        contentvec_path = get_contentvec_path()
        CONVERTER = BaseLoader(
            only_cpu=True,
            hubert_path=contentvec_path,
            rmvpe_path=str(RMVPE_PATH),
        )
    return CONVERTER


def export_results(audio, sample_rate):
    audio = np.asarray(audio).squeeze()
    if audio.ndim != 1 or not audio.size:
        raise gr.Error("Inference tidak menghasilkan audio yang dapat diputar.")

    wav_handle = tempfile.NamedTemporaryFile(
        prefix="mama-ghufron-", suffix=".wav", delete=False
    )
    mp3_handle = tempfile.NamedTemporaryFile(
        prefix="mama-ghufron-", suffix=".mp3", delete=False
    )
    wav_handle.close()
    mp3_handle.close()
    wav_path = Path(wav_handle.name)
    mp3_path = Path(mp3_handle.name)

    sf.write(wav_path, audio, int(sample_rate), subtype="PCM_16")
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-qscale:a",
            "2",
            str(mp3_path),
        ],
        check=True,
        capture_output=True,
    )
    return str(wav_path), str(mp3_path)


def convert_audio(audio_path, pitch, index_rate, pitch_method):
    if not audio_path:
        raise gr.Error("Unggah rekaman suara atau pilih file audio.")

    converter = get_converter()
    with CONVERTER_LOCK:
        torch.load = load_mapped_checkpoint
        try:
            converter.apply_conf(
                tag=TAG,
                file_model=str(RVC_MODEL),
                pitch_algo=pitch_method,
                pitch_lvl=int(pitch),
                file_index=str(RVC_INDEX),
                index_influence=float(index_rate),
                envelope_ratio=0.25,
                consonant_breath_protection=0.33,
            )
            result, sample_rate = converter.generate_from_cache(
                audio_data=str(audio_path),
                tag=TAG,
            )
        finally:
            torch.load = ORIGINAL_TORCH_LOAD
    return export_results(result, sample_rate)


def split_edge_text(text):
    words = text.split()
    chunks = []
    current = ""
    for word in words:
        while len(word) > MAX_EDGE_CHARS:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(word[:MAX_EDGE_CHARS])
            word = word[MAX_EDGE_CHARS:]

        candidate = f"{current} {word}".strip()
        if len(candidate) > MAX_EDGE_CHARS and current:
            chunks.append(current)
            current = word
        else:
            current = candidate

    if current:
        chunks.append(current)
    return chunks


async def synthesize_edge_chunk(text, voice, rate, output_path):
    await edge_tts.Communicate(text, voice=voice, rate=rate).save(str(output_path))


def synthesize_script(text, voice, speaking_rate, pitch, index_rate):
    if not text or not text.strip():
        raise gr.Error("Masukkan naskah Bahasa Indonesia terlebih dahulu.")

    chunks = split_edge_text(text.strip())
    rate = f"{int(speaking_rate):+d}%"
    with tempfile.TemporaryDirectory(prefix="edge-tts-") as temporary_dir:
        temporary_path = Path(temporary_dir)
        audio_parts = []
        for index, chunk in enumerate(chunks):
            part_path = temporary_path / f"part-{index:04d}.mp3"
            asyncio.run(synthesize_edge_chunk(chunk, voice, rate, part_path))
            audio_parts.append(part_path)

        concat_path = temporary_path / "audio-list.txt"
        concat_path.write_text(
            "".join(f"file '{path.as_posix()}'\n" for path in audio_parts),
            encoding="utf-8",
        )
        base_audio_path = temporary_path / "base-audio.mp3"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_path),
                "-c",
                "copy",
                str(base_audio_path),
            ],
            check=True,
            capture_output=True,
        )

        return convert_audio(
            str(base_audio_path), pitch, index_rate, "rmvpe"
        )


def build_app():
    with gr.Blocks(title=TITLE) as demo:
        gr.Markdown(f"# {TITLE}")

        with gr.Tab("Ubah Rekaman Suara / MP3"):
            source_audio = gr.Audio(
                label="Audio input (MP3/WAV)",
                sources=["upload", "microphone"],
                type="filepath",
            )
            with gr.Row():
                speech_pitch = gr.Slider(
                    -12, 12, value=0, step=1, label="Pitch / Transpose"
                )
                speech_index = gr.Slider(
                    0, 1, value=0.75, step=0.01, label="Index Rate / Kekuatan Logat"
                )
                speech_pitch_method = gr.Dropdown(
                    choices=["rmvpe", "pm"],
                    value="rmvpe",
                    label="Metode ekstraksi nada",
                )
            convert_button = gr.Button(
                "Ubah ke Suara Mama Ghufron", variant="primary"
            )
            speech_output = gr.Audio(label="Hasil konversi (WAV)", type="filepath")
            speech_download = gr.File(label="Unduh hasil MP3")
            convert_button.click(
                fn=convert_audio,
                inputs=[
                    source_audio,
                    speech_pitch,
                    speech_index,
                    speech_pitch_method,
                ],
                outputs=[speech_output, speech_download],
            )

        with gr.Tab("Ketik Naskah Bahasa Indonesia"):
            script = gr.Textbox(
                label="Naskah dubbing Bahasa Indonesia",
                placeholder="Ketik naskah yang ingin dibacakan...",
                lines=8,
            )
            with gr.Row():
                voice = gr.Dropdown(
                    choices=["id-ID-ArdiNeural", "id-ID-GadisNeural"],
                    value="id-ID-ArdiNeural",
                    label="Suara dasar Edge TTS",
                )
                speaking_rate = gr.Slider(
                    -30, 30, value=5, step=1, label="Kecepatan Bicara (%)"
                )
                script_pitch = gr.Slider(
                    -12, 12, value=0, step=1, label="Pitch"
                )
                script_index = gr.Slider(
                    0, 1, value=0.75, step=0.01, label="Index Rate"
                )
            generate_button = gr.Button(
                "Generate Suara Mama Ghufron", variant="primary"
            )
            script_output = gr.Audio(label="Hasil dubbing (WAV)", type="filepath")
            script_download = gr.File(label="Unduh hasil MP3")
            generate_button.click(
                fn=synthesize_script,
                inputs=[script, voice, speaking_rate, script_pitch, script_index],
                outputs=[script_output, script_download],
            )

    return demo


def main():
    torch.set_num_threads(2)
    ensure_pretrained_models()
    demo = build_app().queue()
    if os.environ.get("SPACE_ID"):
        demo.launch(ssr_mode=False)
    else:
        demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()