#!/usr/bin/env python3
import asyncio
import gc
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request
import zipfile
from math import gcd
from pathlib import Path

import edge_tts
import faiss
import gradio as gr
import librosa
import numpy as np
# Shim kompatibilitas librosa 0.9.1 dengan NumPy >= 1.24 (np.float dihapus)
if not hasattr(np, "float"):
    np.float = float  # type: ignore[attr-defined]
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy import signal
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import HubertModel

from rvc_core.infer.module.models import SynthesizerTrnMs768NSFsid
from rvc_core.infer.rmvpe import RMVPE


TITLE = "Studio Dubbing AI - Mama Ghufron (RVC v2, 50e)"
WORKSPACE = Path(__file__).resolve().parent
RVC_MODEL = WORKSPACE / "mama_ghufron_50e_3800s.pth"
RVC_INDEX = WORKSPACE / "rvc_model" / "mama_ghufron.index"
PRETRAINED_DIR = WORKSPACE / "pretrained"
RMVPE_PATH = PRETRAINED_DIR / "rmvpe.pt"
RMVPE_URL = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt"
CONTENTVEC_REPO = "lengyue233/content-vec-best"
CONTENTVEC_DIR = PRETRAINED_DIR / "contentvec"
CONVERTER = None
CONVERTER_LOCK = threading.Lock()
MAX_EDGE_CHARS = 3500
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 40000
HOP_LENGTH = 160
FEATURE_DIM = 768
PAD_SECONDS = 1
VOLUME_ENVELOPE = 0.25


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
        config_path.write_bytes((snapshot_path / "config.json").read_bytes())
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

    return str(CONTENTVEC_DIR)


def load_generator():
    checkpoint = torch.load(
        RVC_MODEL, map_location="cpu", mmap=True, weights_only=True
    )
    if not isinstance(checkpoint, dict) or "config" not in checkpoint:
        raise ValueError(f"Invalid RVC checkpoint: {RVC_MODEL}")
    if checkpoint.get("version") != "v2" or not checkpoint.get("f0"):
        raise ValueError("This app requires an RVC v2 checkpoint with F0 enabled.")
    if checkpoint["config"][4] != FEATURE_DIM:
        raise ValueError("The RVC v2 checkpoint must use 768-dimensional features.")
    if int(checkpoint["config"][-1]) != OUTPUT_SAMPLE_RATE:
        raise ValueError("The RVC checkpoint must use a 40000 Hz output rate.")
    if str(checkpoint.get("embedder_model", "contentvec")).lower() != "contentvec":
        raise ValueError("The RVC checkpoint must use the ContentVec embedder.")
    if "hifi" not in str(checkpoint.get("vocoder", "HiFi-GAN")).lower():
        raise ValueError("The RVC checkpoint must use a HiFi-GAN vocoder.")

    model_config = checkpoint["config"]
    model_config[-3] = checkpoint["weight"]["emb_g.weight"].shape[0]
    net_g = SynthesizerTrnMs768NSFsid(*model_config, is_half=False)
    del net_g.enc_q
    load_result = net_g.load_state_dict(checkpoint["weight"], strict=False)
    invalid_missing = load_result.missing_keys
    invalid_unexpected = [
        key for key in load_result.unexpected_keys if not key.startswith("enc_q.")
    ]
    if invalid_missing or invalid_unexpected:
        raise ValueError(
            "The RVC checkpoint weights do not match the official v2 architecture: "
            f"missing={invalid_missing}, unexpected={invalid_unexpected}"
        )
    net_g.eval().float()
    del checkpoint
    gc.collect()
    return net_g


def get_converter():
    global CONVERTER

    if CONVERTER is None:
        if not RVC_MODEL.is_file():
            raise gr.Error(f"Model RVC tidak ditemukan: {RVC_MODEL}")
        if not RVC_INDEX.is_file():
            raise gr.Error(f"Index RVC tidak ditemukan: {RVC_INDEX}")
        ensure_pretrained_models()
        contentvec_path = get_contentvec_path()
        hubert = HubertModel.from_pretrained(
            contentvec_path, local_files_only=True
        ).eval().float()
        if hubert.config.hidden_size != FEATURE_DIM:
            raise ValueError("ContentVec must produce 768-dimensional embeddings.")
        index = faiss.read_index(str(RVC_INDEX))
        if index.d != FEATURE_DIM or index.ntotal == 0:
            raise ValueError(
                f"Invalid FAISS index: expected non-empty {FEATURE_DIM}-D vectors, "
                f"got dimension={index.d}, vectors={index.ntotal}"
            )
        CONVERTER = {
            "hubert": hubert,
            "index": index,
            "index_vectors": index.reconstruct_n(0, index.ntotal),
            "net_g": load_generator(),
            "rmvpe": RMVPE(str(RMVPE_PATH), is_half=False, device="cpu"),
        }
    return CONVERTER


def resample_audio(audio, source_rate, target_rate):
    if source_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    common = gcd(int(source_rate), int(target_rate))
    return signal.resample_poly(
        audio, target_rate // common, source_rate // common
    ).astype(np.float32)


def fit_time_length(tensor, length):
    if tensor.shape[1] > length:
        return tensor[:, :length]
    if tensor.shape[1] < length:
        return F.pad(tensor, (0, 0, 0, length - tensor.shape[1]), mode="replicate")
    return tensor


def change_rms(source, target, rate):
    source_rms = librosa.feature.rms(
        y=source,
        frame_length=INPUT_SAMPLE_RATE,
        hop_length=INPUT_SAMPLE_RATE // 2,
    )
    target_rms = librosa.feature.rms(
        y=target,
        frame_length=OUTPUT_SAMPLE_RATE,
        hop_length=OUTPUT_SAMPLE_RATE // 2,
    )
    source_rms = F.interpolate(
        torch.from_numpy(source_rms).unsqueeze(0),
        size=target.shape[0],
        mode="linear",
    ).squeeze()
    target_rms = F.interpolate(
        torch.from_numpy(target_rms).unsqueeze(0),
        size=target.shape[0],
        mode="linear",
    ).squeeze().clamp_min(1e-6)
    gain = (
        source_rms.pow(1 - rate) * target_rms.pow(rate - 1)
    ).numpy()
    return target * gain


def extract_pitch(rmvpe, audio, pitch_shift, p_len):
    f0 = np.asarray(rmvpe.infer_from_audio(audio, thred=0.03), dtype=np.float32)
    if f0.size < p_len:
        f0 = np.pad(f0, (0, p_len - f0.size))
    else:
        f0 = f0[:p_len]
    f0 *= 2 ** (int(pitch_shift) / 12)

    f0_min = 1127 * np.log(1 + 50 / 700)
    f0_max = 1127 * np.log(1 + 1100 / 700)
    f0_mel = 1127 * np.log1p(f0 / 700)
    f0_mel = (f0_mel - f0_min) * 254 / (f0_max - f0_min) + 1
    f0_mel = np.clip(f0_mel, 1, 255)
    coarse = torch.from_numpy(np.rint(f0_mel).astype(np.int64)).unsqueeze(0)
    continuous = torch.from_numpy(f0).unsqueeze(0)
    return coarse, continuous


def retrieve_index_features(features, index, index_vectors, index_rate):
    query = features[0].cpu().numpy().astype(np.float32, copy=False)
    neighbors_count = min(8, index.ntotal)
    scores, neighbors = index.search(query, neighbors_count)
    weights = np.square(1.0 / np.maximum(scores, 1e-6))
    weights /= weights.sum(axis=1, keepdims=True)
    retrieved = np.sum(
        index_vectors[neighbors] * weights[:, :, None], axis=1
    ).astype(np.float32, copy=False)
    retrieved = torch.from_numpy(retrieved).unsqueeze(0)
    return retrieved * index_rate + (1 - index_rate) * features


def load_audio_16k(audio_path):
    audio, sample_rate = librosa.load(
        str(audio_path), sr=None, mono=True, dtype=np.float32
    )
    if audio.size < 2:
        raise gr.Error("Audio input terlalu pendek atau kosong.")
    audio = resample_audio(audio, sample_rate, INPUT_SAMPLE_RATE)
    peak = float(np.max(np.abs(audio)))
    if peak > 0.95:
        audio *= 0.95 / peak
    return audio


# ---------- Penjernih suara (audio cleaning / noise reduction) ----------

def highpass_filter(audio, sample_rate, cutoff=80.0, order=4):
    """Buang bunyi rimbun rendah (rumble) di bawah cutoff Hz."""
    if sample_rate <= 0 or cutoff <= 0:
        return audio
    nyq = sample_rate * 0.5
    normal_cutoff = min(cutoff, nyq * 0.99) / nyq
    b, a = signal.butter(order, normal_cutoff, btype="high", analog=False)
    return signal.filtfilt(b, a, audio).astype(np.float32, copy=False)


def reduce_noise_spectral(audio, sample_rate, n_fft=2048, hop_length=512,
                          n_std_thresh=1.5, noise_clip=None):
    """Pengurangan noise latar belakang dengan spectral gating sederhana.

    Jika noise_clip tidak diberikan, profil noise diambil dari frame-frame
    paling tenang dalam audio itu sendiri.
    """
    if audio.size < n_fft:
        return audio
    stft = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length)
    magnitude, phase = np.abs(stft), np.angle(stft)

    if noise_clip is not None and noise_clip.size >= n_fft:
        noise_stft = librosa.stft(noise_clip, n_fft=n_fft, hop_length=hop_length)
        noise_profile = np.mean(np.abs(noise_stft), axis=1, keepdims=True)
    else:
        frame_energy = np.sum(magnitude, axis=0)
        n_quiet = max(1, magnitude.shape[1] // 10)
        quiet_idx = np.argsort(frame_energy)[:n_quiet]
        noise_profile = np.mean(magnitude[:, quiet_idx], axis=1, keepdims=True)

    snr = magnitude / (noise_profile + 1e-10)
    gain = snr / (snr + 1.0)
    magnitude_clean = magnitude * gain
    # Lantai agar tidak ada lubang spektral yang berminyak (musical noise)
    magnitude_clean = np.maximum(magnitude_clean, 0.05 * magnitude)

    clean_stft = magnitude_clean * np.exp(1j * phase)
    clean_audio = librosa.istft(clean_stft, hop_length=hop_length, length=len(audio))
    return clean_audio.astype(np.float32, copy=False)


def trim_silence_edges(audio, sample_rate, top_db=35, frame_length=2048,
                       hop_length=512):
    """Potong diam di awal dan akhir rekaman."""
    if audio.size == 0:
        return audio
    trimmed, _ = librosa.effects.trim(
        audio, top_db=top_db,
        frame_length=frame_length, hop_length=hop_length,
    )
    if trimmed.size == 0:
        return audio
    return trimmed


def normalize_audio(audio, target_db=-20.0, peak_ceiling=0.99):
    """Normalisasi RMS lalu batasi peak agar tidak kliping."""
    audio = np.asarray(audio, dtype=np.float32)
    rms = float(np.sqrt(np.mean(audio ** 2) + 1e-10))
    if rms > 1e-9:
        target_rms = 10 ** (target_db / 20.0)
        audio = (audio * (target_rms / rms)).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > peak_ceiling and peak > 0:
        audio = (audio * (peak_ceiling / peak)).astype(np.float32)
    return audio


def clean_audio_array(audio, sample_rate, do_denoise=True, do_highpass=True,
                      do_trim=True, do_normalize=True, highpass_cutoff=80.0,
                      n_std_thresh=1.5):
    """Jalankan pipeline pembersihan suara dan kembalikan array (sample rate
    tidak berubah)."""
    out = np.array(audio, dtype=np.float32, copy=False)
    if do_highpass:
        out = highpass_filter(out, sample_rate, cutoff=highpass_cutoff)
    if do_denoise:
        out = reduce_noise_spectral(out, sample_rate, n_std_thresh=n_std_thresh)
    if do_trim:
        out = trim_silence_edges(out, sample_rate)
    if do_normalize:
        out = normalize_audio(out)
    return out


def export_audio_file(audio, sample_rate, prefix="bersih-"):
    audio = np.asarray(audio).squeeze()
    if audio.ndim != 1 or not audio.size:
        raise gr.Error("Tidak ada audio yang dapat diekspor.")

    wav_handle = tempfile.NamedTemporaryFile(
        prefix=prefix, suffix=".wav", delete=False
    )
    mp3_handle = tempfile.NamedTemporaryFile(
        prefix=prefix, suffix=".mp3", delete=False
    )
    wav_handle.close()
    mp3_handle.close()
    wav_path = Path(wav_handle.name)
    mp3_path = Path(mp3_handle.name)

    sf.write(wav_path, audio, int(sample_rate), subtype="PCM_16")
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(wav_path),
            "-codec:a", "libmp3lame", "-qscale:a", "2",
            str(mp3_path),
        ],
        check=True,
        capture_output=True,
    )
    return str(wav_path), str(mp3_path)


def _convert_array(audio_array, sample_rate, pitch, index_rate):
    """Simpan array audio ke WAV sementara, lalu jalankan inferensi RVC dan
    ekspor hasil WAV + MP3."""
    tmp_handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_handle.close()
    tmp_path = Path(tmp_handle.name)
    try:
        sf.write(tmp_path, audio_array, int(sample_rate), subtype="PCM_16")
        result, out_sr = run_inference(str(tmp_path), pitch, float(index_rate))
    finally:
        tmp_path.unlink(missing_ok=True)
    return export_results(result, out_sr)


def process_cleaner(audio_path, do_denoise, do_highpass, do_trim,
                    do_normalize, highpass_cutoff, n_std_thresh):
    """Pipeline pembersihan suara mandiri, tanpa konversi RVC."""
    if not audio_path:
        raise gr.Error("Unggah file audio atau rekam mikrofon terlebih dahulu.")
    audio, sr = librosa.load(
        str(audio_path), sr=None, mono=True, dtype=np.float32
    )
    if audio.size < 2:
        raise gr.Error("Audio terlalu pendek atau kosong.")
    cleaned = clean_audio_array(
        audio, sr,
        do_denoise=do_denoise, do_highpass=do_highpass,
        do_trim=do_trim, do_normalize=do_normalize,
        highpass_cutoff=float(highpass_cutoff),
        n_std_thresh=float(n_std_thresh),
    )
    return export_audio_file(cleaned, sr)


def run_inference(audio_path, pitch, index_rate):
    audio = load_audio_16k(audio_path)
    highpass_b, highpass_a = signal.butter(
        N=5, Wn=48, btype="high", fs=INPUT_SAMPLE_RATE
    )
    audio = signal.filtfilt(highpass_b, highpass_a, audio).astype(np.float32)
    pad_samples = PAD_SECONDS * INPUT_SAMPLE_RATE
    padded_audio = np.pad(audio, (pad_samples, pad_samples), mode="reflect")
    p_len = len(padded_audio) // HOP_LENGTH
    if p_len <= 0:
        raise gr.Error("Audio input tidak cukup panjang untuk inference.")

    models = get_converter()
    audio_tensor = torch.from_numpy(padded_audio).unsqueeze(0)
    with torch.inference_mode():
        hidden_states = models["hubert"](
            audio_tensor, output_hidden_states=True, return_dict=True
        ).hidden_states
        features = hidden_states[12]
        if features.shape[-1] != FEATURE_DIM:
            raise ValueError(
                f"ContentVec returned {features.shape[-1]} dimensions; "
                f"expected {FEATURE_DIM}."
            )
        original_features = features.clone()
        features = retrieve_index_features(
            features, models["index"], models["index_vectors"], index_rate
        )
        features = F.interpolate(
            features.transpose(1, 2),
            scale_factor=2,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)
        original_features = F.interpolate(
            original_features.transpose(1, 2),
            scale_factor=2,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)
        features = fit_time_length(features, p_len)
        original_features = fit_time_length(original_features, p_len)

        coarse_pitch, continuous_pitch = extract_pitch(
            models["rmvpe"], padded_audio, pitch, p_len
        )
        protection = continuous_pitch.clone()
        protection[protection > 0] = 1
        protection[protection < 1] = 0.33
        features = (
            features * protection.unsqueeze(-1)
            + original_features * (1 - protection.unsqueeze(-1))
        )
        sid = torch.LongTensor([0])
        lengths = torch.LongTensor([p_len])
        converted = (
            models["net_g"]
            .infer(features.float(), lengths, coarse_pitch, continuous_pitch, sid)[0][
                0, 0
            ]
            .cpu()
            .float()
            .numpy()
        )

    output_pad = PAD_SECONDS * OUTPUT_SAMPLE_RATE
    if converted.size <= output_pad * 2:
        raise gr.Error("Inference menghasilkan audio yang terlalu pendek.")
    converted = converted[output_pad:-output_pad]
    if not np.isfinite(converted).all():
        raise gr.Error("Inference menghasilkan nilai audio yang tidak valid.")
    if VOLUME_ENVELOPE != 1:
        converted = change_rms(audio, converted, VOLUME_ENVELOPE)
    peak = float(np.max(np.abs(converted)))
    if peak > 0.99:
        converted *= 0.99 / peak
    return converted, OUTPUT_SAMPLE_RATE


def export_results(audio, sample_rate):
    audio = np.asarray(audio).squeeze()
    if audio.ndim != 1 or not audio.size:
        raise gr.Error("Inference tidak menghasilkan audio yang dapat diputar.")
    if int(sample_rate) != OUTPUT_SAMPLE_RATE:
        raise ValueError(
            f"Expected generated audio at {OUTPUT_SAMPLE_RATE} Hz, got {sample_rate} Hz."
        )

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


def convert_audio(audio_path, pitch, index_rate, clean_first=False):
    if not audio_path:
        raise gr.Error("Unggah rekaman suara atau pilih file audio.")

    with CONVERTER_LOCK:
        if clean_first:
            audio, sr = librosa.load(
                str(audio_path), sr=None, mono=True, dtype=np.float32
            )
            if audio.size < 2:
                raise gr.Error("Audio input terlalu pendek atau kosong.")
            audio = clean_audio_array(
                audio, sr,
                do_denoise=True, do_highpass=True, do_trim=True,
                do_normalize=True, highpass_cutoff=80.0, n_std_thresh=1.5,
            )
            tmp_handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp_handle.close()
            tmp_path = Path(tmp_handle.name)
            try:
                sf.write(tmp_path, audio, sr, subtype="PCM_16")
                result, sample_rate = run_inference(
                    str(tmp_path), pitch, float(index_rate)
                )
            finally:
                tmp_path.unlink(missing_ok=True)
        else:
            result, sample_rate = run_inference(
                audio_path, pitch, float(index_rate)
            )
    return export_results(result, sample_rate)


def _collect_file_paths(files):
    paths = []
    for f in files or []:
        if isinstance(f, str):
            paths.append(f)
        else:
            paths.append(getattr(f, "name", getattr(f, "path", str(f))))
    return [p for p in paths if p]


def convert_batch(audio_files, pitch, index_rate, clean_first,
                  do_denoise, do_highpass, do_trim, do_normalize,
                  highpass_cutoff, n_std_thresh, merge_all):
    """Konversi banyak file sekaligus dan hasilnya dikemas dalam satu ZIP."""
    paths = _collect_file_paths(audio_files)
    if not paths:
        raise gr.Error("Unggah satu file audio atau lebih untuk dikonversi.")

    with CONVERTER_LOCK:
        work_dir = Path(tempfile.mkdtemp(prefix="rvc-batch-"))
        results_dir = work_dir / "hasil"
        results_dir.mkdir(parents=True, exist_ok=True)

        produced = []  # (name, wav_path, mp3_path)
        merged_wav_parts = []
        error_count = 0

        for i, path in enumerate(paths, 1):
            try:
                audio, sr = librosa.load(
                    str(path), sr=None, mono=True, dtype=np.float32
                )
                if audio.size < 2:
                    raise ValueError("Audio terlalu pendek atau kosong.")
                if clean_first:
                    audio = clean_audio_array(
                        audio, sr,
                        do_denoise=do_denoise, do_highpass=do_highpass,
                        do_trim=do_trim, do_normalize=do_normalize,
                        highpass_cutoff=highpass_cutoff,
                        n_std_thresh=n_std_thresh,
                    )

                base = f"hasil-{i:03d}"
                wav_path = results_dir / f"{base}.wav"
                mp3_path = results_dir / f"{base}.mp3"
                tmp_wav, tmp_mp3 = _convert_array(
                    audio, sr, pitch, float(index_rate)
                )
                shutil.copyfile(tmp_wav, wav_path)
                shutil.copyfile(tmp_mp3, mp3_path)
                Path(tmp_wav).unlink(missing_ok=True)
                Path(tmp_mp3).unlink(missing_ok=True)
                produced.append((base, str(wav_path), str(mp3_path)))
                merged_wav_parts.append(str(wav_path))
            except Exception as exc:  # noqa: BLE001
                error_count += 1
                print(f"Batch gagal memproses {path}: {exc}")

    if not produced:
        raise gr.Error("Semua file gagal dikonversi. Periksa format file audio.")

    # Gabungkan semua ke satu file jika diminta.
    merged_path = None
    if merge_all and len(merged_wav_parts) > 1:
        merged_path = work_dir / "hasil-gabungan.wav"
        list_path = work_dir / "merge-list.txt"
        list_path.write_text(
            "".join(f"file '{p}'\n" for p in merged_wav_parts),
            encoding="utf-8",
        )
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "concat", "-safe", "0",
                "-i", str(list_path),
                "-c", "copy", str(merged_path),
            ],
            check=True,
            capture_output=True,
        )

    # Kemas semua hasil dalam satu ZIP.
    zip_path = work_dir / "semua-hasil.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for _name, wav_path, mp3_path in produced:
            archive.write(wav_path, arcname=Path(wav_path).name)
            archive.write(mp3_path, arcname=Path(mp3_path).name)
        if merged_path is not None:
            archive.write(merged_path, arcname=merged_path.name)

    summary_lines = [
        f"Total file diproses: {len(produced)}",
        f"Gagal diproses: {error_count}",
    ]
    if merged_path is not None:
        summary_lines.append("Hasil juga digabungkan menjadi 'hasil-gabungan.wav'.")
    summary_lines.append(
        "Unduh ZIP di bawah untuk mendapat semua file WAV dan MP3."
    )
    return str(zip_path), "\n".join(summary_lines)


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

        return convert_audio(str(base_audio_path), pitch, index_rate)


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
            speech_clean = gr.Checkbox(
                value=False,
                label="Bersihkan suara (hilangkan noise) sebelum dikonversi",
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
                    speech_clean,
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

        with gr.Tab("Penjernih Suara"):
            gr.Markdown(
                "Membersihkan suara rekaman dari noise latar belakang, rimbun "
                "rendah, serta menormalisasi volume sebelum (atau tanpa) "
                "dikonversi ke suara Mama Ghufron."
            )
            cleaner_audio = gr.Audio(
                label="Audio input (MP3/WAV / mikrofon)",
                sources=["upload", "microphone"],
                type="filepath",
            )
            with gr.Row():
                clean_denoise = gr.Checkbox(
                    value=True, label="Hapus noise latar belakang (spectral gate)"
                )
                clean_highpass = gr.Checkbox(
                    value=True, label="Filter high-pass (buang rimbun rendah)"
                )
            with gr.Row():
                clean_trim = gr.Checkbox(
                    value=True, label="Potong diam di awal/akhir"
                )
                clean_norm = gr.Checkbox(
                    value=True, label="Normalisasi volume"
                )
            with gr.Row():
                clean_cutoff = gr.Slider(
                    40, 200, value=80, step=10,
                    label="Frekuensi cutoff high-pass (Hz)",
                )
                clean_noise = gr.Slider(
                    0.5, 4.0, value=1.5, step=0.1,
                    label="Keahlian pengurangan noise (semakin tinggi semakin agresif)",
                )
            clean_button = gr.Button("Bersihkan Suara", variant="primary")
            clean_output = gr.Audio(label="Hasil pembersihan (WAV)", type="filepath")
            clean_download = gr.File(label="Unduh hasil MP3")

            clean_button.click(
                fn=process_cleaner,
                inputs=[
                    cleaner_audio,
                    clean_denoise,
                    clean_highpass,
                    clean_trim,
                    clean_norm,
                    clean_cutoff,
                    clean_noise,
                ],
                outputs=[clean_output, clean_download],
            )

        with gr.Tab("Batch Konversi (Banyak File)"):
            gr.Markdown(
                "Unggah banyak file audio sekaligus, semua akan dikonversi ke "
                "suara Mama Ghufron, dan hasilnya dikemas dalam satu ZIP."
            )
            batch_files = gr.File(
                label="Pilih banyak file audio (MP3/WAV/M4A)",
                file_count="multiple",
            )
            with gr.Row():
                batch_pitch = gr.Slider(
                    -12, 12, value=0, step=1, label="Pitch / Transpose"
                )
                batch_index = gr.Slider(
                    0, 1, value=0.75, step=0.01, label="Index Rate / Kekuatan Logat"
                )
            batch_clean = gr.Checkbox(
                value=False, label="Bersihkan suara sebelum dikonversi"
            )
            batch_merge = gr.Checkbox(
                value=False,
                label="Gabungkan semua hasil menjadi satu file (hasil-gabungan.wav)",
            )
            gr.Markdown("Pengaturan pembersihan (hanya berlaku jika 'Bersihkan suara' aktif):")
            with gr.Row():
                batch_denoise = gr.Checkbox(
                    value=True, label="Hapus noise latar belakang"
                )
                batch_highpass = gr.Checkbox(
                    value=True, label="Filter high-pass"
                )
            with gr.Row():
                batch_trim = gr.Checkbox(value=True, label="Potong diam")
                batch_norm = gr.Checkbox(value=True, label="Normalisasi volume")
            with gr.Row():
                batch_cutoff = gr.Slider(
                    40, 200, value=80, step=10,
                    label="Cutoff high-pass (Hz)",
                )
                batch_noise = gr.Slider(
                    0.5, 4.0, value=1.5, step=0.1,
                    label="Keahlian pengurangan noise",
                )
            batch_button = gr.Button("Konversi Semua File", variant="primary")
            batch_zip = gr.File(label="Unduh ZIP semua hasil (WAV + MP3)")
            batch_summary = gr.Textbox(
                label="Ringkasan pemrosesan", lines=4, interactive=False
            )
            batch_button.click(
                fn=convert_batch,
                inputs=[
                    batch_files,
                    batch_pitch,
                    batch_index,
                    batch_clean,
                    batch_denoise,
                    batch_highpass,
                    batch_trim,
                    batch_norm,
                    batch_cutoff,
                    batch_noise,
                    batch_merge,
                ],
                outputs=[batch_zip, batch_summary],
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