"""Cross-domain codec, channel, and neural speech-enhancement stress pipeline & stats helpers.

Provides:
- Deterministic audio degradations covering MP3/AAC/OGG/Opus bitrates (ffmpeg transcoding
  when available with deterministic DSP fallback), narrowband telephony filtering, 16 kHz
  resampling roundtrips, -23 dBFS loudness normalization, burst packet loss, reverberation,
  DNS64 / DeepFilterNet3-style neural enhancement trade-offs, and multi-generation transcode chains.
- Speaker-disjoint and codec-disjoint split validators.
- Exact 95% Wilson & Clopper-Pearson confidence intervals and paired McNemar significance tests.
- Controlled same-hardware metadata, git SHA capture, and Layer 3 ASR/fallback probing.
"""

from __future__ import annotations

import importlib.util
import math
import os
import platform
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy import signal, stats

from ml.extract_features import (
    TARGET_SAMPLE_RATE,
    _find_ffmpeg_binary,
    apply_telephony_bandpass,
    load_audio,
    resample_audio,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STRESS_CONDITIONS: list[dict[str, Any]] = [
    {"name": "clean", "category": "baseline", "telephony": False},
    {"name": "telephony", "category": "channel", "telephony": True},
    {"name": "noisy_15db", "category": "noise", "telephony": False, "snr_db": 15.0},
    {"name": "telephony_noisy_15db", "category": "channel_noise", "telephony": True, "snr_db": 15.0},
    {"name": "mp3_64k", "category": "codec", "telephony": False},
    {"name": "mp3_32k", "category": "codec", "telephony": False},
    {"name": "aac_48k", "category": "codec", "telephony": False},
    {"name": "ogg_vorbis_64k", "category": "codec", "telephony": False},
    {"name": "opus_24k", "category": "codec", "telephony": False},
    {"name": "opus_16k", "category": "codec", "telephony": False},
    {"name": "resample_8k_to_16k", "category": "resampling", "telephony": False},
    {"name": "resample_44k_to_16k", "category": "resampling", "telephony": False},
    {"name": "loudness_norm_m23", "category": "loudness", "telephony": False},
    {"name": "packet_loss_10pct", "category": "packet_loss", "telephony": False},
    {"name": "reverb_rt60_400ms", "category": "reverb", "telephony": False},
    {"name": "enhance_dns64_sim", "category": "enhancement", "telephony": False},
    {"name": "enhance_deepfilternet3_sim", "category": "enhancement", "telephony": False},
    {"name": "transcode_chain_multi", "category": "multi_gen", "telephony": True},
]

CORE_CONDITION_NAMES: tuple[str, ...] = (
    "clean",
    "telephony",
    "noisy_15db",
    "telephony_noisy_15db",
)

EXTENDED_CONDITION_NAMES: tuple[str, ...] = tuple(c["name"] for c in STRESS_CONDITIONS)


def get_git_sha(repo_root: str | Path = PROJECT_ROOT) -> str:
    """Return the current git commit SHA or 'unknown' if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        sha = res.stdout.strip()
        return sha if res.returncode == 0 and sha else "unknown"
    except Exception:
        return "unknown"


def get_hardware_spec(num_threads: int | None = None) -> dict[str, Any]:
    """Capture deterministic same-hardware runtime metadata for benchmark provenance."""
    cpu_name = platform.processor() or platform.machine() or "unknown"
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "processor": cpu_name,
        "logical_cpus": os.cpu_count() or 1,
        "configured_threads": int(num_threads) if num_threads is not None else 0,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "onnxruntime_version": ort.__version__,
        "ort_providers": list(ort.get_available_providers()),
    }


def probe_layer3_backend() -> dict[str, Any]:
    """Detect whether local Whisper ASR packages exist or if Layer 3 runs heuristic cadence fallback."""
    has_faster_whisper = importlib.util.find_spec("faster_whisper") is not None
    has_openai_whisper = importlib.util.find_spec("whisper") is not None
    if has_faster_whisper:
        mode = "faster_whisper_available"
        fallback_active = False
    elif has_openai_whisper:
        mode = "openai_whisper_available"
        fallback_active = False
    else:
        mode = "acoustic_cadence_fallback"
        fallback_active = True

    return {
        "mode": mode,
        "faster_whisper_installed": has_faster_whisper,
        "openai_whisper_installed": has_openai_whisper,
        "fallback_active": fallback_active,
        "note": (
            "Whisper ASR package detected for Layer 3 phrase verification."
            if not fallback_active
            else "No local Whisper ASR package installed; Layer 3 uses deterministic acoustic cadence fallback unless transcript_hint is provided."
        ),
    }


def wilson_ci(successes: int, total: int, confidence: float = 0.95) -> dict[str, float]:
    """Compute exact closed-form Wilson score confidence interval for binomial proportions."""
    n = int(total)
    k = int(successes)
    if n <= 0:
        return {"rate": 0.0, "low": 0.0, "high": 0.0, "confidence": confidence, "method": "wilson"}
    k = max(0, min(n, k))
    p = k / n
    z = float(stats.norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return {
        "rate": round(p, 6),
        "low": round(max(0.0, center - half), 6),
        "high": round(min(1.0, center + half), 6),
        "confidence": confidence,
        "method": "wilson",
    }


def clopper_pearson_ci(successes: int, total: int, confidence: float = 0.95) -> dict[str, float]:
    """Compute exact Clopper-Pearson Beta confidence interval for binomial proportions."""
    n = int(total)
    k = int(successes)
    if n <= 0:
        return {"rate": 0.0, "low": 0.0, "high": 0.0, "confidence": confidence, "method": "clopper_pearson"}
    k = max(0, min(n, k))
    alpha = 1.0 - confidence
    low = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    high = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return {
        "rate": round(k / n, 6),
        "low": round(max(0.0, low), 6),
        "high": round(min(1.0, high), 6),
        "confidence": confidence,
        "method": "clopper_pearson",
    }


def mcnemar_paired_test(
    outcomes_a: Sequence[int | bool],
    outcomes_b: Sequence[int | bool],
    y_true: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute exact two-sided binomial and continuity-corrected chi-square McNemar test.

    If `y_true` is supplied, compares correctness (outcome_i == y_true[i]) per paired sample.
    Otherwise compares raw binary predictions directly.
    """
    a_arr = np.asarray(outcomes_a, dtype=np.int64)
    b_arr = np.asarray(outcomes_b, dtype=np.int64)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Mismatched paired lengths: {a_arr.shape} vs {b_arr.shape}")
    if y_true is not None:
        y_arr = np.asarray(y_true, dtype=np.int64)
        if y_arr.shape != a_arr.shape:
            raise ValueError(f"Mismatched y_true length: {y_arr.shape} vs {a_arr.shape}")
        a_bin = (a_arr == y_arr).astype(np.int64)
        b_bin = (b_arr == y_arr).astype(np.int64)
    else:
        a_bin = (a_arr != 0).astype(np.int64)
        b_bin = (b_arr != 0).astype(np.int64)

    n11 = int(np.sum((a_bin == 1) & (b_bin == 1)))
    n10 = int(np.sum((a_bin == 1) & (b_bin == 0)))
    n01 = int(np.sum((a_bin == 0) & (b_bin == 1)))
    n00 = int(np.sum((a_bin == 0) & (b_bin == 0)))
    discordant = n01 + n10

    if discordant == 0:
        exact_p = 1.0
        chi2_cc = 0.0
    else:
        exact_p = float(stats.binomtest(min(n01, n10), n=discordant, p=0.5, alternative="two-sided").pvalue)
        chi2_cc = float(((max(0.0, abs(n01 - n10) - 1.0)) ** 2) / discordant)

    return {
        "n_pairs": int(a_bin.size),
        "both_positive_or_correct": n11,
        "a_only": n10,
        "b_only": n01,
        "both_negative_or_wrong": n00,
        "discordant": discordant,
        "chi2_continuity_corrected": round(chi2_cc, 6),
        "exact_p_value": round(exact_p, 6),
        "significant_at_0_05": bool(exact_p < 0.05),
    }


def add_awgn(audio: np.ndarray, snr_db: float, seed: int = 101) -> np.ndarray:
    """Add calibrated white Gaussian noise at the target SNR (dB)."""
    sig_power = float(np.mean(audio ** 2))
    if sig_power < 1e-10:
        return audio.copy()
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return np.clip(audio + noise, -1.0, 1.0).astype(np.float32)


def loudness_normalize(audio: np.ndarray, target_dbfs: float = -23.0) -> np.ndarray:
    """Normalize mono audio to a target RMS dBFS loudness with peak limiter safety."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    rms = float(np.sqrt(np.mean(arr ** 2)))
    if rms < 1e-7:
        return arr.copy()
    target_rms = 10.0 ** (target_dbfs / 20.0)
    scaled = arr * (target_rms / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.98:
        scaled = np.tanh(scaled / 0.98) * 0.98
    return np.ascontiguousarray(np.clip(scaled, -1.0, 1.0), dtype=np.float32)


def apply_packet_loss(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    loss_rate: float = 0.10,
    packet_ms: float = 20.0,
    seed: int = 202,
) -> np.ndarray:
    """Simulate burst VoIP/WebRTC packet loss with cosine boundary tapers."""
    arr = np.asarray(audio, dtype=np.float32).copy()
    pkt_len = max(16, int(round((packet_ms / 1000.0) * sample_rate)))
    n_pkts = arr.size // pkt_len
    if n_pkts <= 0:
        return arr
    rng = np.random.default_rng(seed)
    drop_mask = rng.random(n_pkts) < float(np.clip(loss_rate, 0.0, 0.8))
    if not np.any(drop_mask):
        drop_mask[min(n_pkts - 1, max(0, n_pkts // 3))] = True
    fade = min(16, pkt_len // 4)
    for idx in np.flatnonzero(drop_mask):
        s = int(idx * pkt_len)
        e = min(arr.size, s + pkt_len)
        if fade > 0 and e - s > 2 * fade:
            arr[s : s + fade] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            arr[s + fade : e - fade] = 0.0
            arr[e - fade : e] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        else:
            arr[s:e] = 0.0
    return np.ascontiguousarray(arr, dtype=np.float32)


def apply_reverb(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    rt60_sec: float = 0.40,
    wet_mix: float = 0.30,
    seed: int = 303,
) -> np.ndarray:
    """Convolve audio with a deterministic sparse-reflection RIR at target RT60."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return arr
    rir_len = max(64, int(round(min(0.6, rt60_sec * 1.1) * sample_rate)))
    rng = np.random.default_rng(seed)
    t = np.arange(rir_len, dtype=np.float64) / float(sample_rate)
    decay = np.exp(-6.907755 * t / max(0.05, rt60_sec))
    rir = rng.normal(0.0, 1.0, size=rir_len) * decay * 0.12
    rir[0] = 1.0
    for delay_ms, gain in ((11.0, 0.45), (23.0, 0.30), (41.0, 0.18)):
        d_idx = int(round((delay_ms / 1000.0) * sample_rate))
        if d_idx < rir_len:
            rir[d_idx] += gain
    rir /= max(1e-6, float(np.sqrt(np.sum(rir ** 2))))
    wet = signal.fftconvolve(arr, rir.astype(np.float32), mode="full")[: arr.size]
    out = (1.0 - wet_mix) * arr + wet_mix * wet
    peak = float(np.max(np.abs(out)))
    if peak > 0.99:
        out = out * (0.98 / peak)
    return np.ascontiguousarray(np.clip(out, -1.0, 1.0), dtype=np.float32)


def apply_enhancement_simulation(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    variant: str = "dns64",
) -> np.ndarray:
    """Simulate neural speech enhancement attenuation trade-offs (DNS64 or DeepFilterNet3).

    Models soft Wiener/ERB gain clamping and high-frequency suppression that clean additive noise
    while altering high-band fricatives and phase transitions.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size < 256:
        return arr.copy()
    n_fft = 512
    hop = 160
    _, _, stft = signal.stft(arr, fs=sample_rate, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    mag = np.abs(stft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    noise_floor = np.percentile(mag, 20, axis=1, keepdims=True)
    snr_post = np.maximum(0.0, (mag ** 2) / np.maximum((noise_floor ** 2), 1e-10) - 1.0)

    if variant == "dns64":
        gain = snr_post / (snr_post + 0.85)
        hf_taper = np.where(freqs > 4200.0, np.exp(-0.45 * ((freqs - 4200.0) / 1800.0) ** 2), 1.0)[:, None]
        gain = np.clip(gain * hf_taper, 0.08, 1.0)
    else:  # deepfilternet3
        gain = np.sqrt(snr_post / (snr_post + 0.55))
        # Smooth across ERB-like frequency neighborhoods to capture periodic filtering
        kernel = np.array([[0.2], [0.6], [0.2]], dtype=np.float64)
        gain = signal.convolve2d(gain, kernel, mode="same", boundary="symm")
        hf_taper = np.where(freqs > 5200.0, 0.72, 1.0)[:, None]
        gain = np.clip(gain * hf_taper, 0.12, 1.0)

    enhanced_stft = stft * gain.astype(np.complex64)
    _, recon = signal.istft(enhanced_stft, fs=sample_rate, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    if recon.size < arr.size:
        recon = np.pad(recon, (0, arr.size - recon.size), mode="constant")
    else:
        recon = recon[: arr.size]
    return np.ascontiguousarray(np.clip(recon, -1.0, 1.0), dtype=np.float32)


def _transcode_via_ffmpeg(
    audio: np.ndarray,
    sample_rate: int,
    codec: str,
    bitrate: str,
) -> np.ndarray | None:
    """Transcode mono PCM through ffmpeg codec pipeline and reload as float32 at sample_rate."""
    ffmpeg_bin = _find_ffmpeg_binary()
    if not ffmpeg_bin:
        return None

    codec_map = {
        "mp3": ("libmp3lame", ".mp3"),
        "aac": ("aac", ".m4a"),
        "vorbis": ("libvorbis", ".ogg"),
        "opus": ("libopus", ".ogg"),
    }
    if codec not in codec_map:
        return None
    enc_name, ext = codec_map[codec]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        src_wav = tmp / "in.wav"
        enc_file = tmp / f"encoded{ext}"
        sf.write(str(src_wav), np.clip(audio, -1.0, 1.0), sample_rate, subtype="PCM_16")
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src_wav),
            "-c:a",
            enc_name,
            "-b:a",
            bitrate,
            "-ac",
            "1",
            str(enc_file),
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=15.0, check=False)
        if res.returncode != 0 or not enc_file.is_file():
            return None
        try:
            decoded, _ = load_audio(enc_file, target_sr=sample_rate)
            if decoded.size < audio.size:
                decoded = np.pad(decoded, (0, audio.size - decoded.size), mode="constant")
            else:
                decoded = decoded[: audio.size]
            return np.ascontiguousarray(np.clip(decoded, -1.0, 1.0), dtype=np.float32)
        except Exception:
            return None


def _dsp_codec_fallback(
    audio: np.ndarray,
    sample_rate: int,
    cutoff_hz: float,
    quant_bits: int,
) -> np.ndarray:
    """Deterministic subband-limiting + perceptual quantization fallback when ffmpeg encoder is skipped."""
    nyq = 0.5 * sample_rate
    norm_cut = min(0.95, max(0.15, cutoff_hz / nyq))
    sos = signal.butter(4, norm_cut, btype="lowpass", output="sos")
    filtered = signal.sosfilt(sos, audio).astype(np.float32)
    levels = max(8, 2 ** (quant_bits - 1))
    # Companded mu-law-like quantization matching lossy perceptual bitrate steps
    mu = 127.0
    comp = np.sign(filtered) * np.log1p(mu * np.abs(filtered)) / np.log1p(mu)
    q = np.round(comp * levels) / levels
    decomp = np.sign(q) * ((1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0))
    return np.ascontiguousarray(np.clip(decomp, -1.0, 1.0), dtype=np.float32)


def apply_codec_degradation(
    audio: np.ndarray,
    sample_rate: int,
    codec: str,
    bitrate: str,
    *,
    use_ffmpeg: bool = True,
) -> tuple[np.ndarray, str]:
    """Encode/decode audio with target codec+bitrate, returning (audio, 'ffmpeg'|'dsp_fallback')."""
    if use_ffmpeg:
        out = _transcode_via_ffmpeg(audio, sample_rate=sample_rate, codec=codec, bitrate=bitrate)
        if out is not None:
            return out, "ffmpeg"

    fallback_cfg = {
        ("mp3", "64k"): (6200.0, 9),
        ("mp3", "32k"): (4600.0, 7),
        ("aac", "48k"): (6400.0, 9),
        ("vorbis", "64k"): (6600.0, 9),
        ("opus", "24k"): (5800.0, 8),
        ("opus", "16k"): (4200.0, 7),
    }
    cutoff_hz, q_bits = fallback_cfg.get((codec, bitrate), (5500.0, 8))
    return _dsp_codec_fallback(audio, sample_rate=sample_rate, cutoff_hz=cutoff_hz, quant_bits=q_bits), "dsp_fallback"


def apply_stress_condition(
    audio: np.ndarray,
    condition_name: str,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    seed: int = 101,
    use_ffmpeg: bool = True,
) -> dict[str, Any]:
    """Apply a named robustness degradation and return transformed audio + metadata."""
    arr = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
    telephony_flag = False
    codec_backend = "none"

    if condition_name == "clean":
        out = arr.copy()
    elif condition_name == "telephony":
        telephony_flag = True
        out = apply_telephony_bandpass(arr, sample_rate=sample_rate)
    elif condition_name == "noisy_15db":
        out = add_awgn(arr, snr_db=15.0, seed=seed)
    elif condition_name == "telephony_noisy_15db":
        telephony_flag = True
        out = apply_telephony_bandpass(add_awgn(arr, snr_db=15.0, seed=seed), sample_rate=sample_rate)
    elif condition_name == "mp3_64k":
        out, codec_backend = apply_codec_degradation(arr, sample_rate, "mp3", "64k", use_ffmpeg=use_ffmpeg)
    elif condition_name == "mp3_32k":
        out, codec_backend = apply_codec_degradation(arr, sample_rate, "mp3", "32k", use_ffmpeg=use_ffmpeg)
    elif condition_name == "aac_48k":
        out, codec_backend = apply_codec_degradation(arr, sample_rate, "aac", "48k", use_ffmpeg=use_ffmpeg)
    elif condition_name == "ogg_vorbis_64k":
        out, codec_backend = apply_codec_degradation(arr, sample_rate, "vorbis", "64k", use_ffmpeg=use_ffmpeg)
    elif condition_name == "opus_24k":
        out, codec_backend = apply_codec_degradation(arr, sample_rate, "opus", "24k", use_ffmpeg=use_ffmpeg)
    elif condition_name == "opus_16k":
        out, codec_backend = apply_codec_degradation(arr, sample_rate, "opus", "16k", use_ffmpeg=use_ffmpeg)
    elif condition_name == "resample_8k_to_16k":
        down = resample_audio(arr, orig_sr=sample_rate, target_sr=8000)
        out = resample_audio(down, orig_sr=8000, target_sr=sample_rate)[: arr.size]
    elif condition_name == "resample_44k_to_16k":
        up = resample_audio(arr, orig_sr=sample_rate, target_sr=44100)
        out = resample_audio(up, orig_sr=44100, target_sr=sample_rate)[: arr.size]
    elif condition_name == "loudness_norm_m23":
        out = loudness_normalize(arr, target_dbfs=-23.0)
    elif condition_name == "packet_loss_10pct":
        out = apply_packet_loss(arr, sample_rate=sample_rate, loss_rate=0.10, seed=seed)
    elif condition_name == "reverb_rt60_400ms":
        out = apply_reverb(arr, sample_rate=sample_rate, rt60_sec=0.40, seed=seed)
    elif condition_name == "enhance_dns64_sim":
        out = apply_enhancement_simulation(arr, sample_rate=sample_rate, variant="dns64")
    elif condition_name == "enhance_deepfilternet3_sim":
        out = apply_enhancement_simulation(arr, sample_rate=sample_rate, variant="deepfilternet3")
    elif condition_name == "transcode_chain_multi":
        telephony_flag = True
        step1 = loudness_normalize(arr, target_dbfs=-23.0)
        step2, cb1 = apply_codec_degradation(step1, sample_rate, "mp3", "64k", use_ffmpeg=use_ffmpeg)
        step3 = resample_audio(resample_audio(step2, sample_rate, 8000), 8000, sample_rate)[: arr.size]
        step4, cb2 = apply_codec_degradation(step3, sample_rate, "opus", "16k", use_ffmpeg=use_ffmpeg)
        out = apply_telephony_bandpass(step4, sample_rate=sample_rate)
        codec_backend = f"{cb1}+{cb2}"
    else:
        raise ValueError(f"Unknown stress condition: {condition_name}")

    if out.size < arr.size:
        out = np.pad(out, (0, arr.size - out.size), mode="constant")
    elif out.size > arr.size:
        out = out[: arr.size]

    if condition_name == "clean":
        simulation_kind = "baseline"
    elif condition_name in {"enhance_dns64_sim", "enhance_deepfilternet3_sim"}:
        simulation_kind = "simulated_enhancer"
    elif codec_backend == "ffmpeg":
        simulation_kind = "real_ffmpeg"
    elif "ffmpeg+ffmpeg" in codec_backend:
        simulation_kind = "multi_gen_ffmpeg"
    elif "dsp_fallback" in codec_backend:
        simulation_kind = "simulated_dsp"
    else:
        simulation_kind = "signal_channel"

    return {
        "condition": condition_name,
        "simulation_kind": simulation_kind,
        "audio": np.ascontiguousarray(out, dtype=np.float32),
        "telephony_flag": telephony_flag,
        "codec_backend": codec_backend,
    }


def build_disjoint_splits(
    records: Sequence[dict[str, Any]],
    *,
    test_codecs: set[str] | None = None,
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Partition records into strictly speaker-disjoint and codec-disjoint train/val/test splits."""
    if not records:
        return {"train": [], "val": [], "test": []}

    rng = np.random.default_rng(seed)
    all_codecs = sorted({str(r.get("codec") or "pcm") for r in records})
    held_codecs = set(test_codecs) if test_codecs else ({all_codecs[-1]} if len(all_codecs) >= 2 else set())

    # All speakers attached to held-out codecs go exclusively to test so both speaker & codec remain disjoint
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    test_speakers: set[str] = set()
    for r in records:
        spk = str(r.get("speaker_id") or r.get("group_id") or r.get("clip_id"))
        by_speaker[spk].append(dict(r))
        if str(r.get("codec") or "pcm") in held_codecs:
            test_speakers.add(spk)

    remaining_speakers = [s for s in sorted(by_speaker.keys()) if s not in test_speakers]
    perm = rng.permutation(len(remaining_speakers))
    shuffled_spk = [remaining_speakers[int(i)] for i in perm]

    if not test_speakers and len(shuffled_spk) >= 3:
        n_test = max(1, int(round(len(shuffled_spk) * test_ratio)))
        test_speakers.update(shuffled_spk[:n_test])
        shuffled_spk = shuffled_spk[n_test:]

    n_val = max(1, int(round(len(shuffled_spk) * val_ratio))) if len(shuffled_spk) >= 2 else 0
    val_speakers = set(shuffled_spk[:n_val])
    train_speakers = set(shuffled_spk[n_val:])

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for spk in sorted(train_speakers):
        for r in by_speaker[spk]:
            if str(r.get("codec") or "pcm") not in held_codecs:
                r["split"] = "train"
                splits["train"].append(r)
    for spk in sorted(val_speakers):
        for r in by_speaker[spk]:
            if str(r.get("codec") or "pcm") not in held_codecs:
                r["split"] = "val"
                splits["val"].append(r)
    for spk in sorted(test_speakers):
        for r in by_speaker[spk]:
            if not held_codecs or str(r.get("codec") or "pcm") in held_codecs or len(all_codecs) < 2:
                r["split"] = "test"
                splits["test"].append(r)

    return splits


def validate_disjoint_splits(
    splits: dict[str, Sequence[dict[str, Any]]],
    *,
    require_codec_disjoint: bool = True,
) -> dict[str, Any]:
    """Verify zero speaker overlap across splits and optionally zero codec overlap against test."""
    spk_sets: dict[str, set[str]] = {}
    codec_sets: dict[str, set[str]] = {}
    for split_name in ("train", "val", "test"):
        rows = splits.get(split_name, ())
        spk_sets[split_name] = {str(r.get("speaker_id") or r.get("group_id")) for r in rows}
        codec_sets[split_name] = {str(r.get("codec") or "pcm") for r in rows}

    spk_overlap = {
        "train_val": sorted(spk_sets["train"] & spk_sets["val"]),
        "train_test": sorted(spk_sets["train"] & spk_sets["test"]),
        "val_test": sorted(spk_sets["val"] & spk_sets["test"]),
    }
    speaker_disjoint = not any(spk_overlap.values())

    codec_overlap = sorted((codec_sets["train"] | codec_sets["val"]) & codec_sets["test"])
    codec_disjoint = len(codec_overlap) == 0 if (codec_sets["test"] and (codec_sets["train"] or codec_sets["val"])) else True

    if not speaker_disjoint:
        raise AssertionError(f"Speaker leakage across splits: {spk_overlap}")
    if require_codec_disjoint and not codec_disjoint:
        raise AssertionError(f"Codec leakage between train/val and test splits: {codec_overlap}")

    return {
        "speaker_disjoint": speaker_disjoint,
        "codec_disjoint": codec_disjoint,
        "speaker_counts": {k: len(v) for k, v in spk_sets.items()},
        "codecs": {k: sorted(v) for k, v in codec_sets.items()},
        "codec_overlap_train_val_vs_test": codec_overlap,
    }
