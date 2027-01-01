"""Layer 3 active challenge-response verification for VERITAS."""

from __future__ import annotations

import base64
import difflib
import importlib.util
import io
import os
import secrets
import tempfile
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import soundfile as sf

from ml.extract_features import TARGET_SAMPLE_RATE, resample_audio

_ADJECTIVES = ("amber", "silver", "crimson", "cobalt", "emerald", "velvet", "copper", "nordic")
_NOUNS = ("falcon", "harbor", "cedar", "beacon", "canyon", "horizon", "glacier", "lantern")
_NUMBERS = ("two", "four", "five", "seven", "nine", "eleven", "thirteen")


@dataclass
class ChallengeRecord:
    challenge_id: str
    phrase: str
    issued_at: float
    expires_at: float
    used: bool = False


def decode_audio_payload(
    audio_bytes: bytes | None = None,
    audio_b64: str | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Decode WAV or raw PCM16 bytes/base64 into mono 16kHz float32 audio."""
    raw = audio_bytes
    if raw is None and audio_b64:
        payload = audio_b64.split(",", 1)[-1].strip()
        raw = base64.b64decode(payload)
    if not raw:
        return np.zeros(0, dtype=np.float32), TARGET_SAMPLE_RATE

    # Check for WAV/RIFF or FLAC/OGG container header first
    if raw[:4] in (b"RIFF", b"fLaC", b"OggS"):
        audio, orig_sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1, dtype=np.float32)
        if int(orig_sr) != TARGET_SAMPLE_RATE:
            arr = resample_audio(arr, orig_sr=int(orig_sr), target_sr=TARGET_SAMPLE_RATE)
        return np.ascontiguousarray(arr, dtype=np.float32), TARGET_SAMPLE_RATE

    # Fallback: treat raw bytes as 16-bit signed little-endian PCM
    usable_len = len(raw) - (len(raw) % 2)
    pcm = np.frombuffer(raw[:usable_len], dtype=np.int16).astype(np.float32) / 32768.0
    if int(sample_rate) != TARGET_SAMPLE_RATE:
        pcm = resample_audio(pcm, orig_sr=int(sample_rate), target_sr=TARGET_SAMPLE_RATE)
    return np.ascontiguousarray(pcm, dtype=np.float32), TARGET_SAMPLE_RATE


class ChallengeManager:
    """Issues time-bounded spoken challenges and verifies submitted audio responses."""

    def __init__(
        self,
        default_ttl_seconds: int = 120,
        whisper_model_name: str | None = None,
        whisper_local_files_only: bool | None = None,
    ):
        self.default_ttl_seconds = int(default_ttl_seconds)
        self.whisper_model_name = (
            whisper_model_name
            or os.getenv("VERITAS_WHISPER_MODEL", "tiny.en").strip()
            or "tiny.en"
        )
        if whisper_local_files_only is None:
            env_local = os.getenv("VERITAS_WHISPER_LOCAL_ONLY", "true").strip().lower()
            self.whisper_local_files_only = env_local not in {"0", "false", "no"}
        else:
            self.whisper_local_files_only = bool(whisper_local_files_only)
        self._challenges: dict[str, ChallengeRecord] = {}
        self._lock = threading.Lock()
        self._faster_whisper_model: Any = None
        self._asr_load_error: str | None = None
        self._telemetry: dict[str, Any] = {
            "total_verifications": 0,
            "asr_attempted": 0,
            "asr_verified": 0,
            "asr_failed": 0,
            "fallback_attempted": 0,
            "fallback_verified": 0,
            "fallback_failed": 0,
            "transcript_hint_attempted": 0,
            "transcript_hint_verified": 0,
            "transcript_hint_failed": 0,
            "rejected_pre_verification": 0,
            "by_backend": Counter(),
        }

    @property
    def active_count(self) -> int:
        now = time.time()
        return sum(1 for rec in self._challenges.values() if not rec.used and rec.expires_at > now)

    def issue_challenge(self, ttl_seconds: int | None = None) -> dict[str, Any]:
        """Create and store a random spoken challenge phrase with expiration."""
        ttl = int(ttl_seconds or self.default_ttl_seconds)
        now = time.time()
        challenge_id = uuid.uuid4().hex[:12]
        phrase = " ".join(
            [
                secrets.choice(_ADJECTIVES),
                secrets.choice(_NOUNS),
                secrets.choice(_NUMBERS),
                secrets.choice(_NUMBERS),
            ]
        )
        record = ChallengeRecord(
            challenge_id=challenge_id,
            phrase=phrase,
            issued_at=now,
            expires_at=now + ttl,
        )
        self._challenges[challenge_id] = record
        return {
            "challenge_id": record.challenge_id,
            "phrase": record.phrase,
            "issued_at": record.issued_at,
            "expires_at": record.expires_at,
            "ttl_seconds": ttl,
        }

    def _try_local_asr(self, audio: np.ndarray, sample_rate: int) -> tuple[str | None, str]:
        """Attempt local speech-to-text if an optional ASR backend is installed."""
        if audio.size < int(0.4 * sample_rate):
            return None, "audio_too_short"

        # 1. Try faster-whisper if installed and locally cached
        try:
            from faster_whisper import WhisperModel  # type: ignore

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                sf.write(tmp_path, audio, sample_rate, subtype="PCM_16")
                with self._lock:
                    if self._faster_whisper_model is None:
                        self._faster_whisper_model = WhisperModel(
                            self.whisper_model_name,
                            device="cpu",
                            compute_type="int8",
                            local_files_only=self.whisper_local_files_only,
                        )
                    model = self._faster_whisper_model
                segments, _ = model.transcribe(tmp_path, beam_size=1)
                text = " ".join(seg.text.strip() for seg in segments).strip()
                if text:
                    self._asr_load_error = None
                    return text, "faster_whisper"
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        except Exception as exc:
            self._asr_load_error = f"faster_whisper:{type(exc).__name__}"

        # 2. Try openai-whisper if installed
        try:
            import whisper  # type: ignore

            model = whisper.load_model(self.whisper_model_name, device="cpu")
            res = model.transcribe(audio.astype(np.float32), fp16=False)
            text = str(res.get("text", "")).strip()
            if text:
                self._asr_load_error = None
                return text, "openai_whisper"
        except Exception as exc:
            if not self._asr_load_error:
                self._asr_load_error = f"openai_whisper:{type(exc).__name__}"

        return None, "acoustic_cadence_fallback"

    def _evaluate_acoustic_cadence(self, audio: np.ndarray, sample_rate: int, expected_phrase: str) -> tuple[bool, float, str]:
        """Deterministic non-ASR fallback validating speech duration, energy, and syllable bursts."""
        duration_sec = audio.size / max(sample_rate, 1)
        rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size > 0 else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0

        if duration_sec < 0.5 or rms < 0.005 or peak < 0.02:
            return False, 0.1, "insufficient_speech_energy"

        # Estimate active speech bursts (25 ms frames, 10 ms hop)
        frame_len = int(round(0.025 * sample_rate))
        hop_len = int(round(0.010 * sample_rate))
        if audio.size < frame_len:
            return False, 0.15, "audio_too_short"

        n_frames = 1 + (audio.size - frame_len) // hop_len
        strides = (audio.strides[0] * hop_len, audio.strides[0])
        frames = np.lib.stride_tricks.as_strided(audio, shape=(n_frames, frame_len), strides=strides)
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        active_thresh = max(0.008, float(np.max(frame_rms)) * 0.22)
        active_ratio = float(np.mean(frame_rms >= active_thresh))

        # Count energy modulation peaks as spoken syllable/word proxy
        kernel = np.hanning(9)
        kernel /= np.sum(kernel)
        env = np.convolve(frame_rms, kernel, mode="same")
        peak_thresh = float(np.mean(env)) * 0.85
        bursts = int(
            np.sum((env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:]) & (env[1:-1] > peak_thresh))
        )
        expected_words = max(1, len(expected_phrase.split()))
        cadence_match = 1.0 - min(1.0, abs(bursts - expected_words) / max(expected_words + 2, 4))

        confidence = float(np.clip(0.45 * min(1.0, active_ratio / 0.35) + 0.55 * cadence_match, 0.0, 0.92))
        verified = bool(active_ratio >= 0.20 and bursts >= max(2, expected_words // 2) and confidence >= 0.55)
        note = "asr_unavailable_acoustic_cadence_verified" if verified else "asr_unavailable_cadence_mismatch"
        return verified, confidence, note

    def _record_outcome(self, backend: str, verified: bool | None, pre_rejected: bool = False) -> None:
        """Track separate Layer 3 ASR, transcript-hint, and fallback invocation rates."""
        with self._lock:
            self._telemetry["total_verifications"] += 1
            self._telemetry["by_backend"][backend] += 1
            if pre_rejected or verified is None:
                self._telemetry["rejected_pre_verification"] += 1
                return
            if backend in {"faster_whisper", "openai_whisper"}:
                self._telemetry["asr_attempted"] += 1
                if verified:
                    self._telemetry["asr_verified"] += 1
                else:
                    self._telemetry["asr_failed"] += 1
            elif backend == "transcript_hint":
                self._telemetry["transcript_hint_attempted"] += 1
                if verified:
                    self._telemetry["transcript_hint_verified"] += 1
                else:
                    self._telemetry["transcript_hint_failed"] += 1
            else:
                self._telemetry["fallback_attempted"] += 1
                if verified:
                    self._telemetry["fallback_verified"] += 1
                else:
                    self._telemetry["fallback_failed"] += 1

    def get_telemetry(self) -> dict[str, Any]:
        """Return separate Layer 3 ASR vs. acoustic-cadence fallback counts and rates."""
        with self._lock:
            total = int(self._telemetry["total_verifications"])
            asr_att = int(self._telemetry["asr_attempted"])
            asr_ok = int(self._telemetry["asr_verified"])
            fb_att = int(self._telemetry["fallback_attempted"])
            fb_ok = int(self._telemetry["fallback_verified"])
            hint_att = int(self._telemetry["transcript_hint_attempted"])
            hint_ok = int(self._telemetry["transcript_hint_verified"])
            active_attempts = asr_att + fb_att + hint_att
            return {
                "faster_whisper_installed": importlib.util.find_spec("faster_whisper") is not None,
                "openai_whisper_installed": importlib.util.find_spec("whisper") is not None,
                "whisper_model_name": self.whisper_model_name,
                "whisper_local_files_only": self.whisper_local_files_only,
                "last_asr_error": self._asr_load_error,
                "active_challenges": self.active_count,
                "total_verifications": total,
                "active_attempts": active_attempts,
                "asr_attempted": asr_att,
                "asr_verified": asr_ok,
                "asr_failed": int(self._telemetry["asr_failed"]),
                "asr_rate": round(asr_att / active_attempts, 6) if active_attempts else 0.0,
                "asr_verified_rate": round(asr_ok / asr_att, 6) if asr_att else None,
                "fallback_attempted": fb_att,
                "fallback_verified": fb_ok,
                "fallback_failed": int(self._telemetry["fallback_failed"]),
                "fallback_rate": round(fb_att / active_attempts, 6) if active_attempts else 0.0,
                "fallback_verified_rate": round(fb_ok / fb_att, 6) if fb_att else None,
                "transcript_hint_attempted": hint_att,
                "transcript_hint_verified": hint_ok,
                "transcript_hint_rate": round(hint_att / active_attempts, 6) if active_attempts else 0.0,
                "rejected_pre_verification": int(self._telemetry["rejected_pre_verification"]),
                "by_backend": dict(self._telemetry["by_backend"]),
            }

    def verify_challenge(
        self,
        challenge_id: str,
        audio_bytes: bytes | None = None,
        audio_b64: str | None = None,
        sample_rate: int = TARGET_SAMPLE_RATE,
        transcript_hint: str | None = None,
    ) -> dict[str, Any]:
        """Validate submitted response against an issued challenge."""
        record = self._challenges.get(challenge_id)
        if record is None:
            self._record_outcome("none", None, pre_rejected=True)
            return {
                "challenge_id": challenge_id,
                "verified": False,
                "confidence": 0.0,
                "notes": "challenge_not_found",
                "phrase": None,
                "backend": "none",
            }

        now = time.time()
        if record.used:
            self._record_outcome("none", None, pre_rejected=True)
            return {
                "challenge_id": challenge_id,
                "verified": False,
                "confidence": 0.0,
                "notes": "challenge_already_used",
                "phrase": record.phrase,
                "backend": "none",
            }
        if now > record.expires_at:
            self._record_outcome("none", None, pre_rejected=True)
            return {
                "challenge_id": challenge_id,
                "verified": False,
                "confidence": 0.0,
                "notes": "challenge_expired",
                "phrase": record.phrase,
                "backend": "none",
            }

        audio, sr = decode_audio_payload(audio_bytes=audio_bytes, audio_b64=audio_b64, sample_rate=sample_rate)
        if audio.size == 0:
            self._record_outcome("none", None, pre_rejected=True)
            return {
                "challenge_id": challenge_id,
                "verified": False,
                "confidence": 0.0,
                "notes": "empty_audio_payload",
                "phrase": record.phrase,
                "backend": "none",
            }

        transcript = transcript_hint.strip() if transcript_hint else None
        backend = "transcript_hint" if transcript else "acoustic_cadence_fallback"
        if transcript is None:
            transcript, backend = self._try_local_asr(audio, sr)

        if transcript:
            expected_norm = " ".join(record.phrase.lower().split())
            got_norm = " ".join(transcript.lower().split())
            seq_ratio = difflib.SequenceMatcher(None, expected_norm, got_norm).ratio()
            expected_words = set(expected_norm.split())
            got_words = set(got_norm.split())
            word_overlap = len(expected_words & got_words) / max(len(expected_words), 1)
            confidence = float(np.clip(0.5 * seq_ratio + 0.5 * word_overlap, 0.0, 1.0))
            verified = confidence >= 0.65
            notes = "phrase_matched" if verified else "phrase_mismatch"
        else:
            verified, confidence, notes = self._evaluate_acoustic_cadence(audio, sr, record.phrase)

        record.used = True
        self._record_outcome(backend, verified, pre_rejected=False)
        return {
            "challenge_id": challenge_id,
            "phrase": record.phrase,
            "verified": verified,
            "confidence": round(confidence, 4),
            "transcript": transcript,
            "notes": notes,
            "backend": backend,
        }
