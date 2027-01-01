"""Stage 3 verification tests: Layer 3 ASR/fallback telemetry and FP32/INT8 benchmark helpers."""

from __future__ import annotations

import base64
import io
import socket
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import requests
import soundfile as sf
import uvicorn

from backend.app import create_app
from backend.pattern_memory import PatternMemoryConfig, PatternMemoryStore
from ml.challenge import ChallengeManager
from ml.extract_features import TARGET_SAMPLE_RATE
from ml.generate_test_sample import generate_human_like_clip
from ml.inference import DEFAULT_ARTIFACTS_DIR
from scripts.run_stage3_eval import (
    _build_session,
    _evaluate_onnx_pair_on_windows,
    _slice_non_overlapping_windows,
)


def _audio_b64(audio: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> str:
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TestLayer3AsrAndFallbackTelemetry(unittest.TestCase):
    def test_separate_fallback_and_faster_whisper_asr_rate_logging(self) -> None:
        cm = ChallengeManager()
        speech = generate_human_like_clip(duration_sec=2.5, seed=11)

        # 1. Default invocation without local faster-whisper -> acoustic cadence fallback
        c1 = cm.issue_challenge()
        with patch.dict(sys.modules, {"faster_whisper": None, "whisper": None}):
            r1 = cm.verify_challenge(c1["challenge_id"], audio_bytes=base64.b64decode(_audio_b64(speech)))
        self.assertEqual(r1["backend"], "acoustic_cadence_fallback")

        t1 = cm.get_telemetry()
        self.assertEqual(t1["fallback_attempted"], 1)
        self.assertEqual(t1["asr_attempted"], 0)
        self.assertEqual(t1["fallback_rate"], 1.0)
        self.assertEqual(t1["asr_rate"], 0.0)

        # 2. Optional faster-whisper ASR path -> logs ASR rate & verified rate separately
        c2 = cm.issue_challenge()
        expected_phrase = c2["phrase"]

        class _FakeWhisperModel:
            def __init__(self, model_name: str, **kwargs: object) -> None:
                self.model_name = model_name
                self.kwargs = kwargs

            def transcribe(self, audio_path: str, beam_size: int = 1) -> tuple[list[SimpleNamespace], dict]:
                return [SimpleNamespace(text=expected_phrase)], {"language": "en"}

        fake_mod = types.ModuleType("faster_whisper")
        fake_mod.WhisperModel = _FakeWhisperModel  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"faster_whisper": fake_mod}):
            r2 = cm.verify_challenge(c2["challenge_id"], audio_bytes=base64.b64decode(_audio_b64(speech)))

        self.assertEqual(r2["backend"], "faster_whisper")
        self.assertTrue(r2["verified"])
        self.assertEqual(r2["transcript"], expected_phrase)

        t2 = cm.get_telemetry()
        self.assertEqual(t2["active_attempts"], 2)
        self.assertEqual(t2["asr_attempted"], 1)
        self.assertEqual(t2["asr_verified"], 1)
        self.assertEqual(t2["fallback_attempted"], 1)
        self.assertAlmostEqual(t2["asr_rate"], 0.5, places=6)
        self.assertAlmostEqual(t2["fallback_rate"], 0.5, places=6)
        self.assertEqual(t2["asr_verified_rate"], 1.0)
        self.assertEqual(t2["by_backend"]["acoustic_cadence_fallback"], 1)
        self.assertEqual(t2["by_backend"]["faster_whisper"], 1)

    def test_api_status_and_challenge_stats_expose_layer3_rates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = PatternMemoryStore(
                PatternMemoryConfig(store_path=Path(tmp) / "patterns.json", supabase_url=None, supabase_key=None)
            )
            app = create_app(artifacts_dir=DEFAULT_ARTIFACTS_DIR, pattern_store=store)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                port = int(sock.getsockname()[1])
            base_url = f"http://127.0.0.1:{port}"
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            try:
                ready = False
                for _ in range(50):
                    try:
                        if requests.get(f"{base_url}/api/status", timeout=2.0).status_code == 200:
                            ready = True
                            break
                    except Exception:
                        time.sleep(0.1)
                self.assertTrue(ready)

                issued = requests.post(f"{base_url}/challenge/issue", json={"ttl_seconds": 60}, timeout=5.0).json()
                speech = generate_human_like_clip(duration_sec=2.0, seed=21)
                resp = requests.post(
                    f"{base_url}/challenge/verify",
                    json={"challenge_id": issued["challenge_id"], "audio_b64": _audio_b64(speech), "sample_rate": 16000},
                    timeout=10.0,
                )
                self.assertEqual(resp.status_code, 200)

                stats = requests.get(f"{base_url}/api/challenge/stats", timeout=5.0).json()
                status = requests.get(f"{base_url}/api/status", timeout=5.0).json()
                self.assertIn("layer3", status)
                self.assertEqual(stats["total_verifications"], 1)
                self.assertIn("fallback_rate", stats)
                self.assertIn("asr_rate", stats)
                self.assertEqual(status["layer3"]["total_verifications"], 1)
            finally:
                server.should_exit = True
                thread.join(timeout=5.0)


class TestStage3BenchmarkHelpers(unittest.TestCase):
    def test_slice_non_overlapping_windows_and_onnx_pair_eval(self) -> None:
        speech = generate_human_like_clip(duration_sec=4.5, seed=33)
        wins = _slice_non_overlapping_windows(speech)
        self.assertEqual(len(wins), 2)

        fp32_sess = _build_session(DEFAULT_ARTIFACTS_DIR / "veritas_model.onnx", num_threads=1)
        int8_sess = _build_session(DEFAULT_ARTIFACTS_DIR / "veritas_model_int8.onnx", num_threads=1)
        rng = np.random.default_rng(42)
        dummy_x = rng.normal(0.0, 1.0, size=(8, 198, 60)).astype(np.float32)
        dummy_y = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)

        out = _evaluate_onnx_pair_on_windows(
            fp32_sess=fp32_sess,
            int8_sess=int8_sess,
            x_windows=dummy_x,
            y_true=dummy_y,
            win_clip_idx=None,
            clip_labels=None,
            temperature=0.9399,
            threshold=0.511558,
        )
        self.assertEqual(out["n_items"], 8)
        self.assertIn("accuracy_wilson_95_ci", out["int8_metrics"])
        self.assertIn("accuracy_clopper_pearson_95_ci", out["fp32_metrics"])
        self.assertIn("mcnemar_accuracy", out["fp32_vs_int8_parity"])


if __name__ == "__main__":
    unittest.main()
