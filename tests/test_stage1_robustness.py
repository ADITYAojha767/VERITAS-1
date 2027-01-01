"""Stage 1 verification tests: codec/channel/enhancement stress, stats, same-hardware eval & ONNX explainability."""

from __future__ import annotations

import base64
import contextlib
import io
import shutil
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import requests
import soundfile as sf
import uvicorn

from backend.app import create_app
from backend.pattern_memory import PatternMemoryConfig, PatternMemoryStore
from backend.security import SecurityConfig
from ml.evaluate_samples import evaluate_suite
from ml.explain import ExplainabilityEngine
from ml.extract_features import TARGET_SAMPLE_RATE, _find_ffmpeg_binary
from ml.generate_test_sample import generate_human_like_clip, generate_synthetic_like_clip
from ml.inference import DEFAULT_CALIBRATION_PATH, DEFAULT_INT8_MODEL, VeritasDetector
from ml.stress_pipeline import (
    EXTENDED_CONDITION_NAMES,
    apply_stress_condition,
    build_disjoint_splits,
    clopper_pearson_ci,
    mcnemar_paired_test,
    validate_disjoint_splits,
    wilson_ci,
)
from ml.stress_test import run_stress_suite


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _running_server(app) -> Iterator[str]:
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        ready = False
        for _ in range(60):
            try:
                r = requests.get(f"{base_url}/api/status", timeout=2.0)
                if r.status_code == 200:
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        if not ready:
            raise RuntimeError("Stage 1 test server failed to start")
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


class TestStressPipelineAndStats(unittest.TestCase):
    def test_all_codec_channel_enhancement_and_multigen_transforms(self) -> None:
        clip = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
        for cond_name in EXTENDED_CONDITION_NAMES:
            with self.subTest(condition=cond_name):
                res = apply_stress_condition(
                    clip,
                    cond_name,
                    sample_rate=TARGET_SAMPLE_RATE,
                    seed=42,
                    use_ffmpeg=False,
                )
                audio = res["audio"]
                self.assertEqual(audio.shape, clip.shape)
                self.assertEqual(audio.dtype, np.float32)
                self.assertTrue(np.all(np.isfinite(audio)))
                self.assertLessEqual(float(np.max(np.abs(audio))), 1.0 + 1e-5)

        if _find_ffmpeg_binary() is not None:
            for ff_cond in ("mp3_64k", "opus_24k", "transcode_chain_multi"):
                with self.subTest(ffmpeg_condition=ff_cond):
                    res = apply_stress_condition(
                        clip,
                        ff_cond,
                        sample_rate=TARGET_SAMPLE_RATE,
                        seed=42,
                        use_ffmpeg=True,
                    )
                    self.assertIn("ffmpeg", res["codec_backend"])
                    self.assertEqual(res["audio"].shape, clip.shape)

    def test_speaker_and_codec_disjoint_splits(self) -> None:
        catalog = []
        for spk_i in range(10):
            spk = f"spk_{spk_i:02d}"
            codec = "opus_16k" if spk_i >= 8 else ("mp3_64k" if spk_i % 2 == 0 else "pcm")
            for u in range(2):
                catalog.append({"clip_id": f"{spk}_{u}", "speaker_id": spk, "codec": codec, "label": "genuine"})

        splits = build_disjoint_splits(catalog, test_codecs={"opus_16k"}, seed=7)
        report = validate_disjoint_splits(splits, require_codec_disjoint=True)
        self.assertTrue(report["speaker_disjoint"])
        self.assertTrue(report["codec_disjoint"])

        # Corrupt test split with a leaked speaker from train and assert rejection
        bad_splits = {
            "train": list(splits["train"]),
            "val": list(splits["val"]),
            "test": list(splits["test"]) + [dict(splits["train"][0], codec="opus_16k")],
        }
        with self.assertRaises(AssertionError):
            validate_disjoint_splits(bad_splits, require_codec_disjoint=True)

    def test_confidence_intervals_and_mcnemar_significance(self) -> None:
        w = wilson_ci(18, 20, confidence=0.95)
        cp = clopper_pearson_ci(18, 20, confidence=0.95)
        self.assertAlmostEqual(w["rate"], 0.90, places=4)
        self.assertAlmostEqual(cp["rate"], 0.90, places=4)
        self.assertGreater(w["low"], 0.65)
        self.assertLess(w["high"], 1.0)
        self.assertLessEqual(cp["low"], w["low"])
        self.assertGreaterEqual(cp["high"], w["high"])

        y_true = [0] * 10 + [1] * 10
        preds_a = list(y_true)
        preds_b = [1] * 8 + [0, 0] + [1] * 10  # 8 flips from correct to wrong
        mc_same = mcnemar_paired_test(preds_a, preds_a, y_true=y_true)
        self.assertEqual(mc_same["discordant"], 0)
        self.assertEqual(mc_same["exact_p_value"], 1.0)
        self.assertFalse(mc_same["significant_at_0_05"])

        mc_diff = mcnemar_paired_test(preds_a, preds_b, y_true=y_true)
        self.assertEqual(mc_diff["discordant"], 8)
        self.assertLess(mc_diff["exact_p_value"], 0.05)
        self.assertTrue(mc_diff["significant_at_0_05"])


class TestSameHardwareEvalAndOnnxExplainability(unittest.TestCase):
    def test_evaluate_suite_and_stress_suite_schema_and_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            human = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
            synth = generate_synthetic_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
            silence = np.full(TARGET_SAMPLE_RATE * 2, 0.002, dtype=np.float32)

            sf.write(str(tmp / "sample_human.wav"), human, TARGET_SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(tmp / "sample_synthetic.wav"), synth, TARGET_SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(tmp / "silent_gate.wav"), silence, TARGET_SAMPLE_RATE, subtype="PCM_16")

            eval_rep = evaluate_suite(tmp, compare_fp32=True, seed=42, num_threads=1)
            self.assertTrue(eval_rep["same_hardware_controlled"])
            self.assertEqual(eval_rep["seed"], 42)
            self.assertEqual(eval_rep["rms_silence_threshold"], 0.008)
            self.assertGreaterEqual(eval_rep["silence_gate_summary"]["silence_gated_windows"], 1)
            self.assertIn("mode", eval_rep["layer3_status"])
            self.assertIn("hardware_spec", eval_rep)
            self.assertIn("accuracy_stats", eval_rep)
            self.assertIsNotNone(eval_rep["fp32_vs_int8_same_hardware"])
            self.assertIn("mcnemar_test", eval_rep["fp32_vs_int8_same_hardware"])

            # Run selected stress conditions across codec/channel/enhancement categories
            selected_conditions = (
                "clean",
                "telephony",
                "mp3_64k",
                "opus_16k",
                "resample_8k_to_16k",
                "loudness_norm_m23",
                "packet_loss_10pct",
                "reverb_rt60_400ms",
                "enhance_dns64_sim",
                "enhance_deepfilternet3_sim",
                "transcode_chain_multi",
            )
            stress_rep_path = tmp / "stress_report.json"
            stress_rep = run_stress_suite(
                tmp,
                report_path=stress_rep_path,
                seed=101,
                conditions=selected_conditions,
                use_ffmpeg=False,
                compare_fp32_int8=True,
                num_threads=1,
            )
            self.assertTrue(stress_rep_path.is_file())
            self.assertTrue(stress_rep["same_hardware_controlled"])
            self.assertEqual(len(stress_rep["condition_summaries"]), len(selected_conditions))
            self.assertIn("tandem_gate_summary", stress_rep)
            self.assertIsNotNone(stress_rep["fp32_vs_int8_same_hardware"])
            for cs in stress_rep["condition_summaries"]:
                self.assertIn("wilson_95_ci", cs["label_retention_vs_clean"])
                self.assertIn("clopper_pearson_95_ci", cs["label_retention_vs_clean"])
                self.assertIn("mcnemar_vs_clean", cs)

    def test_onnx_native_explainability_parity_without_pt_and_pdf_report(self) -> None:
        detector = VeritasDetector(require_int8=True, require_calibration=True)
        clip = generate_synthetic_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
        pred = detector.predict_window(clip, telephony=False, return_features=True)

        # Explicitly omit checkpoint_path and confirm reproducible ONNX-native saliency
        explainer_a = ExplainabilityEngine(onnx_path=DEFAULT_INT8_MODEL, checkpoint_path=Path("/nonexistent/model.pt"))
        explainer_b = ExplainabilityEngine(onnx_path=DEFAULT_INT8_MODEL)
        self.assertEqual(explainer_a.method, "onnx_occlusion_saliency")
        self.assertIsNone(explainer_a.torch_model)

        out_a = explainer_a.explain_window(pred["_window"], pred["_stacked"], telephony=False)
        out_b = explainer_b.explain_window(pred["_window"], pred["_stacked"], telephony=False)
        self.assertEqual(out_a["method"], "onnx_occlusion_saliency")
        self.assertEqual(out_a["artifact_mode"], "onnx_int8_native")
        self.assertEqual(out_a["heatmap"], out_b["heatmap"])
        self.assertEqual(out_a["domain_importance"], out_b["domain_importance"])
        self.assertAlmostEqual(sum(out_a["domain_importance"].values()), 1.0, places=2)

        # Verify backend /report and POST /api/export-report-pdf work cleanly with ONLY veritas_model_int8.onnx + calibration.json
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            art_only = tmp / "artifacts"
            art_only.mkdir(parents=True, exist_ok=True)
            shutil.copy2(DEFAULT_INT8_MODEL, art_only / "veritas_model_int8.onnx")
            shutil.copy2(DEFAULT_CALIBRATION_PATH, art_only / "calibration.json")

            cfg = SecurityConfig.from_env(runtime_dir=tmp / "rt", rate_limit_enabled=False)
            store = PatternMemoryStore(
                PatternMemoryConfig(store_path=tmp / "patterns.json", supabase_url=None, supabase_key=None)
            )
            app = create_app(artifacts_dir=art_only, security_config=cfg, pattern_store=store)
            self.assertEqual(app.state.explainer.method, "onnx_occlusion_saliency")

            with _running_server(app) as base_url:
                status_json = requests.get(f"{base_url}/api/status", timeout=5.0).json()
                self.assertEqual(status_json["explain_method"], "onnx_occlusion_saliency")

                buf = io.BytesIO()
                sf.write(buf, clip, TARGET_SAMPLE_RATE, format="WAV", subtype="PCM_16")
                wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                score_res = requests.post(
                    f"{base_url}/api/score",
                    json={"filename": "synth.wav", "audio_b64": wav_b64, "include_details": True},
                    timeout=10.0,
                )
                self.assertEqual(score_res.status_code, 200)
                score_body = score_res.json()
                self.assertEqual(score_body["explainability"]["method"], "onnx_occlusion_saliency")

                report_html = requests.get(f"{base_url}/report", timeout=5.0)
                self.assertEqual(report_html.status_code, 200)
                self.assertIn("VERITAS", report_html.text)

                report_payload = {
                    "session_metadata": {
                        "generated_at_iso": "2027-01-01T00:00:00Z",
                        "input_source": "synth.wav",
                        "duration_sec": score_body["duration_sec"],
                        "sample_rate": TARGET_SAMPLE_RATE,
                        "native_sample_rate": TARGET_SAMPLE_RATE,
                        "hop_sec": 1.0,
                        "telephony_filter_enabled": False,
                        "model_artifact": "veritas_model_int8.onnx",
                        "backend": "onnx_int8",
                        "calibration": {"temperature": detector.temperature, "spoof_alert_threshold": detector.threshold},
                    },
                    "verdict": {
                        "final_verdict": score_body["verdict"],
                        "overall_risk_score": score_body["risk_score"],
                        "tandem_rejected": score_body["tandem_rejected"],
                        "trimmed_mean_llr": score_body["trimmed_mean_llr"],
                        "trimmed_p_spoof": score_body["risk_score"],
                        "active_voiced_windows": score_body["active_windows"],
                        "silence_windows_gated": score_body["silence_windows"],
                    },
                    "layer1_acoustic": {
                        "avg_inference_ms": 20.0,
                        "windows": [
                            {
                                "window_index": 0,
                                "start_sec": 0.0,
                                "end_sec": 2.0,
                                "rms": 0.1,
                                "llr": score_body["trimmed_mean_llr"],
                                "acoustic_p_spoof": score_body["risk_score"],
                                "ema_p_spoof": score_body["risk_score"],
                                "fused_risk": score_body["risk_score"],
                                "label": "synthetic",
                                "inference_ms": 20.0,
                            }
                        ],
                    },
                    "layer2_prosody": score_body.get("layer2_prosody"),
                    "layer3_challenge_response": {"executed": False},
                    "saliency_preview": {
                        "bands": score_body["explainability"]["freq_bands_hz"],
                        "matrix": score_body["explainability"]["heatmap"],
                    },
                }
                pdf_res = requests.post(f"{base_url}/api/export-report-pdf", json=report_payload, timeout=10.0)
                self.assertEqual(pdf_res.status_code, 200)
                self.assertTrue(pdf_res.content.startswith(b"%PDF-"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
