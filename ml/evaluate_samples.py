"""Batch evaluation CLI for running VERITAS over a folder of WAV/FLAC/audio clips.

Emits controlled same-hardware baselines, RMS silence gate (0.008) logs, tandem-gate
triggers, Layer 3 fallback/Whisper ASR status, 95% Wilson & Clopper-Pearson CIs, and
paired McNemar significance tests when comparing FP32 vs INT8 ONNX models.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ml.extract_features import (
    DEFAULT_HOP_SEC,
    DEFAULT_WINDOW_SEC,
    TARGET_SAMPLE_RATE,
    load_audio,
    slice_sliding_windows,
)
from ml.inference import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_FP32_MODEL,
    DEFAULT_INT8_MODEL,
    SILENCE_RMS_THRESHOLD,
    VeritasDetector,
)
from ml.prosody import ProsodyTracker
from ml.stress_pipeline import (
    clopper_pearson_ci,
    get_git_sha,
    get_hardware_spec,
    mcnemar_paired_test,
    probe_layer3_backend,
    wilson_ci,
)


def _infer_clip_label(rel_name: str) -> int | None:
    """Infer binary ground-truth label from filename conventions when available (0=genuine, 1=synthetic)."""
    low = rel_name.lower()
    if any(tok in low for tok in ("synthetic", "spoof", "fake", "tts", "clone")):
        return 1
    if any(tok in low for tok in ("human", "genuine", "bonafide", "real")):
        return 0
    return None


def _run_llr_tandem_tracker(
    risk_score: float,
    llr: float,
    active_llrs: list[float],
    consecutive_high: int,
    ever_tandem: bool,
    tandem_peak_p: float,
    *,
    single_threshold: float = 0.88,
    consecutive_threshold: float = 0.78,
    consecutive_required: int = 2,
    genuine_max: float = 0.387,
    spoof_threshold: float = 0.511558,
) -> tuple[float, int, bool, float, bool]:
    """Track trimmed-mean LLR + corroborated tandem gate identically to backend."""
    active_llrs.append(float(llr))
    arr = np.sort(np.asarray(active_llrs, dtype=np.float64))
    if arr.size >= 3:
        trim = int(0.20 * arr.size)
        if trim > 0 and 2 * trim < arr.size:
            arr = arr[trim:-trim]
    trimmed_llr = float(np.mean(arr))
    trimmed_p = float(1.0 / (1.0 + np.exp(np.clip(trimmed_llr, -50.0, 50.0))))

    if risk_score >= consecutive_threshold:
        consecutive_high += 1
    else:
        consecutive_high = 0

    if risk_score >= single_threshold or consecutive_high >= consecutive_required:
        ever_tandem = True
        tandem_peak_p = max(tandem_peak_p, risk_score)

    n = len(active_llrs)
    high_ratio = sum(1 for v in active_llrs if (1.0 / (1.0 + np.exp(np.clip(v, -50.0, 50.0)))) >= consecutive_threshold) / max(n, 1)
    corroborated = n < 5 or trimmed_p >= genuine_max or high_ratio >= 0.25
    tandem_triggered = bool((ever_tandem and corroborated) or trimmed_p >= single_threshold)
    return trimmed_p, consecutive_high, ever_tandem, tandem_peak_p, tandem_triggered


def evaluate_directory(
    input_dir: str | Path,
    telephony: bool = False,
    threshold: float | None = None,
    *,
    detector: VeritasDetector | None = None,
    num_threads: int = 1,
) -> list[dict[str, Any]]:
    """Evaluate audio clips inside input_dir with RMS silence gating and tandem-gate logs."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {root}")

    exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)
    if not files:
        raise ValueError(f"No audio files found in {root}")

    if detector is None:
        detector = VeritasDetector(threshold=threshold, num_threads=num_threads)
    eff_threshold = float(threshold) if threshold is not None else detector.threshold
    genuine_max = max(0.30, round(eff_threshold - 0.125, 3))

    mode_label = "Telephony (300-3400Hz)" if telephony else "Wideband (16kHz)"
    rows: list[dict[str, Any]] = []

    for path in files:
        audio, sr = load_audio(path, target_sr=TARGET_SAMPLE_RATE)
        windows = slice_sliding_windows(
            audio,
            sample_rate=sr,
            window_sec=DEFAULT_WINDOW_SEC,
            hop_sec=DEFAULT_HOP_SEC,
        )
        prosody = ProsodyTracker(sample_rate=sr)
        risk_scores: list[float] = []
        latencies_ms: list[float] = []
        active_llrs: list[float] = []
        silence_gated = 0
        consecutive_high = 0
        ever_tandem = False
        tandem_peak_p = 0.0
        tandem_triggered = False
        trimmed_p = 0.0

        for win_audio, _s0, _s1 in windows:
            l1 = detector.predict_window(win_audio, sample_rate=sr, telephony=telephony)
            if l1["is_silence"]:
                silence_gated += 1
                latencies_ms.append(float(l1["inference_ms"]))
                continue
            l2 = prosody.update(win_audio, sample_rate=sr)
            combined_risk = float(np.clip(0.75 * l1["risk_score"] + 0.25 * l2["prosody_risk"], 0.0, 1.0))
            risk_scores.append(combined_risk)
            latencies_ms.append(float(l1["inference_ms"]))
            trimmed_p, consecutive_high, ever_tandem, tandem_peak_p, tandem_triggered = _run_llr_tandem_tracker(
                float(l1["risk_score"]),
                float(l1["llr"]),
                active_llrs,
                consecutive_high,
                ever_tandem,
                tandem_peak_p,
                genuine_max=genuine_max,
                spoof_threshold=eff_threshold,
            )

        active_count = len(risk_scores)
        avg_risk = float(np.mean(risk_scores)) if risk_scores else 0.0
        if active_count == 0:
            pred_label = "silence"
        elif tandem_triggered or avg_risk >= eff_threshold:
            pred_label = "synthetic"
        else:
            pred_label = "genuine"

        avg_latency = float(np.mean(latencies_ms)) if latencies_ms else 0.0
        rel = path.relative_to(root).as_posix()
        rows.append(
            {
                "filename": rel,
                "expected_label": (
                    "synthetic" if _infer_clip_label(rel) == 1 else ("genuine" if _infer_clip_label(rel) == 0 else None)
                ),
                "mode": mode_label,
                "windows": len(windows),
                "active_windows": active_count,
                "silence_gated_windows": silence_gated,
                "silence_rms_threshold": detector.silence_rms_threshold,
                "avg_risk": round(avg_risk, 4),
                "trimmed_p_spoof": round(trimmed_p, 4),
                "tandem_triggered": tandem_triggered,
                "tandem_peak_p": round(tandem_peak_p, 4),
                "predicted_label": pred_label,
                "avg_latency_ms": round(avg_latency, 2),
                "backend": detector.backend,
            }
        )

    return rows


def evaluate_suite(
    input_dir: str | Path,
    telephony: bool = False,
    threshold: float | None = None,
    *,
    compare_fp32: bool = True,
    seed: int = 42,
    num_threads: int = 1,
    int8_model_path: str | Path = DEFAULT_INT8_MODEL,
    fp32_model_path: str | Path = DEFAULT_FP32_MODEL,
    calibration_path: str | Path | None = DEFAULT_CALIBRATION_PATH,
) -> dict[str, Any]:
    """Run controlled same-hardware directory evaluation with CIs, McNemar parity, and gate logs."""
    hw_spec = get_hardware_spec(num_threads=num_threads)
    layer3_status = probe_layer3_backend()

    int8_det = VeritasDetector(
        int8_model_path=int8_model_path,
        fp32_model_path=fp32_model_path,
        calibration_path=calibration_path,
        threshold=threshold,
        num_threads=num_threads,
    )
    t0 = time.perf_counter()
    rows = evaluate_directory(input_dir, telephony=telephony, threshold=threshold, detector=int8_det, num_threads=num_threads)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    labeled_rows = [r for r in rows if r.get("expected_label") in {"genuine", "synthetic"} and r["predicted_label"] != "silence"]
    correct = sum(1 for r in labeled_rows if r["predicted_label"] == r["expected_label"])
    accuracy_stats = (
        {
            "n_labeled": len(labeled_rows),
            "correct": correct,
            "wilson_95_ci": wilson_ci(correct, len(labeled_rows), 0.95),
            "clopper_pearson_95_ci": clopper_pearson_ci(correct, len(labeled_rows), 0.95),
        }
        if labeled_rows
        else None
    )

    fp32_vs_int8: dict[str, Any] | None = None
    fp32_path = Path(fp32_model_path)
    int8_path = Path(int8_model_path)
    if compare_fp32 and fp32_path.is_file() and int8_path.is_file():
        fp32_det = VeritasDetector(
            int8_model_path=fp32_path,
            fp32_model_path=fp32_path,
            calibration_path=calibration_path,
            threshold=threshold,
            num_threads=num_threads,
        )
        fp32_det.backend = "onnx_fp32"
        fp32_rows = evaluate_directory(
            input_dir,
            telephony=telephony,
            threshold=threshold,
            detector=fp32_det,
            num_threads=num_threads,
        )
        preds_int8 = [1 if r["predicted_label"] == "synthetic" else 0 for r in rows]
        preds_fp32 = [1 if r["predicted_label"] == "synthetic" else 0 for r in fp32_rows]
        y_true = [_infer_clip_label(r["filename"]) for r in rows]
        paired_y = [int(y) for y in y_true] if all(y is not None for y in y_true) else None
        risk_diffs = [abs(float(a["avg_risk"]) - float(b["avg_risk"])) for a, b in zip(rows, fp32_rows)]

        fp32_vs_int8 = {
            "same_hardware_controlled": True,
            "hardware_spec": hw_spec,
            "max_avg_risk_diff": round(max(risk_diffs) if risk_diffs else 0.0, 6),
            "agreement_rate": round(sum(a == b for a, b in zip(preds_int8, preds_fp32)) / max(1, len(rows)), 6),
            "mcnemar_test": mcnemar_paired_test(preds_fp32, preds_int8, y_true=paired_y),
            "int8_avg_latency_ms": round(float(np.mean([r["avg_latency_ms"] for r in rows])), 2),
            "fp32_avg_latency_ms": round(float(np.mean([r["avg_latency_ms"] for r in fp32_rows])), 2),
        }
        if paired_y is not None:
            fp32_ok = sum(int(p == y) for p, y in zip(preds_fp32, paired_y))
            int8_ok = sum(int(p == y) for p, y in zip(preds_int8, paired_y))
            fp32_vs_int8["fp32_accuracy_wilson_ci"] = wilson_ci(fp32_ok, len(paired_y), 0.95)
            fp32_vs_int8["fp32_accuracy_clopper_pearson_ci"] = clopper_pearson_ci(fp32_ok, len(paired_y), 0.95)
            fp32_vs_int8["int8_accuracy_wilson_ci"] = wilson_ci(int8_ok, len(paired_y), 0.95)
            fp32_vs_int8["int8_accuracy_clopper_pearson_ci"] = clopper_pearson_ci(int8_ok, len(paired_y), 0.95)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": get_git_sha(),
        "seed": int(seed),
        "same_hardware_controlled": True,
        "hardware_spec": hw_spec,
        "backend": int8_det.backend,
        "threshold": int8_det.threshold,
        "temperature": int8_det.temperature,
        "rms_silence_threshold": int8_det.silence_rms_threshold,
        "silence_gate_summary": {
            "total_windows": sum(r["windows"] for r in rows),
            "active_windows": sum(r["active_windows"] for r in rows),
            "silence_gated_windows": sum(r["silence_gated_windows"] for r in rows),
        },
        "tandem_gate_summary": {
            "triggers": sum(1 for r in rows if r["tandem_triggered"]),
            "triggered_files": [r["filename"] for r in rows if r["tandem_triggered"]],
        },
        "layer3_status": layer3_status,
        "accuracy_stats": accuracy_stats,
        "fp32_vs_int8_same_hardware": fp32_vs_int8,
        "total_eval_ms": round(elapsed_ms, 2),
        "files": rows,
    }


def print_summary_table(rows: list[dict[str, Any]], suite_meta: dict[str, Any] | None = None) -> None:
    headers = ("Filename", "Mode", "Act/Sil", "Avg Risk", "Tandem", "Predicted", "Avg Lat (ms)")
    col_widths = [
        max(len(headers[0]), max(len(r["filename"]) for r in rows)),
        max(len(headers[1]), max(len(r["mode"]) for r in rows)),
        max(len(headers[2]), 9),
        max(len(headers[3]), 8),
        max(len(headers[4]), 7),
        max(len(headers[5]), 11),
        max(len(headers[6]), 12),
    ]

    fmt = (
        f"{{:<{col_widths[0]}}}  "
        f"{{:<{col_widths[1]}}}  "
        f"{{:>{col_widths[2]}}}  "
        f"{{:>{col_widths[3]}}}  "
        f"{{:<{col_widths[4]}}}  "
        f"{{:<{col_widths[5]}}}  "
        f"{{:>{col_widths[6]}}}"
    )
    sep = "-" * (sum(col_widths) + 12)

    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        act_sil = f"{r['active_windows']}/{r['silence_gated_windows']}"
        tandem = "YES" if r["tandem_triggered"] else "no"
        print(
            fmt.format(
                r["filename"],
                r["mode"],
                act_sil,
                f"{r['avg_risk']:.4f}",
                tandem,
                r["predicted_label"],
                f"{r['avg_latency_ms']:.2f}",
            )
        )

    if suite_meta:
        hw = suite_meta["hardware_spec"]
        l3 = suite_meta["layer3_status"]
        sg = suite_meta["silence_gate_summary"]
        tg = suite_meta["tandem_gate_summary"]
        print(f"\n[Provenance] git_sha={suite_meta['git_sha']} | seed={suite_meta['seed']} | same_hardware={suite_meta['same_hardware_controlled']}")
        print(f"[Hardware]   {hw['os']} {hw['machine']} | CPUs={hw['logical_cpus']} (threads={hw['configured_threads']}) | Python={hw['python_version']} | ORT={hw['onnxruntime_version']}")
        print(f"[Gates]      RMS silence>={suite_meta['rms_silence_threshold']} (active={sg['active_windows']}, gated={sg['silence_gated_windows']}) | Tandem triggers={tg['triggers']}")
        print(f"[Layer 3]    mode={l3['mode']} (fallback_active={l3['fallback_active']})")
        if suite_meta.get("accuracy_stats"):
            acc = suite_meta["accuracy_stats"]
            w = acc["wilson_95_ci"]
            cp = acc["clopper_pearson_95_ci"]
            print(f"[Accuracy]   {acc['correct']}/{acc['n_labeled']} ({w['rate']:.3f}) | Wilson 95% CI [{w['low']:.3f}, {w['high']:.3f}] | Clopper-Pearson [{cp['low']:.3f}, {cp['high']:.3f}]")
        if suite_meta.get("fp32_vs_int8_same_hardware"):
            cmp_ = suite_meta["fp32_vs_int8_same_hardware"]
            mc = cmp_["mcnemar_test"]
            print(f"[FP32/INT8]  agreement={cmp_['agreement_rate']:.3f} | max_diff={cmp_['max_avg_risk_diff']:.4f} | McNemar p={mc['exact_p_value']:.4f} | INT8={cmp_['int8_avg_latency_ms']:.2f}ms vs FP32={cmp_['fp32_avg_latency_ms']:.2f}ms")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VERITAS detector on a directory of audio files")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "samples",
        help="Directory containing audio test clips (default: samples/)",
    )
    parser.add_argument(
        "--telephony",
        action="store_true",
        help="Apply 300-3400 Hz narrowband telephony filtering during evaluation",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-fp32-compare", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suite = evaluate_suite(
        args.input_dir,
        telephony=args.telephony,
        threshold=args.threshold,
        compare_fp32=not args.no_fp32_compare,
        seed=args.seed,
        num_threads=args.threads,
    )
    print_summary_table(suite["files"], suite_meta=suite)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(suite, indent=2), encoding="utf-8")
        print(f"\nSaved evaluation report to {args.json_out}")


if __name__ == "__main__":
    main()
