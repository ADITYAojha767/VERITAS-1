"""Cross-domain codec, channel, noise & enhancement stress-test runner for VERITAS.

Emits controlled same-hardware baselines, 95% Wilson & Clopper-Pearson confidence intervals,
paired McNemar significance tests (FP32 vs INT8 ONNX and clean vs attacked splits), and
explicit telemetry for Layer 3 ASR/fallback mode, RMS silence gate (0.008), and tandem gates.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from ml.evaluate_samples import _infer_clip_label, _run_llr_tandem_tracker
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
    CORE_CONDITION_NAMES,
    EXTENDED_CONDITION_NAMES,
    add_awgn,
    apply_stress_condition,
    clopper_pearson_ci,
    get_git_sha,
    get_hardware_spec,
    mcnemar_paired_test,
    probe_layer3_backend,
    wilson_ci,
)

DEFAULT_REPORT_PATH = PROJECT_ROOT / "ml" / "artifacts" / "stress_report.json"


def _add_awgn(audio: np.ndarray, snr_db: float, seed: int = 101) -> np.ndarray:
    """Backward-compatible alias to ml.stress_pipeline.add_awgn."""
    return add_awgn(audio, snr_db=snr_db, seed=seed)


def _evaluate_condition_on_clips(
    clips: list[tuple[str, np.ndarray, int]],
    condition_name: str,
    detector: VeritasDetector,
    *,
    threshold: float,
    seed: int,
    use_ffmpeg: bool,
) -> list[dict[str, Any]]:
    """Run one stress condition across prepared clips and return per-clip rows."""
    genuine_max = max(0.30, round(threshold - 0.125, 3))
    rows: list[dict[str, Any]] = []
    for rel_name, base_audio, sr in clips:
        tx = apply_stress_condition(
            base_audio,
            condition_name,
            sample_rate=sr,
            seed=seed,
            use_ffmpeg=use_ffmpeg,
        )
        audio = tx["audio"]
        telephony_flag = bool(tx["telephony_flag"])
        windows = slice_sliding_windows(
            audio,
            sample_rate=sr,
            window_sec=DEFAULT_WINDOW_SEC,
            hop_sec=DEFAULT_HOP_SEC,
        )
        prosody = ProsodyTracker(sample_rate=sr)
        l1_scores: list[float] = []
        l2_scores: list[float] = []
        combined_scores: list[float] = []
        latencies_ms: list[float] = []
        active_llrs: list[float] = []
        silence_gated = 0
        consecutive_high = 0
        ever_tandem = False
        tandem_peak_p = 0.0
        tandem_triggered = False
        trimmed_p = 0.0

        for win_audio, _s0, _s1 in windows:
            l1 = detector.predict_window(win_audio, sample_rate=sr, telephony=telephony_flag)
            latencies_ms.append(float(l1["inference_ms"]))
            if l1["is_silence"]:
                silence_gated += 1
                continue
            l2 = prosody.update(win_audio, sample_rate=sr)
            fused = float(np.clip(0.75 * l1["risk_score"] + 0.25 * l2["prosody_risk"], 0.0, 1.0))
            l1_scores.append(float(l1["risk_score"]))
            l2_scores.append(float(l2["prosody_risk"]))
            combined_scores.append(fused)
            trimmed_p, consecutive_high, ever_tandem, tandem_peak_p, tandem_triggered = _run_llr_tandem_tracker(
                float(l1["risk_score"]),
                float(l1["llr"]),
                active_llrs,
                consecutive_high,
                ever_tandem,
                tandem_peak_p,
                genuine_max=genuine_max,
                spoof_threshold=threshold,
            )

        avg_combined = float(np.mean(combined_scores)) if combined_scores else 0.0
        if not combined_scores:
            pred_label = "silence"
        elif tandem_triggered or avg_combined >= threshold:
            pred_label = "synthetic"
        else:
            pred_label = "genuine"

        rows.append(
            {
                "filename": rel_name,
                "condition": condition_name,
                "simulation_kind": tx.get("simulation_kind", "unknown"),
                "codec_backend": tx["codec_backend"],
                "telephony": telephony_flag,
                "snr_db": 15.0 if "noisy_15db" in condition_name else None,
                "windows": len(windows),
                "active_windows": len(combined_scores),
                "silence_gated_windows": silence_gated,
                "avg_acoustic_risk": round(float(np.mean(l1_scores)) if l1_scores else 0.0, 4),
                "avg_prosody_risk": round(float(np.mean(l2_scores)) if l2_scores else 0.0, 4),
                "avg_combined_risk": round(avg_combined, 4),
                "trimmed_p_spoof": round(trimmed_p, 4),
                "tandem_triggered": tandem_triggered,
                "tandem_peak_p": round(tandem_peak_p, 4),
                "predicted_label": pred_label,
                "avg_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 2),
                "backend": detector.backend,
            }
        )
    return rows


def run_stress_suite(
    input_dir: str | Path,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    threshold: float | None = None,
    *,
    seed: int = 101,
    include_extended: bool = True,
    conditions: Sequence[str] | None = None,
    use_ffmpeg: bool = True,
    compare_fp32_int8: bool = True,
    num_threads: int = 1,
    int8_model_path: str | Path = DEFAULT_INT8_MODEL,
    fp32_model_path: str | Path = DEFAULT_FP32_MODEL,
    calibration_path: str | Path | None = DEFAULT_CALIBRATION_PATH,
) -> dict[str, Any]:
    """Run controlled same-hardware robustness suite across codecs, channels, and enhancers."""
    root = Path(input_dir)
    exts = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)
    if not files:
        raise ValueError(f"No audio files found in {root}")

    hw_spec = get_hardware_spec(num_threads=num_threads)
    layer3_status = probe_layer3_backend()

    detector = VeritasDetector(
        int8_model_path=int8_model_path,
        fp32_model_path=fp32_model_path,
        calibration_path=calibration_path,
        threshold=threshold,
        num_threads=num_threads,
    )
    eff_threshold = float(threshold) if threshold is not None else detector.threshold

    clips: list[tuple[str, np.ndarray, int]] = []
    for path in files:
        audio, sr = load_audio(path, target_sr=TARGET_SAMPLE_RATE)
        clips.append((path.relative_to(root).as_posix(), audio, sr))

    if conditions is not None:
        cond_list = list(conditions)
    elif include_extended:
        cond_list = list(EXTENDED_CONDITION_NAMES)
    else:
        cond_list = list(CORE_CONDITION_NAMES)

    if "clean" not in cond_list:
        cond_list = ["clean"] + cond_list

    entries: list[dict[str, Any]] = []
    clean_by_file: dict[str, dict[str, Any]] = {}
    by_condition: dict[str, list[dict[str, Any]]] = {}

    for cond_name in cond_list:
        cond_rows = _evaluate_condition_on_clips(
            clips,
            cond_name,
            detector,
            threshold=eff_threshold,
            seed=seed,
            use_ffmpeg=use_ffmpeg,
        )
        by_condition[cond_name] = cond_rows
        if cond_name == "clean":
            clean_by_file = {r["filename"]: r for r in cond_rows}
        for row in cond_rows:
            base_clean = clean_by_file.get(row["filename"])
            clean_risk = float(base_clean["avg_combined_risk"]) if base_clean else float(row["avg_combined_risk"])
            row["delta_from_clean"] = round(float(row["avg_combined_risk"]) - clean_risk, 4)
            entries.append(row)

    # Clean vs attacked paired significance (McNemar) + 95% Wilson / Clopper-Pearson CIs
    clean_rows = by_condition["clean"]
    clean_preds = [1 if r["predicted_label"] == "synthetic" else 0 for r in clean_rows]
    inferred_y = [_infer_clip_label(r["filename"]) for r in clean_rows]
    y_true = [int(y) for y in inferred_y] if all(y is not None for y in inferred_y) else None

    condition_summaries: list[dict[str, Any]] = []
    for cond_name in cond_list:
        cond_rows = by_condition[cond_name]
        cond_preds = [1 if r["predicted_label"] == "synthetic" else 0 for r in cond_rows]
        retained = sum(int(a == b) for a, b in zip(clean_preds, cond_preds))
        summary_entry: dict[str, Any] = {
            "condition": cond_name,
            "simulation_kind": cond_rows[0].get("simulation_kind", "unknown") if cond_rows else "unknown",
            "codec_backend": cond_rows[0].get("codec_backend", "none") if cond_rows else "none",
            "n_clips": len(cond_rows),
            "mean_risk": round(float(np.mean([r["avg_combined_risk"] for r in cond_rows])), 4),
            "mean_delta_from_clean": round(float(np.mean([r["delta_from_clean"] for r in cond_rows])), 4),
            "active_windows": sum(r["active_windows"] for r in cond_rows),
            "silence_gated_windows": sum(r["silence_gated_windows"] for r in cond_rows),
            "tandem_triggers": sum(1 for r in cond_rows if r["tandem_triggered"]),
            "label_retention_vs_clean": {
                "retained": retained,
                "total": len(cond_rows),
                "wilson_95_ci": wilson_ci(retained, len(cond_rows), 0.95),
                "clopper_pearson_95_ci": clopper_pearson_ci(retained, len(cond_rows), 0.95),
            },
            "mcnemar_vs_clean": mcnemar_paired_test(clean_preds, cond_preds, y_true=y_true),
            "mean_latency_ms": round(float(np.mean([r["avg_latency_ms"] for r in cond_rows])), 2),
        }
        if y_true is not None:
            ok = sum(int(p == y) for p, y in zip(cond_preds, y_true))
            summary_entry["accuracy_wilson_95_ci"] = wilson_ci(ok, len(y_true), 0.95)
            summary_entry["accuracy_clopper_pearson_95_ci"] = clopper_pearson_ci(ok, len(y_true), 0.95)
        condition_summaries.append(summary_entry)

    # Controlled same-hardware FP32 vs INT8 ONNX parity on core conditions
    fp32_vs_int8: dict[str, Any] | None = None
    fp32_path = Path(fp32_model_path)
    int8_path = Path(int8_model_path)
    if compare_fp32_int8 and fp32_path.is_file() and int8_path.is_file():
        fp32_det = VeritasDetector(
            int8_model_path=fp32_path,
            fp32_model_path=fp32_path,
            calibration_path=calibration_path,
            threshold=threshold,
            num_threads=num_threads,
        )
        fp32_det.backend = "onnx_fp32"

        parity_conditions = [c for c in ("clean", "telephony") if c in by_condition] or ["clean"]
        int8_pair_rows: list[dict[str, Any]] = []
        fp32_pair_rows: list[dict[str, Any]] = []
        for pc in parity_conditions:
            int8_pair_rows.extend(by_condition[pc])
            fp32_pair_rows.extend(
                _evaluate_condition_on_clips(
                    clips,
                    pc,
                    fp32_det,
                    threshold=eff_threshold,
                    seed=seed,
                    use_ffmpeg=use_ffmpeg,
                )
            )
        p_int8 = [1 if r["predicted_label"] == "synthetic" else 0 for r in int8_pair_rows]
        p_fp32 = [1 if r["predicted_label"] == "synthetic" else 0 for r in fp32_pair_rows]
        pair_y = [_infer_clip_label(r["filename"]) for r in int8_pair_rows]
        valid_pair_y = [int(y) for y in pair_y] if all(y is not None for y in pair_y) else None
        agree = sum(int(a == b) for a, b in zip(p_fp32, p_int8))
        risk_diffs = [abs(float(a["avg_combined_risk"]) - float(b["avg_combined_risk"])) for a, b in zip(fp32_pair_rows, int8_pair_rows)]

        fp32_vs_int8 = {
            "same_hardware_controlled": True,
            "hardware_spec": hw_spec,
            "conditions_compared": parity_conditions,
            "n_pairs": len(int8_pair_rows),
            "agreement_wilson_95_ci": wilson_ci(agree, len(int8_pair_rows), 0.95),
            "agreement_clopper_pearson_95_ci": clopper_pearson_ci(agree, len(int8_pair_rows), 0.95),
            "max_combined_risk_diff": round(max(risk_diffs) if risk_diffs else 0.0, 6),
            "mcnemar_test": mcnemar_paired_test(p_fp32, p_int8, y_true=valid_pair_y),
            "fp32_mean_latency_ms": round(float(np.mean([r["avg_latency_ms"] for r in fp32_pair_rows])), 2),
            "int8_mean_latency_ms": round(float(np.mean([r["avg_latency_ms"] for r in int8_pair_rows])), 2),
        }

    try:
        portable_input = root.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        portable_input = root.name

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": get_git_sha(),
        "seed": int(seed),
        "same_hardware_controlled": True,
        "hardware_spec": hw_spec,
        "backend": detector.backend,
        "input_dir": portable_input,
        "threshold": eff_threshold,
        "temperature": detector.temperature,
        "rms_silence_threshold": detector.silence_rms_threshold,
        "silence_gate_summary": {
            "total_windows": sum(r["windows"] for r in entries),
            "active_windows": sum(r["active_windows"] for r in entries),
            "silence_gated_windows": sum(r["silence_gated_windows"] for r in entries),
        },
        "tandem_gate_summary": {
            "triggers": sum(1 for r in entries if r["tandem_triggered"]),
        },
        "layer3_status": layer3_status,
        "fp32_vs_int8_same_hardware": fp32_vs_int8,
        "condition_summaries": condition_summaries,
        "results": entries,
    }
    out_path = Path(report_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_stress_table(report: dict[str, Any]) -> None:
    rows = report["results"]
    hw = report["hardware_spec"]
    print(f"\n=== VERITAS Cross-Condition Stress Report (backend={report['backend']}, git={report['git_sha'][:8]}) ===")
    print(f"Hardware: {hw['os']} {hw['machine']} | CPUs={hw['logical_cpus']} (threads={hw['configured_threads']}) | same_hardware={report['same_hardware_controlled']}")
    print(f"Layer 3:  {report['layer3_status']['mode']} | RMS Gate >= {report['rms_silence_threshold']} (gated={report['silence_gate_summary']['silence_gated_windows']}) | Tandem triggers={report['tandem_gate_summary']['triggers']}")
    fmt = "{:<24}  {:<25}  {:>7}  {:>7}  {:>9}  {:>8}  {:<9}"
    print(fmt.format("Filename", "Condition", "Risk", "Delta", "Label", "Lat (ms)", "Tandem"))
    print("-" * 102)
    for r in rows:
        print(
            fmt.format(
                r["filename"],
                r["condition"],
                f"{r['avg_combined_risk']:.4f}",
                f"{r['delta_from_clean']:+.4f}",
                r["predicted_label"],
                f"{r['avg_latency_ms']:.2f}",
                "YES" if r["tandem_triggered"] else "no",
            )
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run cross-domain codec, channel & enhancement stress tests on VERITAS")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "samples")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--core-only", action="store_true", help="Run only clean/telephony/noisy core conditions")
    parser.add_argument("--no-ffmpeg", action="store_true", help="Use DSP codec simulation instead of ffmpeg subprocesses")
    parser.add_argument("--no-fp32-compare", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = run_stress_suite(
        args.input_dir,
        report_path=args.report,
        threshold=args.threshold,
        seed=args.seed,
        include_extended=not args.core_only,
        use_ffmpeg=not args.no_ffmpeg,
        compare_fp32_int8=not args.no_fp32_compare,
        num_threads=args.threads,
    )
    print_stress_table(report)
    print(f"\nSaved JSON report to {args.report}")


if __name__ == "__main__":
    main()
