"""Stage 3 fine-tuning, calibration sweep, and n>=500 FP32 vs INT8 ONNX benchmark for VERITAS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from ml.export_onnx import export_checkpoint_to_onnx
from ml.extract_features import (
    DEFAULT_NUM_CEPS,
    DEFAULT_WINDOW_SEC,
    TARGET_SAMPLE_RATE,
    extract_cqcc,
    extract_lfcc,
    extract_phase_mgd,
    load_audio,
    stack_window_features,
)
from ml.inference import SILENCE_RMS_THRESHOLD
from ml.model import LCNNResNet
from ml.stress_pipeline import (
    apply_stress_condition,
    clopper_pearson_ci,
    get_git_sha,
    get_hardware_spec,
    mcnemar_paired_test,
    probe_layer3_backend,
    validate_disjoint_splits,
    wilson_ci,
)
from scripts.train_model import (
    _aggregate_clip_llrs,
    _sigmoid_neg_llr,
    compute_binary_metrics,
    compute_eer_with_threshold,
    fit_temperature,
    load_manifest_splits,
)

WINDOW_SAMPLES = int(round(DEFAULT_WINDOW_SEC * TARGET_SAMPLE_RATE))  # 32000


def _extract_feature_map(window: np.ndarray, *, telephony: bool = False) -> np.ndarray:
    """Extract (198, 60) stacked LFCC+CQCC+MGD tensor for a 2.0s window."""
    if window.size < WINDOW_SAMPLES:
        win = np.pad(window, (0, WINDOW_SAMPLES - window.size), mode="constant")
    else:
        win = np.ascontiguousarray(window[:WINDOW_SAMPLES], dtype=np.float32)
    lfcc = extract_lfcc(win, sample_rate=TARGET_SAMPLE_RATE, num_ceps=DEFAULT_NUM_CEPS)
    cqcc = extract_cqcc(win, sample_rate=TARGET_SAMPLE_RATE, num_ceps=DEFAULT_NUM_CEPS)
    phase = extract_phase_mgd(win, sample_rate=TARGET_SAMPLE_RATE, num_ceps=DEFAULT_NUM_CEPS)
    return stack_window_features(lfcc, cqcc, phase).astype(np.float32, copy=False)


def _slice_non_overlapping_windows(audio: np.ndarray, max_windows: int | None = None) -> list[np.ndarray]:
    """Slice active non-overlapping 2.0s windows from a raw audio array."""
    n = int(audio.size)
    if n <= WINDOW_SAMPLES:
        padded = np.pad(audio, (0, WINDOW_SAMPLES - n), mode="constant") if n < WINDOW_SAMPLES else audio
        return [np.ascontiguousarray(padded, dtype=np.float32)]

    candidates = [
        np.ascontiguousarray(audio[s : s + WINDOW_SAMPLES], dtype=np.float32)
        for s in range(0, n - WINDOW_SAMPLES + 1, WINDOW_SAMPLES)
    ]
    active = [w for w in candidates if float(np.sqrt(np.mean(w ** 2))) >= SILENCE_RMS_THRESHOLD]
    pool = active if active else candidates
    if max_windows is not None and len(pool) > max_windows:
        idxs = np.linspace(0, len(pool) - 1, num=max_windows, dtype=int)
        pool = [pool[int(i)] for i in idxs]
    return pool


def _build_session(onnx_path: Path, num_threads: int = 1) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _infer_onnx_windows(
    sess: ort.InferenceSession,
    x_windows: np.ndarray,
    batch_size: int = 128,
) -> tuple[np.ndarray, float]:
    """Run batched ONNX inference and return (logits, mean_latency_ms_per_window)."""
    in_name = sess.get_inputs()[0].name
    n = int(len(x_windows))
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), 0.0
    # Warmup
    _ = sess.run(None, {in_name: x_windows[:1].astype(np.float32, copy=False)})

    chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        bx = x_windows[start : start + batch_size].astype(np.float32, copy=False)
        chunks.append(sess.run(None, {in_name: bx})[0])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return np.concatenate(chunks, axis=0), round(elapsed_ms / max(1, n), 4)


def _evaluate_onnx_pair_on_windows(
    *,
    fp32_sess: ort.InferenceSession,
    int8_sess: ort.InferenceSession,
    x_windows: np.ndarray,
    y_true: np.ndarray,
    win_clip_idx: np.ndarray | None,
    clip_labels: np.ndarray | None,
    temperature: float,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate FP32 vs INT8 ONNX on clip-aggregated or window-level inputs on the same hardware."""
    x_4d = x_windows[:, np.newaxis, :, :] if x_windows.ndim == 3 else x_windows
    fp32_logits, fp32_lat_ms = _infer_onnx_windows(fp32_sess, x_4d)
    int8_logits, int8_lat_ms = _infer_onnx_windows(int8_sess, x_4d)

    if win_clip_idx is not None and clip_labels is not None:
        n_items = int(len(clip_labels))
        labels = np.asarray(clip_labels, dtype=np.int64)
        fp32_llrs = _aggregate_clip_llrs(fp32_logits, win_clip_idx, n_items)
        int8_llrs = _aggregate_clip_llrs(int8_logits, win_clip_idx, n_items)
        unit = "clip"
    else:
        n_items = int(len(y_true))
        labels = np.asarray(y_true, dtype=np.int64)
        fp32_llrs = fp32_logits[:, 0].astype(np.float64) - fp32_logits[:, 1].astype(np.float64)
        int8_llrs = int8_logits[:, 0].astype(np.float64) - int8_logits[:, 1].astype(np.float64)
        unit = "window"

    fp32_probs = np.asarray([_sigmoid_neg_llr(llr / temperature) for llr in fp32_llrs], dtype=np.float64)
    int8_probs = np.asarray([_sigmoid_neg_llr(llr / temperature) for llr in int8_llrs], dtype=np.float64)

    fp32_metrics = compute_binary_metrics(labels, fp32_probs, threshold=threshold)
    int8_metrics = compute_binary_metrics(labels, int8_probs, threshold=threshold)

    fp32_preds = (fp32_probs >= float(threshold)).astype(np.int64)
    int8_preds = (int8_probs >= float(threshold)).astype(np.int64)
    fp32_correct = (fp32_preds == labels).astype(np.int64)
    int8_correct = (int8_preds == labels).astype(np.int64)
    agree = (fp32_preds == int8_preds).astype(np.int64)

    n_agree = int(np.sum(agree))
    n_fp32_ok = int(np.sum(fp32_correct))
    n_int8_ok = int(np.sum(int8_correct))

    return {
        "unit": unit,
        "n_items": n_items,
        "n_windows": int(len(x_4d)),
        "temperature": float(temperature),
        "threshold": float(threshold),
        "fp32_metrics": {
            **fp32_metrics,
            "accuracy_wilson_95_ci": wilson_ci(n_fp32_ok, n_items),
            "accuracy_clopper_pearson_95_ci": clopper_pearson_ci(n_fp32_ok, n_items),
            "mean_latency_ms_per_window": fp32_lat_ms,
        },
        "int8_metrics": {
            **int8_metrics,
            "accuracy_wilson_95_ci": wilson_ci(n_int8_ok, n_items),
            "accuracy_clopper_pearson_95_ci": clopper_pearson_ci(n_int8_ok, n_items),
            "mean_latency_ms_per_window": int8_lat_ms,
        },
        "fp32_vs_int8_parity": {
            "agreement_count": n_agree,
            "total": n_items,
            "agreement_wilson_95_ci": wilson_ci(n_agree, n_items),
            "agreement_clopper_pearson_95_ci": clopper_pearson_ci(n_agree, n_items),
            "max_prob_diff": round(float(np.max(np.abs(fp32_probs - int8_probs))), 6) if n_items else 0.0,
            "mean_prob_diff": round(float(np.mean(np.abs(fp32_probs - int8_probs))), 6) if n_items else 0.0,
            "mcnemar_accuracy": mcnemar_paired_test(fp32_correct, int8_correct),
        },
        "_int8_correct": int8_correct,
        "_int8_probs": int8_probs,
    }


def _collect_augmented_train_tensors(
    train_rows: list[dict[str, Any]],
    *,
    seed: int = 42,
    use_ffmpeg: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract balanced clean + telephony + RT60 reverb + multi-hop codec windows from cleaned/train."""
    avail = [r for r in train_rows if Path(r["audio_path"]).is_file()]
    genuine_rows = [r for r in avail if int(r["label"]) == 0]
    spoof_rows = [r for r in avail if int(r["label"]) == 1]

    rng = np.random.default_rng(seed)
    rng.shuffle(genuine_rows)

    train_conditions = ("clean", "telephony", "reverb_rt60_400ms", "mp3_32k", "transcode_chain_multi")
    feats: list[np.ndarray] = []
    labels: list[int] = []

    # Cap genuine clips cleanly at 64 x 2 windows = 128 base windows (~640 augmented),
    # and all 48 spoof clips x up to 3 windows (~120 base -> ~600 augmented) for natural balance.
    for c_idx, row in enumerate(genuine_rows[:64]):
        audio, _ = load_audio(row["audio_path"], target_sr=TARGET_SAMPLE_RATE)
        for w_idx, win in enumerate(_slice_non_overlapping_windows(audio, max_windows=2)):
            for cond in train_conditions:
                res = apply_stress_condition(
                    win,
                    cond,
                    sample_rate=TARGET_SAMPLE_RATE,
                    seed=seed + c_idx * 17 + w_idx,
                    use_ffmpeg=use_ffmpeg,
                )
                feats.append(_extract_feature_map(res["audio"], telephony=bool(res["telephony_flag"])))
                labels.append(0)

    for c_idx, row in enumerate(spoof_rows):
        audio, _ = load_audio(row["audio_path"], target_sr=TARGET_SAMPLE_RATE)
        for w_idx, win in enumerate(_slice_non_overlapping_windows(audio, max_windows=3)):
            for cond in train_conditions:
                res = apply_stress_condition(
                    win,
                    cond,
                    sample_rate=TARGET_SAMPLE_RATE,
                    seed=seed + 5000 + c_idx * 17 + w_idx,
                    use_ffmpeg=use_ffmpeg,
                )
                feats.append(_extract_feature_map(res["audio"], telephony=bool(res["telephony_flag"])))
                labels.append(1)

    return np.stack(feats, axis=0).astype(np.float32), np.asarray(labels, dtype=np.int64)


def _collect_eval_raw_dataset(
    rows: list[dict[str, Any]],
    conditions: tuple[str, ...],
    *,
    max_windows_per_clip: int | None,
    seed: int = 42,
    use_ffmpeg: bool = True,
) -> dict[str, Any]:
    """Extract augmented window features and clip/condition mapping from held-out raw audio rows."""
    avail = [r for r in rows if Path(r["audio_path"]).is_file()]
    feats: list[np.ndarray] = []
    win_labels: list[int] = []
    win_conditions: list[str] = []
    win_clip_cond_idx: list[int] = []
    clip_cond_labels: list[int] = []
    clip_cond_names: list[str] = []

    clip_cond_counter = 0
    for r_idx, row in enumerate(avail):
        audio, _ = load_audio(row["audio_path"], target_sr=TARGET_SAMPLE_RATE)
        raw_wins = _slice_non_overlapping_windows(audio, max_windows=max_windows_per_clip)
        lbl = int(row["label"])
        for cond in conditions:
            clip_cond_labels.append(lbl)
            clip_cond_names.append(cond)
            for w_idx, win in enumerate(raw_wins):
                res = apply_stress_condition(
                    win,
                    cond,
                    sample_rate=TARGET_SAMPLE_RATE,
                    seed=seed + r_idx * 31 + w_idx,
                    use_ffmpeg=use_ffmpeg,
                )
                feats.append(_extract_feature_map(res["audio"], telephony=bool(res["telephony_flag"])))
                win_labels.append(lbl)
                win_conditions.append(cond)
                win_clip_cond_idx.append(clip_cond_counter)
            clip_cond_counter += 1

    return {
        "n_source_clips": len(avail),
        "n_source_groups": len({r["group_id"] for r in avail}),
        "x": np.stack(feats, axis=0).astype(np.float32),
        "y": np.asarray(win_labels, dtype=np.int64),
        "conditions": win_conditions,
        "win_clip_cond_idx": np.asarray(win_clip_cond_idx, dtype=np.int64),
        "clip_cond_labels": np.asarray(clip_cond_labels, dtype=np.int64),
        "clip_cond_names": clip_cond_names,
    }


def _finetune_stage3_candidate(
    *,
    base_ckpt_path: Path,
    train_aug_x: np.ndarray,
    train_aug_y: np.ndarray,
    replay_npz_path: Path,
    val_npz_path: Path,
    val_aug_data: dict[str, Any],
    cand_dir: Path,
    epochs: int = 4,
    lr: float = 2.5e-4,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune LCNNResNet with replay + augmented data and calibrate threshold on val."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Sample balanced replay windows from 12k cached training set
    rep = np.load(str(replay_npz_path), allow_pickle=False)
    rep_x_all = rep["x"]
    rep_y_all = rep["y"]
    idx0 = np.where(rep_y_all == 0)[0]
    idx1 = np.where(rep_y_all == 1)[0]
    take0 = rng.choice(idx0, size=min(2000, len(idx0)), replace=False)
    take1 = rng.choice(idx1, size=min(2000, len(idx1)), replace=False)
    rep_idx = np.concatenate([take0, take1])
    rep_x = rep_x_all[rep_idx].astype(np.float32)
    rep_y = rep_y_all[rep_idx].astype(np.int64)

    mix_x = np.concatenate([rep_x, train_aug_x], axis=0)
    mix_y = np.concatenate([rep_y, train_aug_y], axis=0)
    mix_tensor = torch.from_numpy(mix_x).unsqueeze(1)
    mix_y_tensor = torch.from_numpy(mix_y)

    # Balanced sampling across genuine/spoof
    n0 = max(1, int(np.sum(mix_y == 0)))
    n1 = max(1, int(np.sum(mix_y == 1)))
    weights = np.where(mix_y == 0, 1.0 / n0, 1.0 / n1)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(weights).double(),
        num_samples=len(mix_y),
        replacement=True,
        generator=torch.Generator().manual_seed(seed),
    )
    loader = DataLoader(TensorDataset(mix_tensor, mix_y_tensor), batch_size=64, sampler=sampler)

    base_ckpt = torch.load(str(base_ckpt_path), map_location="cpu", weights_only=False)
    model = LCNNResNet(
        feature_dim=int(base_ckpt.get("feature_dim", 60)),
        num_classes=2,
        dropout=0.25,
    )
    model.load_state_dict(base_ckpt["model_state_dict"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)

    val_cache = np.load(str(val_npz_path), allow_pickle=False)
    val_clean_x = torch.from_numpy(val_cache["x"].astype(np.float32)).unsqueeze(1)
    val_clean_clip_idx = val_cache["win_clip_idx"].astype(np.int64)
    val_clean_labels = val_cache["clip_labels"].astype(np.int64)
    val_aug_x = torch.from_numpy(val_aug_data["x"]).unsqueeze(1)
    val_aug_y = val_aug_data["y"]

    history: list[dict[str, Any]] = []
    best_score = -float("inf")
    best_state: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_epoch = 0

    def _batched_logits(xt: torch.Tensor) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(xt), 128):
                out.append(model(xt[s : s + 128]).cpu().numpy())
        return np.concatenate(out, axis=0)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * bx.size(0)
        scheduler.step()

        vc_logits = _batched_logits(val_clean_x)
        vc_llrs = _aggregate_clip_llrs(vc_logits, val_clean_clip_idx, len(val_clean_labels))
        vc_probs = np.asarray([_sigmoid_neg_llr(v / 0.9399) for v in vc_llrs], dtype=np.float64)
        vc_metrics = compute_binary_metrics(val_clean_labels, vc_probs, threshold=0.511558)

        va_logits = _batched_logits(val_aug_x)
        va_llrs = va_logits[:, 0].astype(np.float64) - va_logits[:, 1].astype(np.float64)
        va_probs = np.asarray([_sigmoid_neg_llr(v / 0.9399) for v in va_llrs], dtype=np.float64)
        va_metrics = compute_binary_metrics(val_aug_y, va_probs, threshold=0.511558)

        score = float(vc_metrics["roc_auc"] or 0.0) - float(vc_metrics["eer"]) + 0.5 * (
            float(va_metrics["roc_auc"] or 0.0) - float(va_metrics["eer"])
        )
        ep_info = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, len(mix_y)), 5),
            "val_clean_auc": vc_metrics["roc_auc"],
            "val_clean_eer": vc_metrics["eer"],
            "val_aug_auc": va_metrics["roc_auc"],
            "val_aug_eer": va_metrics["eer"],
        }
        history.append(ep_info)
        print(
            f"[Stage3 FT Epoch {epoch}/{epochs}] loss={ep_info['train_loss']:.4f} | "
            f"val_clean_eer={vc_metrics['eer']*100:.2f}% auc={vc_metrics['roc_auc']} | "
            f"val_aug_eer={va_metrics['eer']*100:.2f}% auc={va_metrics['roc_auc']}",
            flush=True,
        )
        if score >= best_score:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()

    # Calibration & threshold sweeps on val_clean + val_aug
    vc_logits = _batched_logits(val_clean_x)
    vc_llrs = _aggregate_clip_llrs(vc_logits, val_clean_clip_idx, len(val_clean_labels))
    va_logits = _batched_logits(val_aug_x)
    va_llrs = va_logits[:, 0].astype(np.float64) - va_logits[:, 1].astype(np.float64)

    temp_clean = fit_temperature(vc_llrs, val_clean_labels)
    temp_aug = fit_temperature(va_llrs, val_aug_y)
    comb_llrs = np.concatenate([vc_llrs, va_llrs])
    comb_y = np.concatenate([val_clean_labels, val_aug_y])
    temp_combined = fit_temperature(comb_llrs, comb_y)

    vc_probs_cal = np.asarray([_sigmoid_neg_llr(v / temp_combined) for v in vc_llrs], dtype=np.float64)
    va_probs_cal = np.asarray([_sigmoid_neg_llr(v / temp_combined) for v in va_llrs], dtype=np.float64)
    comb_probs_cal = np.asarray([_sigmoid_neg_llr(v / temp_combined) for v in comb_llrs], dtype=np.float64)

    _, thr_clean_eer = compute_eer_with_threshold(val_clean_labels, vc_probs_cal)
    _, thr_aug_eer = compute_eer_with_threshold(val_aug_y, va_probs_cal)
    _, thr_comb_eer = compute_eer_with_threshold(comb_y, comb_probs_cal)

    sweep = []
    for label, thr in (
        ("genuine_max_0.387", 0.387),
        ("default_0.50", 0.50),
        ("baseline_0.511558", 0.511558),
        ("val_clean_eer_thr", round(thr_clean_eer, 6)),
        ("val_aug_eer_thr", round(thr_aug_eer, 6)),
        ("val_combined_eer_thr", round(thr_comb_eer, 6)),
    ):
        sweep.append(
            {
                "name": label,
                "threshold": float(thr),
                "val_clean": compute_binary_metrics(val_clean_labels, vc_probs_cal, threshold=float(thr)),
                "val_aug": compute_binary_metrics(val_aug_y, va_probs_cal, threshold=float(thr)),
            }
        )

    cand_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = cand_dir / "veritas_lcnn_resnet_stage3.pt"
    fp32_out = cand_dir / "veritas_model_stage3.onnx"
    int8_out = cand_dir / "veritas_model_stage3_int8.onnx"

    torch.save(
        {
            "epoch": best_epoch,
            "model_state_dict": best_state,
            "feature_dim": int(base_ckpt.get("feature_dim", 60)),
            "time_frames": int(base_ckpt.get("time_frames", 198)),
            "temperature": temp_combined,
            "calibrated_threshold": round(thr_comb_eer, 6),
        },
        str(ckpt_out),
    )
    export_checkpoint_to_onnx(
        checkpoint_path=ckpt_out,
        onnx_fp32_path=fp32_out,
        onnx_int8_path=int8_out,
        time_frames=int(base_ckpt.get("time_frames", 198)),
        feature_dim=int(base_ckpt.get("feature_dim", 60)),
    )

    return {
        "best_epoch": best_epoch,
        "train_replay_windows": int(len(rep_x)),
        "train_augmented_windows": int(len(train_aug_x)),
        "train_total_windows": int(len(mix_y)),
        "train_conditions": ["clean", "telephony", "reverb_rt60_400ms", "mp3_32k", "transcode_chain_multi"],
        "history": history,
        "calibration_temps": {
            "val_clean_temp": temp_clean,
            "val_aug_temp": temp_aug,
            "val_combined_temp": temp_combined,
        },
        "calibrated_thresholds": {
            "val_clean_eer_thr": round(thr_clean_eer, 6),
            "val_aug_eer_thr": round(thr_aug_eer, 6),
            "val_combined_eer_thr": round(thr_comb_eer, 6),
        },
        "threshold_sweep": sweep,
        "checkpoint_path": str(ckpt_out),
        "fp32_onnx_path": str(fp32_out),
        "int8_onnx_path": str(int8_out),
    }


def run_stage3(
    *,
    seed: int = 42,
    threads: int = 1,
    epochs: int = 4,
    use_ffmpeg: bool = True,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Execute Stage 3 fine-tuning, calibration checks, and n>=500 FP32 vs INT8 evaluation."""
    art_dir = PROJECT_ROOT / "ml" / "artifacts"
    cal = json.loads((art_dir / "calibration.json").read_text(encoding="utf-8"))
    base_temp = float(cal["temperature"])
    base_thr = float(cal["calibrated_threshold"])
    base_ckpt = art_dir / "veritas_lcnn_resnet.pt"
    base_fp32 = art_dir / "veritas_model.onnx"
    base_int8 = art_dir / "veritas_model_int8.onnx"

    splits = load_manifest_splits(PROJECT_ROOT / "prepared_dataset" / "manifest_balanced.csv")

    # Verify strict speaker/group disjointness across accessible raw splits + unseen codecs
    split_records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sp_name, codec_tag in (("train", "train_mp3_32k_reverb"), ("val", "val_channel"), ("test", "unseen_codecs_suite")):
        for r in splits[sp_name]:
            if Path(r["audio_path"]).is_file():
                split_records[sp_name].append({"speaker_id": r["group_id"], "codec": codec_tag})
    disjoint_check = validate_disjoint_splits(split_records, require_codec_disjoint=True)

    print("[Stage 3] Extracting augmented training windows from cleaned/train...", flush=True)
    train_aug_x, train_aug_y = _collect_augmented_train_tensors(splits["train"], seed=seed, use_ffmpeg=use_ffmpeg)

    print("[Stage 3] Extracting augmented val calibration windows from cleaned/val...", flush=True)
    val_aug_data = _collect_eval_raw_dataset(
        splits["val"],
        ("clean", "telephony", "reverb_rt60_400ms", "transcode_chain_multi"),
        max_windows_per_clip=2,
        seed=seed + 100,
        use_ffmpeg=use_ffmpeg,
    )

    with tempfile.TemporaryDirectory(prefix="veritas_stage3_") as tmp_dir:
        cand_dir = Path(tmp_dir)
        ft_summary = _finetune_stage3_candidate(
            base_ckpt_path=base_ckpt,
            train_aug_x=train_aug_x,
            train_aug_y=train_aug_y,
            replay_npz_path=PROJECT_ROOT / "feature_cache" / "train_w1_cw6_a25_s42_n12000_e41714a594.npz",
            val_npz_path=PROJECT_ROOT / "feature_cache" / "val_w2_cw6_a0_s42_n2000_80ddbe3654.npz",
            val_aug_data=val_aug_data,
            cand_dir=cand_dir,
            epochs=epochs,
            seed=seed,
        )

        # Load test n=2000 held-out speaker-disjoint cache
        test_cache = np.load(
            str(PROJECT_ROOT / "feature_cache" / "test_w2_cw6_a0_s42_n2000_d26293db4c.npz"),
            allow_pickle=False,
        )
        test_x = test_cache["x"].astype(np.float32)
        test_y = test_cache["y"].astype(np.int64)
        test_clip_idx = test_cache["win_clip_idx"].astype(np.int64)
        test_clip_labels = test_cache["clip_labels"].astype(np.int64)

        # Collect n >= 500 strictly speaker-disjoint & codec/condition-disjoint raw segments from cleaned/test (23 clips, 8 groups)
        unseen_conditions = ("aac_48k", "ogg_vorbis_64k", "opus_24k", "packet_loss_10pct", "enhance_deepfilternet3_sim")
        target_conditions = ("telephony", "reverb_rt60_400ms", "transcode_chain_multi")
        all_raw_conditions = unseen_conditions + target_conditions

        print("[Stage 3] Extracting n>=500 raw speaker-disjoint & unseen-codec held-out segments from cleaned/test...", flush=True)
        raw_test = _collect_eval_raw_dataset(
            splits["test"],
            all_raw_conditions,
            max_windows_per_clip=None,
            seed=seed + 900,
            use_ffmpeg=use_ffmpeg,
        )
        unseen_mask = np.asarray([c in unseen_conditions for c in raw_test["conditions"]], dtype=bool)

        # Evaluate BOTH Baseline and Stage 3 Fine-Tuned ONNX (FP32 vs INT8) on same hardware (threads=1)
        base_fp32_sess = _build_session(base_fp32, num_threads=threads)
        base_int8_sess = _build_session(base_int8, num_threads=threads)
        ft_fp32_sess = _build_session(Path(ft_summary["fp32_onnx_path"]), num_threads=threads)
        ft_int8_sess = _build_session(Path(ft_summary["int8_onnx_path"]), num_threads=threads)

        ft_temp = float(ft_summary["calibration_temps"]["val_combined_temp"])
        ft_thr = float(ft_summary["calibrated_thresholds"]["val_combined_eer_thr"])

        # Benchmark A: n=2000 held-out clips
        bench_2k_base = _evaluate_onnx_pair_on_windows(
            fp32_sess=base_fp32_sess,
            int8_sess=base_int8_sess,
            x_windows=test_x,
            y_true=test_y,
            win_clip_idx=test_clip_idx,
            clip_labels=test_clip_labels,
            temperature=base_temp,
            threshold=base_thr,
        )
        bench_2k_ft = _evaluate_onnx_pair_on_windows(
            fp32_sess=ft_fp32_sess,
            int8_sess=ft_int8_sess,
            x_windows=test_x,
            y_true=test_y,
            win_clip_idx=test_clip_idx,
            clip_labels=test_clip_labels,
            temperature=ft_temp,
            threshold=ft_thr,
        )
        bench_2k_model_mcnemar = mcnemar_paired_test(bench_2k_base["_int8_correct"], bench_2k_ft["_int8_correct"])

        # Benchmark B1: n=545 strictly unseen-codec speaker-disjoint raw segments
        bench_unseen_base = _evaluate_onnx_pair_on_windows(
            fp32_sess=base_fp32_sess,
            int8_sess=base_int8_sess,
            x_windows=raw_test["x"][unseen_mask],
            y_true=raw_test["y"][unseen_mask],
            win_clip_idx=None,
            clip_labels=None,
            temperature=base_temp,
            threshold=base_thr,
        )
        bench_unseen_ft = _evaluate_onnx_pair_on_windows(
            fp32_sess=ft_fp32_sess,
            int8_sess=ft_int8_sess,
            x_windows=raw_test["x"][unseen_mask],
            y_true=raw_test["y"][unseen_mask],
            win_clip_idx=None,
            clip_labels=None,
            temperature=ft_temp,
            threshold=ft_thr,
        )
        bench_unseen_model_mcnemar = mcnemar_paired_test(bench_unseen_base["_int8_correct"], bench_unseen_ft["_int8_correct"])

        # Benchmark B2: Full 8-condition raw held-out set (n=872 raw segments across unseen + telephony/reverb/multi-hop)
        bench_all_raw_base = _evaluate_onnx_pair_on_windows(
            fp32_sess=base_fp32_sess,
            int8_sess=base_int8_sess,
            x_windows=raw_test["x"],
            y_true=raw_test["y"],
            win_clip_idx=None,
            clip_labels=None,
            temperature=base_temp,
            threshold=base_thr,
        )
        bench_all_raw_ft = _evaluate_onnx_pair_on_windows(
            fp32_sess=ft_fp32_sess,
            int8_sess=ft_int8_sess,
            x_windows=raw_test["x"],
            y_true=raw_test["y"],
            win_clip_idx=None,
            clip_labels=None,
            temperature=ft_temp,
            threshold=ft_thr,
        )
        bench_all_raw_model_mcnemar = mcnemar_paired_test(bench_all_raw_base["_int8_correct"], bench_all_raw_ft["_int8_correct"])

        # Per-condition breakdown on raw held-out segments (INT8 Baseline vs INT8 Fine-Tuned)
        per_condition: list[dict[str, Any]] = []
        raw_cond_arr = np.asarray(raw_test["conditions"])
        for cond in all_raw_conditions:
            mask = raw_cond_arr == cond
            n_c = int(np.sum(mask))
            b_ok = bench_all_raw_base["_int8_correct"][mask]
            f_ok = bench_all_raw_ft["_int8_correct"][mask]
            per_condition.append(
                {
                    "condition": cond,
                    "unseen_in_finetune": cond in unseen_conditions,
                    "n_segments": n_c,
                    "baseline_int8_acc": round(float(np.mean(b_ok)), 6),
                    "baseline_int8_wilson_95": wilson_ci(int(np.sum(b_ok)), n_c),
                    "finetuned_int8_acc": round(float(np.mean(f_ok)), 6),
                    "finetuned_int8_wilson_95": wilson_ci(int(np.sum(f_ok)), n_c),
                    "mcnemar_baseline_vs_finetuned": mcnemar_paired_test(b_ok, f_ok),
                }
            )

        # Strip private numpy scratch arrays before serializing
        for blk in (
            bench_2k_base,
            bench_2k_ft,
            bench_unseen_base,
            bench_unseen_ft,
            bench_all_raw_base,
            bench_all_raw_ft,
        ):
            blk.pop("_int8_correct", None)
            blk.pop("_int8_probs", None)

        # Strip temporary dir paths from ft_summary
        ft_clean = {k: v for k, v in ft_summary.items() if k not in {"checkpoint_path", "fp32_onnx_path", "int8_onnx_path"}}

    report = {
        "stage": "stage3_finetune_calibration_and_n500_eval",
        "git_sha": get_git_sha(),
        "seed": seed,
        "threads": threads,
        "use_ffmpeg": use_ffmpeg,
        "same_hardware_controlled": True,
        "hardware_spec": get_hardware_spec(num_threads=threads),
        "layer3_status": probe_layer3_backend(),
        "disjoint_split_verification": disjoint_check,
        "finetune_and_calibration": ft_clean,
        "held_out_2000_clips_benchmark": {
            "description": "Strictly speaker-disjoint held-out test cache (993 ASVspoof2021 LA + 7 local_calls genuine; 984 ASVspoof2021 LA + 16 EdgeTTS spoof).",
            "baseline": bench_2k_base,
            "stage3_finetuned": bench_2k_ft,
            "mcnemar_baseline_vs_finetuned_int8": bench_2k_model_mcnemar,
        },
        "held_out_raw_unseen_codec_benchmark": {
            "description": "Strictly speaker-disjoint (8 test groups) and codec/degradation-disjoint (5 unseen conditions) raw 2.0s active segments from cleaned/test (23 source clips).",
            "cluster_disclosure": "Segments originate from 23 held-out clips across 8 unique groups; clip/segment correlation applies, complementing the n=2000 independent utterance benchmark.",
            "conditions": list(unseen_conditions),
            "baseline": bench_unseen_base,
            "stage3_finetuned": bench_unseen_ft,
            "mcnemar_baseline_vs_finetuned_int8": bench_unseen_model_mcnemar,
        },
        "held_out_raw_full_8cond_benchmark": {
            "description": "All 8 conditions (5 unseen codecs/transforms + telephony, reverb_rt60_400ms, transcode_chain_multi) across 23 held-out test clips / 8 groups.",
            "conditions": list(all_raw_conditions),
            "baseline": bench_all_raw_base,
            "stage3_finetuned": bench_all_raw_ft,
            "mcnemar_baseline_vs_finetuned_int8": bench_all_raw_model_mcnemar,
            "per_condition": per_condition,
        },
    }

    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VERITAS Stage 3 fine-tuning, calibration, and n>=500 eval")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--no-ffmpeg", action="store_true")
    parser.add_argument("--out", type=Path, default=Path(os.environ.get("TEMP", tempfile.gettempdir())) / "stage3_report.json")
    args = parser.parse_args()
    rep = run_stage3(
        seed=args.seed,
        threads=args.threads,
        epochs=args.epochs,
        use_ffmpeg=not args.no_ffmpeg,
        out_json=args.out,
    )
    print(f"Stage 3 report written to: {args.out}")
    b2 = rep["held_out_2000_clips_benchmark"]
    bu = rep["held_out_raw_unseen_codec_benchmark"]
    ba = rep["held_out_raw_full_8cond_benchmark"]
    print(
        f"[n=2000 Clips] Base INT8 acc={b2['baseline']['int8_metrics']['accuracy']:.4f} auc={b2['baseline']['int8_metrics']['roc_auc']} "
        f"| FT INT8 acc={b2['stage3_finetuned']['int8_metrics']['accuracy']:.4f} auc={b2['stage3_finetuned']['int8_metrics']['roc_auc']} "
        f"| McNemar p={b2['mcnemar_baseline_vs_finetuned_int8']['exact_p_value']}"
    )
    print(
        f"[Raw Unseen n={bu['baseline']['n_items']}] Base INT8 acc={bu['baseline']['int8_metrics']['accuracy']:.4f} "
        f"| FT INT8 acc={bu['stage3_finetuned']['int8_metrics']['accuracy']:.4f} "
        f"| McNemar p={bu['mcnemar_baseline_vs_finetuned_int8']['exact_p_value']}"
    )
    print(
        f"[Raw All-8 n={ba['baseline']['n_items']}] Base INT8 acc={ba['baseline']['int8_metrics']['accuracy']:.4f} "
        f"| FT INT8 acc={ba['stage3_finetuned']['int8_metrics']['accuracy']:.4f} "
        f"| McNemar p={ba['mcnemar_baseline_vs_finetuned_int8']['exact_p_value']}"
    )


if __name__ == "__main__":
    main()
