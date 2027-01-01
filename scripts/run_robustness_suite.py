"""CLI orchestrator for VERITAS Stage 1 cross-domain robustness & same-hardware evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.evaluate_samples import evaluate_suite, print_summary_table
from ml.stress_pipeline import build_disjoint_splits, validate_disjoint_splits
from ml.stress_test import DEFAULT_REPORT_PATH, print_stress_table, run_stress_suite


def run_disjoint_split_check(seed: int = 42) -> dict[str, Any]:
    """Run a synthetic speaker-disjoint & codec-disjoint split leakage sanity verification."""
    synthetic_catalog = []
    for spk_idx in range(12):
        spk = f"spk_{spk_idx:02d}"
        codec = "opus_16k" if spk_idx >= 9 else ("mp3_64k" if spk_idx % 2 == 0 else "pcm")
        for utt in range(2):
            synthetic_catalog.append(
                {
                    "clip_id": f"{spk}_u{utt}",
                    "speaker_id": spk,
                    "group_id": spk,
                    "codec": codec,
                    "label": "genuine" if (spk_idx + utt) % 2 == 0 else "synthetic_spoof",
                }
            )
    splits = build_disjoint_splits(synthetic_catalog, test_codecs={"opus_16k"}, seed=seed)
    return validate_disjoint_splits(splits, require_codec_disjoint=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run VERITAS Stage 1 robustness, split check, and same-hardware eval")
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "samples")
    parser.add_argument("--eval-out", type=Path, default=PROJECT_ROOT / "ml" / "artifacts" / "eval_same_hardware.json")
    parser.add_argument("--stress-out", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-ffmpeg", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_check = run_disjoint_split_check(seed=args.seed)
    print(f"[Disjoint Split Check] speaker_disjoint={split_check['speaker_disjoint']} | codec_disjoint={split_check['codec_disjoint']}")

    eval_report = evaluate_suite(
        args.input_dir,
        seed=args.seed,
        num_threads=args.threads,
        compare_fp32=True,
    )
    eval_report["disjoint_split_verification"] = split_check
    args.eval_out.parent.mkdir(parents=True, exist_ok=True)
    args.eval_out.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
    print_summary_table(eval_report["files"], suite_meta=eval_report)

    stress_report = run_stress_suite(
        args.input_dir,
        report_path=args.stress_out,
        seed=args.seed,
        include_extended=True,
        use_ffmpeg=not args.no_ffmpeg,
        compare_fp32_int8=True,
        num_threads=args.threads,
    )
    print_stress_table(stress_report)


if __name__ == "__main__":
    main()
