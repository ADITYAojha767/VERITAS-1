<p align="center">
  <img src="docs/Gemini_Generated_Image_96a8583525f49e14.png" alt="VERITAS — Voice Examination & Real-time Integrity Tracking" width="100%">
</p>

# VERITAS — Voice Examination & Real-time Integrity Tracking for Audio Spoofing

**A CPU-first, multi-layer voice authenticity prototype for identifying synthetic speech and reducing the risk of voice-cloning and live-audio social-engineering attacks.**

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED)](https://onnxruntime.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?logo=render&logoColor=black)](https://veritas-ho2w.onrender.com)

## Executive Summary

Voice cloning and generated speech can be used to impersonate people in calls and streaming audio. VERITAS is a research and demonstration system for examining that risk through a lightweight acoustic classifier combined with prosody tracking and an interactive challenge-response layer. Its quantized ONNX model runs on CPU, reducing model footprint and inference cost for deployments where a GPU is not practical.

The design uses multiple signals rather than relying on one classifier alone. This is intended to make decisions more resilient to domain shift; it does not eliminate false positives or false negatives, especially on unfamiliar telephony codecs and recording conditions. The current repository provides a local web console, WebSocket streaming, audio-file scoring, and forensic session reporting. It is a prototype, not a carrier-side telephony interception product.

| Resource | Location |
| :--- | :--- |
| Repository | [github.com/ADITYAojha767/VERITAS-1](https://github.com/ADITYAojha767/VERITAS-1) |
| Live demo | [veritas-ho2w.onrender.com](https://veritas-ho2w.onrender.com) — Render free-tier instances may take approximately 30–60 seconds to wake from a cold start. |
| Forensic report view | [`/report`](https://veritas-ho2w.onrender.com/report) |
| Production model artifact | `ml/artifacts/veritas_model_int8.onnx` — 1,156.9 KB |

## Key Differentiators

- **CPU-first inference:** End-to-end processing is reported at approximately 86 ms per 2-second window on CPU, compared with approximately 650 ms per window for a 95M-parameter wav2vec2-base INT8 model on CPU. The model artifact is 1,156.9 KB. These figures describe the reported benchmark setup; hardware and workloads affect latency.
- **Quantized-model parity:** The checked-in evaluation report records 100% label agreement between FP32 and INT8 inference across 128 verified windows. This is prediction agreement on that verification set, not a guarantee of identical probabilities on all inputs.
- **Three-layer risk assessment:** Acoustic/phase classification, prosody tracking, and optional active challenge-response contribute complementary signals, with session aggregation and a high-confidence tandem gate. The gate looks for a single-window spoof probability at or above 0.88 or two consecutive windows at or above 0.78; longer streams also require corroboration.
- **Forensic outputs:** Session data supports structured JSON and PDF reporting (`POST /api/export-report-pdf`), with a web-based report view at `/report`.
- **Runtime security controls:** Upload validation, sandboxed file handling, rate limits, restrictive CORS, response security headers, and input sanitization are implemented in `backend/security.py` and `backend/app.py`.

## System Architecture

VERITAS resamples audio to 16 kHz and processes it in 2-second windows. Live streaming uses a 0.5-second hop; offline evaluation uses the feature extractor's 1-second default hop unless configured otherwise. Silent windows are gated before active-speech aggregation. Layer 3 challenge-response is an interactive verification step and is not required for every audio-scoring request.

```mermaid
flowchart LR
    A[Audio ingestion<br/>browser, upload, or WebSocket /ws/stream] --> B[16 kHz conversion<br/>2-second windows]
    B --> C[RMS silence gate<br/>threshold 0.008]
    C --> D[Layer 1: acoustic and phase scoring<br/>LFCC + CQCC + MGDCC<br/>INT8 ONNX + temperature calibration]
    D --> E[Layer 2: prosody tracker<br/>pitch, rate, energy, pauses]
    E --> F[Layer 3: active challenge-response<br/>spoken prompt verification]
    F --> G[Session aggregation<br/>trimmed-mean LLR + EMA<br/>three-tier verdict + tandem gate]
    G --> H[Web Console]
    G --> I[Forensic PDF Report]
```

In the backend's layer fusion, the configured weights are 0.65 for Layer 1, 0.15 for Layer 2, and 0.20 for Layer 3 when challenge risk is present. Without a challenge result, the acoustic and prosody weights are normalized across the two available signals. Session-level streaming additionally applies trimmed-mean LLR aggregation, EMA smoothing, and tandem gating. Layer 2 tracks pitch (`F0`), syllable rate, energy variability, and pause regularity.

With the checked-in calibration, the three-tier score bands are `GENUINE` below `0.387`, `SUSPICIOUS` from `0.387` through the calibrated threshold `0.511558`, and `SYNTHETIC_SPOOF` above that threshold. The UI and CLI may display the calibrated threshold rounded to `0.512`.

## Benchmarks & Performance

### Reported Cross-Domain Evaluation

The following external comparison figures are reported in the project documentation. The model, dataset, and hardware differ by row; they should not be read as a controlled same-hardware comparison. The checked-in `ml/artifacts/evaluation_report.json` contains the VERITAS in-domain splits below, not these external evaluation results.

| Evaluation track | Dataset | Model | Model size | Hardware | ROC-AUC | EER | Accuracy | Reported latency |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| Cross-domain telephony | ASVspoof 2021 LA (200 clips) | VERITAS (INT8 ONNX) | 1,156.9 KB | CPU | 0.6020 | 40.50% | 51.00% | 85.9 ms / 2 s |
| Cross-domain telephony | ASVspoof 2021 LA (200 clips) | Wav2Vec2-V2 baseline | ~380 MB | T4 GPU | 0.8706 | 29.00% | 73.50% | 31.7 ms / 2 s* |
| Cross-domain studio | Deepfake Audio Detection (200 clips) | VaaniShield (INT8 ONNX) | ~95 MB | CPU | 0.5245 | 42.50% | 59.50% | 653.8 ms / 2 s |

The reported CPU comparison for a 95M-parameter wav2vec2-base INT8 model is approximately 650 ms per window—about 7.5 times slower than VERITAS—and approximately 80 times the storage/RAM. The Wav2Vec2-V2 table row reports T4 GPU latency, not CPU latency.

### In-Domain Split Metrics

Metrics below are from `ml/artifacts/evaluation_report.json`. The run used 12,000 training clips, 2,000 validation clips, and 2,000 held-out test clips. Each evaluation split contains 1,000 genuine and 1,000 synthetic-spoof clips.

| Evaluation split / mode | Threshold | Accuracy | FPR | FNR | EER | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (FP32, calibrated) | 0.5116 | 85.90% | 14.1% | 14.1% | 14.1% | 0.9431 |
| Validation (INT8 ONNX, calibrated) | 0.5116 | 85.95% | 13.9% | 14.2% | 14.0% | 0.9431 |
| Held-out test (default threshold) | 0.5000 | 88.30% | 9.3% | 14.1% | 11.9% | 0.9537 |
| Held-out test (validation-calibrated threshold) | 0.5116 | 88.15% | 9.1% | 14.6% | 11.9% | 0.9537 |

Calibration values in `ml/artifacts/calibration.json` are temperature `0.9399` and calibrated threshold `0.511558`. The model-only CPU benchmark in the evaluation report averages 4.02 ms per `(198, 60)` feature window over 25 runs; end-to-end timing also includes feature extraction. The report records 100% FP32/INT8 label agreement over 128 verified windows.

### Engineering Takeaways

1. **Small CPU footprint:** The 1,156.9 KB INT8 artifact and reported ~86 ms end-to-end CPU latency per 2-second window support CPU-based evaluation without a GPU requirement.
2. **Quantization preserves decisions in the checked verification set:** FP32 and INT8 labels agreed on all 128 verified windows; this does not establish universal probability-level equivalence.
3. **Domain shift remains material:** Strong in-domain results do not carry over automatically to unseen telephony or studio audio. This motivates combining acoustic scores with prosody and challenge-response signals, while further cross-domain validation remains necessary.

## Security & Production Hardening

`backend/security.py` and `backend/app.py` implement runtime protections for this prototype:

- **Sandboxed paths:** Rejects traversal, absolute and drive-qualified paths, restricted directory segments, and paths escaping the sandbox through symlinks.
- **Upload and decoding checks:** Defaults to a 10 MiB upload cap and a 60-second audio-duration limit. Limits are configurable. Validates supported audio magic bytes, then decodes and checks that samples are valid.
- **Temporary-file lifecycle:** Writes uploads in an isolated runtime directory and sweeps temporary uploads and reports after a configurable TTL (300 seconds by default).
- **Rate limiting:** Enabled by default with sliding-window limits of 60 inference requests/minute and 15 PDF exports/minute; WebSocket messages are limited to 600/minute. These values are configurable where implemented.
- **Origin and response controls:** CORS allows configured origins only. Responses set Content Security Policy, frame, content-type, referrer, and permissions headers.
- **Sanitization and error handling:** Sanitizes filenames and displayed text, masks local paths and tracebacks in client-visible errors, and returns generic handling for unhandled server errors.

### Security-related Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `VERITAS_RUNTIME_DIR` | System temporary directory under `veritas_runtime` | Runtime upload and report sandbox |
| `VERITAS_ALLOWED_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated CORS origins; Render URL environment values are also considered |
| `VERITAS_MAX_UPLOAD_BYTES` | `10485760` (10 MiB) | Maximum uploaded audio payload |
| `VERITAS_MAX_AUDIO_SECONDS` | `60` | Maximum decoded audio duration |
| `VERITAS_TEMP_TTL_SECONDS` | `300` | Age threshold for temporary-file cleanup |
| `VERITAS_RATE_LIMIT_ENABLED` | `true` | Enables/disables HTTP rate limiting |
| `VERITAS_RATE_LIMIT_INFERENCE` | `60` | Inference requests per client per minute |
| `VERITAS_RATE_LIMIT_EXPORT` | `15` | PDF exports per client per minute |
| `VERITAS_WS_MAX_MESSAGES_PER_MIN` | `600` | WebSocket messages per client per minute |

These are application-level controls, not a claim of security certification or a substitute for deployment-specific review.

## Repository Structure

```text
VERITAS-1/
├── backend/
│   ├── app.py                       # FastAPI + WebSocket server, session aggregation, REST endpoints
│   ├── pattern_memory.py            # Bounded acoustic pattern memory and matching
│   ├── report_pdf.py                # Forensic PDF report generator
│   ├── security.py                  # Sandboxed path guard, upload validation, rate limiting, sanitization
│   └── test_stream.py               # Standalone WebSocket streaming sanity check
├── frontend/
│   ├── index.html                   # Live voice authentication console
│   ├── app.js                       # Browser capture, WebSocket streaming, dashboard behavior
│   ├── styles.css                   # Console styles
│   ├── report.html                  # Forensic report view
│   ├── report.js                    # Report view behavior
│   └── report.css                   # Report view styles
├── ml/
│   ├── artifacts/
│   │   ├── veritas_model_int8.onnx  # Quantized INT8 ONNX classifier (1,156.9 KB)
│   │   ├── calibration.json         # Calibrated temperature and operating threshold
│   │   └── evaluation_report.json   # Validation, held-out test, and ONNX verification metrics
│   ├── challenge.py                 # Time-bounded spoken challenge-response manager
│   ├── evaluate_samples.py          # WAV/FLAC batch evaluator (--telephony, --threshold)
│   ├── explain.py                   # Grad-CAM when PT weights exist; spectral-band attribution fallback
│   ├── export_onnx.py               # PyTorch-to-ONNX export and quantization parity checks
│   ├── extract_features.py           # 16 kHz LFCC, CQCC, MGDCC extraction and telephony filter
│   ├── generate_test_sample.py      # Synthetic baseline WAV sample generator
│   ├── inference.py                 # ONNX Runtime inference, calibration, latency benchmark
│   ├── model.py                      # Compact LCNN-ResNet architecture
│   ├── prepare_real_samples.py       # Local sample validation and optional TTS/mic helper
│   ├── prosody.py                    # Stateful Layer 2 pitch, energy, and pause tracker
│   ├── stress_test.py                # Clean, telephony, and 15 dB AWGN stress evaluation
│   ├── train_and_export.py            # Baseline and synthetic smoke-test training/export
│   └── VERITAS_Colab_Train.ipynb
├── scripts/
│   ├── prepare_dataset.py            # Dataset cleaning, grouped splitting, ASVspoof key parsing
│   └── train_model.py                 # Training, calibration, and ONNX export entrypoint
├── tests/
│   ├── test_backend_integration.py   # Production INT8 ONNX and calibration alignment tests
│   ├── test_pattern_memory.py        # Pattern-memory tests
│   ├── test_pipeline.py              # Feature, inference, prosody, challenge, and API tests
│   ├── test_prepare_dataset.py       # Dataset splitting and leakage tests
│   ├── test_security.py              # Path, upload, rate-limit, and sanitization tests
│   └── test_train_model.py           # Training and leakage tests
├── docs/                              # Architecture notes and pre-publish checklist
├── samples/                           # Local audio samples; raw audio is Git-ignored
├── requirements.txt
├── run_demo.py                        # Dependency/artifact checks and demo launcher
├── LICENSE                            # MIT License
└── README.md
```

## Quickstart

### 1. Create an environment and install dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Training scripts, Grad-CAM, and the full test suite may also require `torch`, `pytest`, `requests`, and `scikit-learn`; these are not all listed in `requirements.txt`. Local Whisper transcription for challenge-response is optional and requires either `faster-whisper` or `openai-whisper`.

### 2. Generate local demo samples and start the console

Raw `.wav`, `.mp3`, and other audio files are excluded from Git. Generate the built-in 4-second baseline clips before using sample replay:

```bash
python ml/generate_test_sample.py
```

Start the backend directly:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Or use the self-check and launcher. The self-check verifies dependencies, artifacts, routes, challenge endpoints, and WebSocket streaming:

```bash
python run_demo.py --check-only
python run_demo.py
```

Open the console at `http://127.0.0.1:8000/` and the forensic report view at `http://127.0.0.1:8000/report`.

The launcher supports `--host`, `--port`, and `--reload`, for example:

```bash
python run_demo.py --host 127.0.0.1 --port 8000 --reload
```

### 3. Run tests

```bash
python -m pytest -v
```

### 4. Run latency and batch evaluation CLIs

Run the local CPU benchmark for 50 windows:

```bash
python -c "from ml.inference import run_latency_benchmark; run_latency_benchmark(num_runs=50)"
```

Evaluate `.wav` and `.flac` files in a directory (the evaluator defaults to `samples/`):

```bash
python ml/evaluate_samples.py --input-dir samples
python ml/evaluate_samples.py --input-dir samples --telephony --threshold 0.512
```

Run cross-condition stress evaluation. The report defaults to `ml/artifacts/stress_report.json`; `--report` and `--threshold` can override the output path and threshold:

```bash
python ml/stress_test.py --input-dir samples
python ml/stress_test.py --input-dir samples --report ml/artifacts/stress_report.json --threshold 0.5
```

To train from a dataset manifest, see `scripts/prepare_dataset.py` and `scripts/train_model.py`.

## Known Limitations & Roadmap

### Known limitations

- **Prototype input paths:** Audio is captured through the browser microphone, provided as an upload, or streamed through the local web application. VERITAS does not tap PSTN/SIP carrier media or integrate with a telephony carrier.
- **Unseen domains and codecs:** The held-out split is in-domain. The reported cross-domain scores are materially lower, and performance on unseen telephony codecs, room conditions, compression, or newer synthesis systems is not established by the in-domain evaluation.
- **Window and aggregation behavior:** Scoring uses 2-second windows, a 0.5-second live-stream hop, an RMS gate of `0.008`, trimmed-mean LLR aggregation, and a 3-window EMA. Very short clips, noise, and compression can affect results; a borderline score is reported as `SUSPICIOUS` in the three-tier flow.
- **Telephony bandpass trade-off:** Optional `300–3400 Hz` filtering simulates a narrowband channel but removes acoustic information above 3.4 kHz, including potentially useful high-frequency artifacts.
- **Explainability without training weights:** PyTorch Grad-CAM requires the local `veritas_lcnn_resnet.pt` checkpoint, which is not tracked. With only the production ONNX artifact, `ml/explain.py` uses spectral-band attribution instead.
- **Optional ASR:** Challenge-response can use local Whisper through `faster-whisper` or `openai-whisper` when installed. Otherwise, verification falls back to energy and cadence heuristics; the fallback is not equivalent to transcript recognition.
- **Not a compliance claim:** The repository does not claim certification or production readiness for any regulated use.

### Roadmap

- Expand evaluation and training augmentation across telephony codecs and channel conditions.
- Develop ONNX-native explainability so attribution does not depend on a PyTorch checkpoint.
- Add a containerized deployment path and deployment-specific operational guidance.

## Stage 1, Stage 2 & Stage 3 Reproducibility, Hardening & Readiness Scorecard

All Stage 1–3 artifacts (`veritas_model_int8.onnx` parity, cross-codec robustness, ONNX-native occlusion saliency, WebSocket backpressure/TTL hardening, optional Ed25519 + Reed–Solomon provenance, Stage 3 replay+augmentation fine-tuning & calibration checks, Layer 3 separate ASR/fallback rate logging, and `n >= 500` FP32 vs. INT8 benchmarks) are verifiable from source:

### Exact Reproduction Commands (Windows PowerShell / `.venv`)

```powershell
# 1. Bypass sandbox loopback proxy before running FastAPI HTTP/WebSocket tests
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"

# 2. Frontend JS syntax checks
node --check frontend/app.js
node --check frontend/report.js

# 3. Full pytest verification suite
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider

# 4. Same-hardware Stage 2 evaluation & 18-condition stress sweep (requires ffmpeg on PATH)
.\.venv\Scripts\python.exe scripts/run_robustness_suite.py --seed 42 --threads 1

# 5. Stage 3 fine-tuning, threshold calibration sweep & n >= 500 FP32 vs INT8 benchmark
.\.venv\Scripts\python.exe scripts/run_stage3_eval.py --seed 42 --threads 1 --epochs 4
```

### Reference Hardware, Seeds & Runtime Status

- **Seeds:** `eval_seed = 42`, `stress_seed = 42`, `stage3_seed = 42` (`threads = 1`, `same_hardware_controlled = true`)
- **Reference Machine:** Windows 11 `AMD64`, `Intel64 Family 6 Model 140 Stepping 1, GenuineIntel`, 8 logical CPUs, Python `3.14.6`, NumPy `2.5.5`, ONNX Runtime `1.32.0` (`AzureExecutionProvider`, `CPUExecutionProvider`), `ffmpeg` 9.1 (`libmp3lame`, `aac`, `libvorbis`, `libopus`)
- **Production Operating Point (`ml/artifacts/` preserved):** Threshold `0.511558`, Genuine Max `0.387`, Temperature `0.9399`, RMS Silence Gate `0.008` (Stage 3 candidate fine-tuned calibration shifts optimal threshold to `0.803892` at `T = 1.5764`)
- **ONNX Explainability:** `ExplainabilityEngine` runs natively via `veritas_model_int8.onnx` (`onnx_occlusion_saliency`, `artifact_mode = onnx_int8_native`, zero `.pt` dependency)
- **Layer 3 ASR / Fallback Telemetry (`GET /api/challenge/stats`):** `ChallengeManager` tracks `asr_rate`, `asr_verified_rate`, `fallback_rate`, and `fallback_verified_rate` separately. Neither `faster-whisper` nor `openai-whisper` is installed locally (`fallback_active = true`, `asr_rate = 0.0`, `fallback_rate = 1.0`), with the `faster_whisper` ASR path covered in unit tests.
- **Provenance & Probe Caveats:**
  - Optional Ed25519 + Reed–Solomon provenance envelopes (`ml/provenance.py`) prove byte/transport integrity and signer accountability **only**—never semantic truthfulness, liveness, or immunity to neural resynthesis/voice conversion/recapture.
  - Surface/output-level scores and occlusion saliency masks do **not** rule out internal representation drift or covert-channel leakage.

### Grounded 90+ Readiness Scorecard (`d6f9e52a`, `seed = 42`)

Measured artifacts: [`artifacts/veritas_90plus_eval/summary.json`](artifacts/veritas_90plus_eval/summary.json), [`artifacts/veritas_90plus_eval/metrics.csv`](artifacts/veritas_90plus_eval/metrics.csv), [`artifacts/veritas_90plus_eval/stage3_metrics.csv`](artifacts/veritas_90plus_eval/stage3_metrics.csv), and [`artifacts/veritas_90plus_eval/REPORT_90PLUS.md`](artifacts/veritas_90plus_eval/REPORT_90PLUS.md).

| Area | Measured Result | Remaining Blocker to True 90+ |
| :--- | :--- | :--- |
| **Test Suite & Hardening** | `46 passed, 0 failed` (`33 subtests passed`); WebSocket backpressure/chunk caps, TTL cleanup, & `/api/challenge/stats` verified | Run with `NO_PROXY=127.0.0.1,localhost` in proxied Windows sandboxes |
| **Held-Out `n = 2,000` Clips (FP32 vs INT8)** | Baseline INT8 `88.10%` (`AUC 0.9538`, parity `1999/2000 = 99.95%`); **Stage 3 Fine-Tuned INT8 `90.60%` (`[0.892, 0.918]`, `AUC 0.9661`, `EER 9.40%`, parity `1998/2000 = 99.90%`, improvement McNemar `p = 0.000239`)** | Re-tuned candidate requires recalibrating operating threshold (`0.511558 -> 0.803892` at `T = 1.5764`) before production promotion |
| **Held-Out Unseen Codecs (`n = 540`) & Raw 8-Cond (`n = 864`)** | Fine-Tuned INT8 **`93.33%`** (`n = 540`, `540/540` FP32/INT8 agreement) and **`93.98%`** (`n = 864`, vs `90.74%` baseline, `p = 0.000394`); `telephony` `90.74%->95.37%`, `reverb_rt60_400ms` `89.81%->95.37%`, `transcode_chain_multi` `87.04%->94.44%` (`p = 0.0215`) | Raw `cleaned/test` segments (`n = 540` / `864`) derive from `23` clips / `8` groups (`ASVspoof2021_LA_eval` `.flac` raw audio resides outside workspace) |
| **Clean `samples/` & Live Denoiser Boundary** | `11/13` (`84.6%`) baseline on tiny repo demos; DSP denoiser sim `enhance_dns64_sim` `69.2%` | Live DNS64 / DeepFilterNet3 neural denoiser testing and broader multi-speaker raw audio needed |
| **Layer 3 Semantic Challenge** | Separate ASR vs fallback telemetry active (`fallback_rate = 1.0`, `asr_rate = 0.0`) | Install `faster-whisper` and local Whisper weights (`tiny.en`) to activate live ASR in runtime |

## License

Released under the [MIT License](LICENSE).
