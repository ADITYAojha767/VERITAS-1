# VERITAS — Voice Examination & Real-time Integrity Tracking for Audio Spoofing

**VERITAS** (**Voice Examination & Real-time Integrity Tracking for Audio Spoofing**) is an audio authenticity and voice-cloning detection prototype built around a quantized **INT8 ONNX** `LCNNResNet` acoustic/phase classifier with temperature calibration, wrapped in a **FastAPI** backend and web console.

- **Live Demo:** https://veritas-ho2w.onrender.com *(hosted on Render; free-tier instances may take ~30–60s on cold wake-up)*
- **Forensic Report View:** https://veritas-ho2w.onrender.com/report

It scores audio over `16 kHz` sliding windows (with silence gating, trimmed-mean LLR aggregation, EMA smoothing, and a high-confidence tandem gate), tracks rolling prosody cues, supports interactive spoken challenge-response prompts, and exports structured forensic JSON and PDF reports.

---

## Key Capabilities

- **Acoustic & Phase Spoof Detection (Layer 1 — `ml/extract_features.py`, `ml/inference.py`)**
  Extracts `2.0s` sliding windows (`0.5s` hop in live/clip evaluation, `16 kHz` mono) stacking **LFCC**, **CQCC**, and **Modified Group Delay Cepstral Coefficients (MGDCC)** into `(198, 60)` feature maps scored by `ml/artifacts/veritas_model_int8.onnx` with temperature scaling (`T = 0.9399`) and calibrated threshold (`tau = 0.511558`) from `ml/artifacts/calibration.json`.
- **3-Tier Session Aggregation & Tandem Gate (`backend/app.py`)**
  Applies an RMS active-speech gate (`>= 0.008`), computes a `20%` trimmed-mean log-likelihood ratio (`LLR`) and 3-window EMA across active windows, classifies sessions into `GENUINE` (`< 0.387`), `SUSPICIOUS` (`0.387–0.512`), or `SYNTHETIC_SPOOF` (`>= 0.512`), and enforces a tandem override only on high-confidence spoof detections (`P_spoof >= 0.88` or `2` consecutive windows `>= 0.78`).
- **Prosody & Active Challenge-Response (`ml/prosody.py`, `ml/challenge.py`)**
  Tracks rolling pitch (`F0`), syllable rate, energy CV, and pause regularity (`Layer 2`), alongside single-use TTL spoken passphrase challenges (`Layer 3`) with optional local ASR and energy/cadence fallback.
- **Forensic Console, Print View & PDF Export (`frontend/`, `backend/report_pdf.py`)**
  Provides a synchronized waveform + risk score timeline UI (`/`), frequency-band saliency attribution (`ml/explain.py`), optional `300–3400 Hz` telephony simulation, a print-ready forensic report view (`/report`), and downloadable PDF export (`POST /api/export-report-pdf`).
- **Runtime Hardening (`backend/security.py`)**
  Enforces sandboxed path/symlink resolution, upload size (`15 MB`) and audio duration (`120s`) limits, audio container magic-byte and decode validation, ephemeral temp cleanup with TTL sweeps, sliding-window rate limiting (`429`), restrictive CORS, HTTP security headers, error masking, and HTML/filename sanitization.

---

## Project Structure

```text
veritas-voice-auth/
├── backend/
│   ├── app.py                  # FastAPI + WebSocket server, session aggregation, REST endpoints
│   ├── report_pdf.py           # Print-ready A4 forensic PDF report generator (fpdf2)
│   ├── security.py             # Sandboxed path guard, upload gatekeeper, rate limiter, sanitization
│   └── test_stream.py          # Standalone WebSocket streaming sanity check
├── frontend/
│   ├── index.html              # Live voice authentication console UI
│   ├── app.js / styles.css     # Synchronized waveform/timeline canvases, playback, WS streaming
│   └── report.html / report.js / report.css   # Print-ready forensic report view
├── ml/
│   ├── artifacts/
│   │   ├── veritas_model_int8.onnx   # Quantized INT8 ONNX classifier (1.16 MB)
│   │   ├── calibration.json          # Calibrated temperature & operating threshold
│   │   └── evaluation_report.json    # Validation & held-out test metrics summary
│   ├── challenge.py            # Ephemeral challenge-response manager
│   ├── evaluate_samples.py     # Directory batch evaluator (--telephony, --threshold)
│   ├── explain.py              # Grad-CAM (if PT checkpoint present) & spectral-band fallback
│   ├── export_onnx.py          # PyTorch -> FP32 ONNX -> INT8 ONNX export & parity check
│   ├── extract_features.py     # LFCC + CQCC + Modified Group Delay extraction & telephony filter
│   ├── generate_test_sample.py # Synthetic human-like vs. synthetic-like 4s WAV baseline generator
│   ├── inference.py            # ONNX Runtime inference wrapper & temperature scaling
│   ├── model.py                # Compact LCNN-ResNet architecture
│   ├── prepare_real_samples.py # Local sample validation & optional TTS/mic clip helper
│   ├── prosody.py              # Stateful Layer 2 pitch/energy/pause tracker
│   ├── stress_test.py          # Clean / telephony / 15 dB AWGN cross-condition stress runner
│   ├── train_and_export.py     # Baseline & synthetic-smoke-test training/export entrypoint
│   └── VERITAS_Colab_Train.ipynb
├── scripts/
│   ├── prepare_dataset.py      # Dataset cleaning, grouped splitting, ASVspoof key parsing
│   └── train_model.py          # Full dataset training, temperature/EER calibration & ONNX export
├── tests/
│   ├── test_pipeline.py        # Feature extraction, inference, prosody, challenge & API tests
│   ├── test_backend_integration.py  # Production INT8 ONNX + calibration alignment tests
│   ├── test_prepare_dataset.py # Dataset split/label/leakage unit tests
│   ├── test_security.py        # Path traversal, upload validation, rate limit & XSS tests
│   └── test_train_model.py     # End-to-end training & leakage tests
├── docs/                       # Architecture notes & pre-publish checklist
├── samples/                    # Gitignored audio clips directory (.gitkeep retained)
├── requirements.txt
├── run_demo.py                 # Self-check + server launcher
├── LICENSE                     # MIT License
└── README.md
```

---

## Quickstart Setup

### 1. Create Environment & Install Dependencies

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

*(Note: Running PyTorch training scripts, Grad-CAM explainability, or the full `pytest` suite also requires `torch`, `pytest`, `requests`, and `scikit-learn` in the environment.)*

### 2. Generate Synthetic Baseline Samples & Run the Web Server

Raw `.wav` / `.mp3` files are excluded from Git tracking. Generate the built-in `4.0s` baseline clips (`samples/sample_human_like.wav` and `samples/sample_synthetic_like.wav`) before testing sample replay:

```bash
python ml/generate_test_sample.py
```

Start the FastAPI backend with Uvicorn:

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Or run the self-check and launcher:

```bash
python run_demo.py --check-only
python run_demo.py
```

Open:
- **Live Console:** `http://127.0.0.1:8000`
- **Forensic Report View:** `http://127.0.0.1:8000/report`

### 3. Run the Test Suite

```bash
python -m pytest -v
```

### 4. Run Batch Evaluation & Stress Tests

Evaluate a directory of `.wav` / `.flac` clips (defaults to `samples/`):

```bash
python ml/evaluate_samples.py --input-dir samples
python ml/evaluate_samples.py --input-dir samples --telephony --threshold 0.512
python ml/stress_test.py --input-dir samples
```

*(To train your own checkpoint from a dataset manifest, see `scripts/prepare_dataset.py` and `scripts/train_model.py`.)*

---

## Current Evaluation Benchmarks

Reported metrics from `ml/artifacts/evaluation_report.json` (`16 kHz` balanced training run; `12,000` train / `2,000` val / `2,000` held-out test clips, `1,000` genuine and `1,000` synthetic spoof per evaluation split):

| Evaluation Split / Mode | Threshold (`tau`) | Accuracy | FPR | FNR | EER | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation (`FP32` calibrated) | `0.5116` | `85.90%` | `14.1%` | `14.1%` | `14.1%` | `0.9431` |
| Validation (`INT8 ONNX` calibrated) | `0.5116` | `85.95%` | `13.9%` | `14.2%` | `14.0%` | `0.9431` |
| Held-Out Test (default `0.50`) | `0.5000` | `88.30%` | `9.3%` | `14.1%` | `11.9%` | `0.9537` |
| Held-Out Test (calibrated `tau`) | `0.5116` | `88.15%` | `9.1%` | `14.6%` | `11.9%` | `0.9537` |

- **Temperature Scaling & Cutoffs:** `T = 0.9399`, operating threshold `tau = 0.511558` (`0.512`), calibrated genuine boundary `< 0.387`.
- **ONNX CPU Model Latency (`cpu_benchmark`, 25 runs):** `4.02 ms` average per `(198, 60)` window for `veritas_model_int8.onnx` (`1,156.9 KB`, `100.0%` label agreement with FP32 across `128` verified windows). End-to-end per-window latency including LFCC/CQCC/Modified Group Delay extraction is higher (typically several tens of milliseconds per `2.0s` window on CPU).

---

## Honest Prototype Limitations

- **Local Web Prototype (Not Telephony Carrier Interception):** Audio enters via browser microphone capture (`getUserMedia`), uploaded audio files, or local WebSocket streaming (`ws://127.0.0.1:8000/ws/stream`), not PSTN/SIP carrier taps.
- **Windowing & Calibration Sensitivity:** Scoring uses `2.0s` windows (`0.5s` hop, RMS silence gate `>= 0.008`), `20%` trimmed-mean LLR, and 3-window EMA. Very short clips (< `2.0s`), heavy room noise, aggressive compression, or unseen modern TTS/voice-conversion engines can fall into the borderline `0.387–0.512` (`SUSPICIOUS`) band or produce false positives/negatives (~`9.1%` FPR / `14.6%` FNR on the held-out split).
- **Telephony Band-Limiting Trade-Off:** Enabling the `300–3400 Hz` bandpass mode removes high-frequency vocoder artifacts above `3.4 kHz`, reducing available acoustic cues in upper bands.
- **Explainability Fallback Without `.pt` Weights:** When `veritas_lcnn_resnet.pt` is not present locally (only `veritas_model_int8.onnx` is tracked in Git), `ml/explain.py` automatically falls back to spectral-phase deviation band attribution instead of PyTorch Grad-CAM.
- **Layer 3 ASR Dependency:** Active challenge-response uses local Whisper (`faster-whisper` or `openai-whisper`) only if installed; otherwise it falls back deterministically to acoustic energy and cadence heuristics.

---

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
