# VERITAS — Voice Examination & Real-time Integrity Tracking for Audio Spoofing

**VERITAS** (**Voice Examination & Real-time Integrity Tracking for Audio Spoofing**) is a lightweight, real-time audio authenticity and voice-cloning detection system built around a quantized **INT8 ONNX** `LCNNResNet` acoustic/phase classifier with temperature calibration, wrapped in a **FastAPI** backend and web console.

- **Repository:** https://github.com/ADITYAojha767/VERITAS-1
- **Live Demo:** https://veritas-ho2w.onrender.com *(hosted on Render; free-tier instances may take ~30–60s on cold wake-up)*
- **Forensic Report View:** https://veritas-ho2w.onrender.com/report
- **Production Artifact:** `ml/artifacts/veritas_model_int8.onnx` (`1.16 MB` / `1,156.9 KB`)

It scores audio over `16 kHz` sliding windows (with silence gating, trimmed-mean LLR aggregation, EMA smoothing, and a high-confidence tandem gate), tracks rolling prosody cues, supports interactive spoken challenge-response prompts, and exports structured forensic JSON and PDF reports.

---

## Key Capabilities

- **Acoustic & Phase Spoof Detection (Layer 1 — `ml/extract_features.py`, `ml/inference.py`)**  
  Extracts `2.0s` sliding windows (`0.5s` hop in live/clip evaluation, `16 kHz` mono) stacking **LFCC**, **CQCC**, and **Modified Group Delay Cepstral Coefficients (MGDCC)** into `(198, 60)` feature maps scored by `ml/artifacts/veritas_model_int8.onnx` with temperature scaling (`T = 0.9399`) and calibrated threshold (`tau = 0.511558`) from `ml/artifacts/calibration.json`.
- **3-Tier Session Aggregation & Tandem Gate (`backend/app.py`)**  
  Applies an RMS active-speech gate (`>= 0.008`), computes a `20%` trimmed-mean log-likelihood ratio (`LLR`) and 3-window EMA across active windows, classifies sessions into `GENUINE` (`< 0.387`), `SUSPICIOUS` (`0.387–0.512`), or `SYNTHETIC_SPOOF` (`>= 0.512`), and enforces a tandem override only on high-confidence spoof detections (`P_spoof >= 0.88` or `2` consecutive windows `>= 0.78`).
- **Prosody & Active Challenge-Response (`ml/prosody.py`, `ml/challenge.py`)**  
  Tracks rolling pitch (`F0`), syllable rate, energy CV, and pause regularity (**Layer 2**), alongside single-use TTL spoken passphrase challenges (**Layer 3**) with optional local ASR and energy/cadence fallback.
- **Forensic Console, Print View & PDF Export (`frontend/`, `backend/report_pdf.py`)**  
  Provides a synchronized waveform + risk score timeline UI (`/`), frequency-band saliency attribution (`ml/explain.py`), optional `300–3400 Hz` telephony simulation, a print-ready forensic report view (`/report`), and downloadable PDF export (`POST /api/export-report-pdf`).
- **Runtime Hardening (`backend/security.py`)**  
  Enforces sandboxed path/symlink resolution, upload size (`15 MB`) and audio duration (`120s`) limits, audio container magic-byte and decode validation, ephemeral temp cleanup with TTL sweeps, sliding-window rate limiting (`429`), restrictive CORS, HTTP security headers, error masking, and HTML/filename sanitization.

---

## Benchmarks & Performance

### 1. Cross-Domain Evaluation vs. Transformer Baselines
`veritas_model_int8.onnx` was evaluated **without retraining** across both its held-out test split and external out-of-distribution datasets against larger transformer-based baselines:

| Evaluation Track | Dataset | Model | Size | Hardware | ROC-AUC | EER | Accuracy | Latency (2s window) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **In-Domain Held-Out Test** | VERITAS Test Split (2,000 clips) | VERITAS (INT8 ONNX) | `1.16–1.18 MB` | CPU | `0.9537` | `11.90%` | `88.10%` | `~86.0 ms` |
| **Cross-Domain Telephony** | ASVspoof 2021 LA (200 clips) | VERITAS (INT8 ONNX) | `1.16–1.18 MB` | CPU | `0.6020` | `40.50%` | `51.00%` | `85.9 ms` |
| **Cross-Domain Telephony** | ASVspoof 2021 LA (200 clips) | Wav2Vec2-V2 (Baseline) | `~380 MB` | T4 GPU | `0.8706` | `29.00%` | `73.50%` | `31.7 ms`* |
| **Cross-Domain Studio** | Deepfake Audio Detection (200 clips) | VaaniShield (INT8 ONNX) | `~95 MB` | CPU | `0.5245` | `42.50%` | `59.50%` | `653.8 ms` |

*\*Note: On CPU, 95M-parameter `wav2vec2-base` INT8 models require `~650 ms` per window (`~7.5x` slower than VERITAS) and `~80x` more storage/RAM.*

### 2. Detailed In-Domain Split Metrics (`ml/artifacts/evaluation_report.json`)
`16 kHz` balanced training run (`12,000` train / `2,000` val / `2,000` held-out test clips; `1,000` genuine and `1,000` synthetic spoof per evaluation split):

| Evaluation Split / Mode | Threshold (`tau`) | Accuracy | FPR | FNR | EER | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Validation (`FP32` calibrated) | `0.5116` | `85.90%` | `14.1%` | `14.1%` | `14.1%` | `0.9431` |
| Validation (`INT8 ONNX` calibrated) | `0.5116` | `85.95%` | `13.9%` | `14.2%` | `14.0%` | `0.9431` |
| Held-Out Test (default `0.50`) | `0.5000` | `88.30%` | `9.3%` | `14.1%` | `11.9%` | `0.9537` |
| Held-Out Test (calibrated `tau`) | `0.5116` | `88.15%` | `9.1%` | `14.6%` | `11.9%` | `0.9537` |

- **Temperature Scaling & Cutoffs:** `T = 0.9399`, operating threshold `tau = 0.511558` (`0.512`), calibrated genuine boundary `< 0.387`.
- **ONNX CPU Model Latency (`cpu_benchmark`, 25 runs):** `4.02 ms` average per `(198, 60)` window for `veritas_model_int8.onnx` (`1,156.9 KB`, `100.0%` label agreement with FP32 across `128` verified windows; `max_prob_diff = 3.0e-6`). End-to-end per-window latency including LFCC/CQCC/Modified Group Delay extraction is `~85.9–89.6 ms` per `2.0s` window on CPU (`~23x` faster than real time).

### Key Engineering Takeaways
- **Edge & CPU Efficiency:** At `~1.18 MB` and `~85.9–89.6 ms` end-to-end per window on CPU, VERITAS achieves real-time throughput with minimal memory overhead, making it suitable for lightweight edge gateways and telephony bridges.
- **Quantization Fidelity:** INT8 quantization preserves `100%` prediction agreement with the FP32 model (`max_prob_diff = 3.0e-6`, calibrated decision threshold `0.5116`).
- **Domain Shift & Defense-in-Depth:** Standalone handcrafted spectral/phase features show strong in-domain accuracy (`88.10%–88.15%` / `0.9537` ROC-AUC) but degrade across unseen lossy telephony codecs (`ASVspoof 2021 LA`) and studio recordings—motivating VERITAS's multi-layer fusion of acoustic scoring with prosody checks and active challenge-response verification.

---

## Project Structure

```text
VERITAS-1/
├── backend/
│   ├── app.py                       # FastAPI + WebSocket server, session aggregation, REST endpoints
│   ├── report_pdf.py                # Print-ready A4 forensic PDF report generator (fpdf2)
│   ├── security.py                  # Sandboxed path guard, upload gatekeeper, rate limiter, sanitization
│   └── test_stream.py               # Standalone WebSocket streaming sanity check
├── frontend/
│   ├── index.html                   # Live voice authentication console UI
│   ├── app.js / styles.css          # Synchronized waveform/timeline canvases, playback, WS streaming
│   └── report.html / report.js / report.css   # Print-ready forensic report view
├── ml/
│   ├── artifacts/
│   │   ├── veritas_model_int8.onnx  # Quantized INT8 ONNX classifier (1.16 MB)
│   │   ├── calibration.json         # Calibrated temperature & operating threshold
│   │   └── evaluation_report.json   # Validation & held-out test metrics summary
│   ├── challenge.py                 # Ephemeral challenge-response manager
│   ├── evaluate_samples.py          # Directory batch evaluator (--telephony, --threshold)
│   ├── explain.py                   # Grad-CAM (if PT checkpoint present) & spectral-band fallback
│   ├── export_onnx.py               # PyTorch -> FP32 ONNX -> INT8 ONNX export & parity check
│   ├── extract_features.py          # LFCC + CQCC + Modified Group Delay extraction & telephony filter
│   ├── generate_test_sample.py      # Synthetic human-like vs. synthetic-like 4s WAV baseline generator
│   ├── inference.py                 # ONNX Runtime inference wrapper & temperature scaling
│   ├── model.py                     # Compact LCNN-ResNet architecture
│   ├── prepare_real_samples.py      # Local sample validation & optional TTS/mic clip helper
│   ├── prosody.py                   # Stateful Layer 2 pitch/energy/pause tracker
│   ├── stress_test.py               # Clean / telephony / 15 dB AWGN cross-condition stress runner
│   ├── train_and_export.py          # Baseline & synthetic-smoke-test training/export entrypoint
│   └── VERITAS_Colab_Train.ipynb
├── scripts/
│   ├── prepare_dataset.py           # Dataset cleaning, grouped splitting, ASVspoof key parsing
│   └── train_model.py               # Full dataset training, temperature/EER calibration & ONNX export
├── tests/
│   ├── test_pipeline.py             # Feature extraction, inference, prosody, challenge & API tests
│   ├── test_backend_integration.py  # Production INT8 ONNX + calibration alignment tests
│   ├── test_prepare_dataset.py      # Dataset split/label/leakage unit tests
│   ├── test_security.py             # Path traversal, upload validation, rate limit & XSS tests
│   └── test_train_model.py          # End-to-end training & leakage tests
├── docs/                            # Architecture notes & pre-publish checklist
├── samples/                         # Gitignored audio clips directory (.gitkeep retained)
├── requirements.txt
├── run_demo.py                      # Self-check + server launcher
├── LICENSE                          # MIT License
└── README.md
