# VERITAS-1 — Stage 1 & Stage 2 Measured Evaluation and Readiness Report

> All metrics in this report are anchored strictly to measured command outputs recorded in [`summary.json`](file:///c:/Users/dell/OneDrive/WORK/Documents/VERITAS/veritas-voice-auth/artifacts/veritas_90plus_eval/summary.json) and [`metrics.csv`](file:///c:/Users/dell/OneDrive/WORK/Documents/VERITAS/veritas-voice-auth/artifacts/veritas_90plus_eval/metrics.csv). No external corpus results or extrapolated grades are claimed.

## 1. Run Provenance, Hardware & Environment

| Field | Measured Value |
| :--- | :--- |
| **Git Base SHA** | `d6f9e52a352d75f4a9b5775dc005dd92dfb3f611` (+ uncommitted Stage 1 & Stage 2 workspace changes) |
| **Generated At (UTC)** | `2027-01-01T13:05:43.430201+00:00` |
| **Seeds** | `eval_seed = 42`, `stress_seed = 42` |
| **Same-Hardware Controlled** | `true` (`Windows 11 AMD64`, `Intel64 Family 6 Model 140 Stepping 1, GenuineIntel`, 8 logical CPUs, `threads = 1`) |
| **Runtime** | Python `3.14.6`, NumPy `2.5.5`, ONNX Runtime `1.32.0` (`AzureExecutionProvider`, `CPUExecutionProvider`), `ffmpeg` 9.1 (`libmp3lame`, `aac`, `libvorbis`, `libopus`) |
| **Calibrated Operating Point** | Threshold `0.511558`, Genuine Max `0.387`, Temperature `0.9399`, RMS Silence Gate `0.008` |
| **Explainability Engine** | `onnx_occlusion_saliency` (`artifact_mode = onnx_int8_native`, zero `.pt` runtime dependency) |
| **Layer 3 Status** | `acoustic_cadence_fallback` (`faster_whisper_installed = false`, `openai_whisper_installed = false`, `fallback_active = true`) |
| **Windows Sandbox Loopback** | `NO_PROXY=127.0.0.1,localhost` |
| **Verification Gate** | `46 passed, 0 failed, 0 skipped` (`33 subtests passed`); `node --check frontend/app.js` & `frontend/report.js` passed |

---

## 2. Clean Evaluation & Same-Hardware FP32 vs. INT8 ONNX Parity

Measured via `ml/evaluate_samples.py` (`evaluate_suite`) across the `13` bundled clips in `samples/` (`1` human-like baseline, `10` EdgeTTS phishing/voice demos, `2` lightweight synthetic fixture clips `sample_synthetic_like.wav` and `synthetic_test.wav`):

- **Clean Classification Accuracy:** `11 / 13` (`0.846154` / `84.6%`)
  - **Wilson 95% CI:** `[0.577654, 0.956742]`
  - **Clopper–Pearson 95% CI:** `[0.545529, 0.980793]`
  - **Misclassified on clean:** `sample_synthetic_like.wav` (`avg_risk = 0.2210`, predicted `genuine`) and `synthetic_test.wav` (`avg_risk = 0.0529`, predicted `genuine`).
- **Gating Telemetry (Clean):** `90` total windows, `90` active windows, `0` silence-gated (`RMS < 0.008`), `10` tandem-gate triggers (`edge_tts_demos/*`).
- **Disjoint Split Verification (`run_disjoint_split_check`):** `speaker_disjoint = true` (`train = 8`, `val = 1`, `test = 3`), `codec_disjoint = true` (`train = ['mp3_64k', 'pcm']`, `val = ['pcm']`, `test = ['opus_16k']`, `codec_overlap = []`).
- **FP32 vs. INT8 ONNX Parity (`eval_same_hardware`, 13 pairs):**
  - **Verdict Agreement:** `1.000` (`13 / 13`), `max_avg_risk_diff = 0.0007`, McNemar `discordant = 0` (`exact_p_value = 1.0`, `significant_at_0_05 = false`).
  - **Latency:** INT8 `113.87 ms` vs. FP32 `177.26 ms` per clip window average.
- **FP32 vs. INT8 ONNX Parity (`stress_report` `clean` + `telephony`, 26 pairs):**
  - **Verdict Agreement:** `1.000` (`26 / 26`), Wilson 95% CI `[0.871271, 1.0]`, Clopper–Pearson 95% CI `[0.867725, 1.0]`, `max_combined_risk_diff = 0.0007`, McNemar `discordant = 0` (`exact_p_value = 1.0`).
  - **Mean Latency (`clean` + `telephony` stress pass):** FP32 `100.87 ms` vs. INT8 `105.25 ms` (compare Stage 1 baseline without `ffmpeg`: `93.69 ms` INT8 vs. `205.18 ms` FP32).

---

## 3. Cross-Condition Stress Matrix (18 Conditions, 234 Evaluations, Real `ffmpeg`)

Each row below summarizes `n = 13` clips (`1,620` total windows, `1,612` active, `8` silence-gated, `171` tandem triggers overall). **`simulation_kind`** explicitly distinguishes actual `ffmpeg 9.1` transcoding (`real_ffmpeg`, `multi_gen_ffmpeg`) from DSP transforms (`signal_channel`) and simulated speech-enhancement approximations (`simulated_enhancer`, mirroring DNS64 / DeepFilterNet3 attenuation behavior rather than running external neural denoiser weights):

| Condition | Simulation Kind | Backend | Retained | Acc (n=13) | Wilson 95% CI | Clopper–Pearson 95% CI | McNemar p (disc) | Mean Risk (Δ) | Tandem | Lat (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean` | `baseline` | `none` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.4300 (+0.0000)` | `10` | `98.27` |
| `telephony` | `signal_channel` | `none` | `11/13` | `0.692` | `[0.424, 0.873]` | `[0.386, 0.909]` | `0.500 (2)` | `0.4340 (+0.0040)` | `8` | `112.23` |
| `noisy_15db` | `signal_channel` | `none` | `11/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (2)` | `0.6491 (+0.2191)` | `12` | `100.65` |
| `telephony_noisy_15db` | `signal_channel` | `none` | `12/13` | `0.923` | `[0.667, 0.986]` | `[0.640, 0.998]` | `1.000 (1)` | `0.5797 (+0.1497)` | `11` | `171.65` |
| `mp3_64k` | `real_ffmpeg` | `ffmpeg` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.4077 (-0.0223)` | `10` | `117.28` |
| `mp3_32k` | `real_ffmpeg` | `ffmpeg` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.3993 (-0.0307)` | `10` | `96.32` |
| `aac_48k` | `real_ffmpeg` | `ffmpeg` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.4458 (+0.0157)` | `10` | `102.04` |
| `ogg_vorbis_64k` | `real_ffmpeg` | `ffmpeg` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.4233 (-0.0067)` | `10` | `164.79` |
| `opus_24k` | `real_ffmpeg` | `ffmpeg` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.3850 (-0.0450)` | `10` | `100.77` |
| `opus_16k` | `real_ffmpeg` | `ffmpeg` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.3746 (-0.0554)` | `10` | `185.92` |
| `resample_8k_to_16k` | `signal_channel` | `none` | `10/13` | `0.615` | `[0.355, 0.823]` | `[0.316, 0.861]` | `0.250 (3)` | `0.3706 (-0.0594)` | `7` | `159.92` |
| `resample_44k_to_16k` | `signal_channel` | `none` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.4352 (+0.0052)` | `10` | `112.74` |
| `loudness_norm_m23` | `signal_channel` | `none` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.4242 (-0.0058)` | `10` | `104.91` |
| `packet_loss_10pct` | `signal_channel` | `none` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.4070 (-0.0230)` | `10` | `92.64` |
| `reverb_rt60_400ms` | `signal_channel` | `none` | `10/13` | `0.615` | `[0.355, 0.823]` | `[0.316, 0.861]` | `0.250 (3)` | `0.2982 (-0.1318)` | `7` | `102.01` |
| `enhance_dns64_sim` | `simulated_enhancer` | `none` | `11/13` | `0.692` | `[0.424, 0.873]` | `[0.386, 0.909]` | `0.500 (2)` | `0.3739 (-0.0561)` | `8` | `99.78` |
| `enhance_deepfilternet3_sim` | `simulated_enhancer` | `none` | `13/13` | `0.846` | `[0.578, 0.957]` | `[0.546, 0.981]` | `1.000 (0)` | `0.4028 (-0.0272)` | `10` | `100.10` |
| `transcode_chain_multi` | `multi_gen_ffmpeg` | `ffmpeg+ffmpeg` | `11/13` | `0.692` | `[0.424, 0.873]` | `[0.386, 0.909]` | `0.500 (2)` | `0.3228 (-0.1072)` | `8` | `96.13` |

---

## 4. Mandatory Forensic, Provenance & Diagnostic Caveats

1. **Provenance Integrity-Only Caveat (`ml/provenance.py`):**
   Optional Ed25519 (RFC 8032) + GF(256) Reed–Solomon FEC provenance envelopes (`create_provenance_envelope` / `verify_provenance_envelope`) verify **byte/transport integrity, erasure repair up to `ecc_symbols // 2` bytes, and cryptographic signer accountability ONLY**. A valid signature does **NOT** prove semantic truthfulness, live human presence, or immunity to neural resynthesis, voice conversion, or acoustic playback/recapture.
2. **Gray-Box & Diagnostic Probe Caveat (`/api/score`, `/report`, PDF Export):**
   Surface-level spoof probabilities, RMS/tandem gates, and ONNX occlusion saliency attributions (`ExplainabilityEngine`) inspect input-output sensitivity only and **do not rule out internal representation drift or covert-channel leakage** inside upstream vocoders or classifier hidden states.
3. **Simulation vs. Real Codec Boundary:**
   Real `ffmpeg 9.1` encoders (`mp3_64k`, `mp3_32k`, `aac_48k`, `ogg_vorbis_64k`, `opus_24k`, `opus_16k`, and two-stage `transcode_chain_multi`) ran live subprocess encodes. `enhance_dns64_sim` and `enhance_deepfilternet3_sim` are deterministic DSP approximations (`simulation_kind = simulated_enhancer`), not pretrained neural enhancer checkpoints.

---

## 5. Stage 3 — Replay + Augmentation Fine-Tuning, Calibration & `n >= 500` Benchmarks

Measured via [`scripts/run_stage3_eval.py`](file:///c:/Users/dell/OneDrive/WORK/Documents/VERITAS/veritas-voice-auth/scripts/run_stage3_eval.py) (`--seed 42 --threads 1 --epochs 4`, live `ffmpeg` 9.1, same hardware; raw tabular export in [`stage3_metrics.csv`](file:///c:/Users/dell/OneDrive/WORK/Documents/VERITAS/veritas-voice-auth/artifacts/veritas_90plus_eval/stage3_metrics.csv)). Production `ml/artifacts/veritas_model_int8.onnx` (`T = 0.9399`, `thr = 0.511558`) is kept intact while comparing **Baseline** vs. **Stage 3 Fine-Tuned** side-by-side.

### 5.1 Fine-Tuning & Validation Threshold Calibration (`val` Split Only)

- **Speaker & Codec Disjointness:** `train` (`34` raw groups) / `val` (`12` raw groups) / `test` (`8` raw groups) have zero speaker overlap (`speaker_disjoint = true`, `codec_disjoint = true`).
- **Training Mix:** `4,000` balanced replay windows from `feature_cache/train_w1_cw6_a25_s42_n12000_e41714a594.npz` + `1,185` augmented windows from `prepared_dataset/cleaned/train` across `clean`, `telephony`, `reverb_rt60_400ms`, `mp3_32k`, and `transcode_chain_multi` (`5,185` total windows; best epoch `2/4`: `val_clean_eer = 11.50%`, `val_clean_auc = 0.956474`, `val_aug_eer = 7.16%`, `val_aug_auc = 0.98055`).
- **Threshold / Temperature Calibration Shift:** Fine-tuning shifted logit calibration to `T = 1.5764` (`val_combined_temp`) and combined EER threshold `0.803892`:
  - At legacy threshold `0.511558` (with `T = 1.5764`): `val_clean` acc `0.777` (FPR `0.433`, FNR `0.013`); `val_aug` (`n = 608`) acc `0.875` (FPR `0.152083`, FNR `0.023438`).
  - At calibrated EER threshold `0.803892`: `val_clean` acc **`0.8865`** (FPR `0.127`, FNR `0.100`); `val_aug` acc **`0.949013`** (FPR `0.039583`, FNR `0.09375`).

### 5.2 Held-Out `n >= 500` FP32 vs. INT8 ONNX Benchmarks (Same Hardware, `threads = 1`, `seed = 42`)

| Benchmark | Model Variant | Precision | n (Unit) | Acc | Wilson 95% CI | Clopper–Pearson 95% CI | ROC-AUC | EER | FP32/INT8 Agree (McNemar p) | Lat (ms/win) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`n = 2,000` Clips** (`ASVspoof2021 LA` + `local_calls` + `EdgeTTS`) | Baseline | FP32 | `2000 (clip)` | `0.8815` | `[0.8666, 0.8949]` | `[0.8665, 0.8953]` | `0.953735` | `0.119` | `1999/2000 = 0.9995` (`p = 1.0`) | `7.3824` |
| **`n = 2,000` Clips** | Baseline | INT8 | `2000 (clip)` | `0.8810` | `[0.8661, 0.8945]` | `[0.8660, 0.8949]` | `0.953754` | `0.119` | `1999/2000 = 0.9995` (`p = 1.0`) | `7.8624` |
| **`n = 2,000` Clips** | **Stage 3 FT** | FP32 | `2000 (clip)` | **`0.9070`** | `[0.8935, 0.9190]` | `[0.8934, 0.9194]` | **`0.966134`** | **`0.094`** | `1998/2000 = 0.9990` (`p = 0.5`) | `7.8178` |
| **`n = 2,000` Clips** | **Stage 3 FT** | INT8 | `2000 (clip)` | **`0.9060`** | `[0.8924, 0.9180]` | `[0.8924, 0.9184]` | **`0.966141`** | **`0.094`** | `1998/2000 = 0.9990` (`p = 0.5`) | `8.2340` |
| **Unseen Codecs** (`5 conds`, `8` test groups)* | Baseline | INT8 | `540 (win)` | `0.9167` | `[0.8903, 0.9371]` | `[0.8901, 0.9386]` | `0.970731` | `0.0817` | `539/540 = 0.9981` (`p = 1.0`) | `7.6303` |
| **Unseen Codecs** (`5 conds`, `8` test groups)* | **Stage 3 FT** | INT8 | `540 (win)` | **`0.9333`** | `[0.9091, 0.9515]` | `[0.9089, 0.9529]` | **`0.984308`** | **`0.0591`** | **`540/540 = 1.000`** (`p = 1.0`) | `7.5382` |
| **Full 8-Cond Raw** (`8` test groups)* | Baseline | INT8 | `864 (win)` | `0.9074` | `[0.8862, 0.9250]` | `[0.8861, 0.9259]` | `0.963428` | `0.0951` | `863/864 = 0.9988` (`p = 1.0`) | `7.2433` |
| **Full 8-Cond Raw** (`8` test groups)* | **Stage 3 FT** | INT8 | `864 (win)` | **`0.9398`** | `[0.9219, 0.9538]` | `[0.9218, 0.9547]` | **`0.983232`** | **`0.0546`** | `863/864 = 0.9988` (`p = 1.0`) | `7.5931` |

*\*Cluster disclosure: The `540` unseen-codec and `864` full 8-condition raw 2.0s active segments originate from `23` strictly held-out test clips across `8` unique groups (`prepared_dataset/cleaned/test`), complementing the `n = 2,000` independent utterance benchmark.*

- **Paired McNemar Improvement (Baseline INT8 vs. Stage 3 Fine-Tuned INT8):**
  - On `n = 2,000` clips: `b_only = 115` vs `a_only = 65` (`discordant = 180`, **`exact_p_value = 0.000239`**, statistically significant improvement).
  - On `n = 540` unseen codecs: `b_only = 22` vs `a_only = 13` (`p = 0.175465`).
  - On `n = 864` 8-condition raw segments: `b_only = 44` vs `a_only = 16` (**`exact_p_value = 0.000394`**, statistically significant improvement).
- **Per-Condition Raw INT8 Gain (`n = 108` segments each):**
  - `telephony`: `0.9074 -> 0.9537` (`p = 0.125`)
  - `reverb_rt60_400ms`: `0.8981 -> 0.9537` (`p = 0.070312`)
  - `transcode_chain_multi`: `0.8704 -> 0.9444` (**`p = 0.021484`**, statistically significant)
  - Unseen conditions: `aac_48k` (`0.8889 -> 0.9074`), `ogg_vorbis_64k` (`0.9167 -> 0.9352`), `opus_24k` (`0.8796 -> 0.9259`), `packet_loss_10pct` (`0.9537 -> 0.9537`), `enhance_deepfilternet3_sim` (`0.9444 -> 0.9444`).

### 5.3 Layer 3 ASR vs. Fallback Rate Telemetry

- `ChallengeManager` (`ml/challenge.py`) and `GET /api/challenge/stats` + `GET /api/status` now log separate invocation/verification counters (`asr_attempted`, `asr_verified`, `asr_rate`, `asr_verified_rate`, `fallback_attempted`, `fallback_verified`, `fallback_rate`, `fallback_verified_rate`, `by_backend`).
- Local runtime: `faster_whisper_installed = false`, `openai_whisper_installed = false`, measured `fallback_rate = 1.0`, `asr_rate = 0.0`. Unit tests in [`test_stage3_benchmark.py`](file:///c:/Users/dell/OneDrive/WORK/Documents/VERITAS/veritas-voice-auth/tests/test_stage3_benchmark.py) verify both `acoustic_cadence_fallback` and `faster_whisper` code paths separately.

---

## 6. Grounded Readiness Scorecard & Remaining Blockers to a True 90+ Score

| Readiness Dimension | Current Measured Status | Target for True 90+ | Gap / Blocker |
| :--- | :--- | :--- | :--- |
| **Engineering, Runtime & Security Hardening** | **Ready** (`46/46` pytest pass; WebSocket backpressure/chunk caps, bounded ring buffers, deterministic TTL cleanup, `/api/challenge/stats` telemetry) | Zero regressions under load & hardened API boundaries | Run with `NO_PROXY=127.0.0.1,localhost` in proxied Windows sandboxes |
| **ONNX Runtime & Explainability Parity** | **Ready** (`99.90%–100.0%` FP32/INT8 agreement across `2000`, `540`, `864`, `26`, `13` pairs; zero `.pt` dependencies in `ml/explain.py`) | Strict parity without PyTorch runtime | Maintain `num_threads=1` for deterministic benchmarks |
| **Offline Provenance & Caveat Framing** | **Ready** (RFC 8032 Ed25519 + Reed–Solomon transport repair + negative controls + UI/PDF disclaimers) | Signed integrity attestation + strict framing | Pure-Python path verified; external `cryptography`/`nacl` optional |
| **Held-Out Utterances (`n = 2,000`) & Degraded Raw (`n = 540 / 864`)** | **Stage 3 FT achieves 90.60% (`n=2000`), 93.33% (`n=540`), 93.98% (`n=864`)** | Deployed weights exceeding 90% with matching calibration | Candidate uses shifted calibration (`T = 1.5764`, `thr = 0.803892`); production `ml/artifacts/` remains on baseline (`T = 0.9399`, `thr = 0.511558`, `88.10%` on `n = 2000`) until re-calibration rollout |
| **Layer 3 Active Semantic Verification** | **Telemetry Ready / Fallback Active** (`fallback_rate = 1.0`, `asr_rate = 0.0`) | Live local Whisper ASR (`faster-whisper`) | Install `faster-whisper` + cached Whisper model weights (`tiny.en`) |

### Exact Remaining Blockers Before Claiming a Production 90+ Detection Score
1. **Production Promotion & Threshold Recalibration:** Stage 3 fine-tuning raises `n = 2,000` held-out accuracy from `88.10%` to **`90.60%`** (`p = 0.000239`) and degraded raw held-out accuracy from `90.74%` to **`93.98%`** (`p = 0.000394`), but requires updating deployed `calibration.json` / UI risk-band thresholds (`0.511558 -> 0.803892` at `T = 1.5764`) before swapping production `ml/artifacts/veritas_model_int8.onnx`.
2. **External Raw Audio Scope in Workspace (`n = 23` test clips / `8` groups):** While `feature_cache/test_w2_cw6_a0_s42_n2000_d26293db4c.npz` provides `2,000` independent held-out clips, raw `ASVspoof2021_LA_eval` `.flac` audio resides outside the workspace, so raw `ffmpeg`/reverb `cleaned/test` segments (`540` / `864`) come from `23` clips across `8` groups.
3. **Layer 3 ASR Unavailable Locally:** `faster-whisper` and Whisper `tiny.en` weights are not installed locally (`asr_invocations = 0`, `fallback_rate = 1.0`).
4. **Simulated Neural Enhancers (`enhance_dns64_sim` / `enhance_deepfilternet3_sim`):** Should be verified against real neural denoiser binaries on held-out multi-speaker audio.
