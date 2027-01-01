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
| **Verification Gate** | `43 passed, 0 failed, 0 skipped` (`33 subtests passed` in `126.89s`); `node --check frontend/app.js` & `frontend/report.js` passed |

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

## 5. Grounded Readiness Scorecard & Remaining Blockers to a True 90+ Score

| Readiness Dimension | Current Measured Status | Target for True 90+ | Gap / Blocker |
| :--- | :--- | :--- | :--- |
| **Engineering, Runtime & Security Hardening** | **Ready** (`43/43` pytest pass; WebSocket backpressure/chunk caps, bounded ring buffers, deterministic TTL cleanup, path traversal/upload guards) | Zero regressions under load & hardened API boundaries | Keep CI running with `NO_PROXY=127.0.0.1,localhost` on Windows sandboxes |
| **ONNX Runtime & Explainability Parity** | **Ready** (`1.000` FP32/INT8 agreement across `13` & `26` pairs; `max_diff = 0.0007`; zero `.pt` dependencies in `ml/explain.py`) | Strict parity without PyTorch runtime | Maintain `num_threads=1` for deterministic benchmarks |
| **Offline Provenance & Caveat Framing** | **Ready** (RFC 8032 Ed25519 + Reed–Solomon transport repair + negative controls + UI/PDF disclaimers) | Signed integrity attestation + strict framing | External `cryptography`/`nacl` libs optional; current pure-Python path verified |
| **Codec Generalization (Single-Hop)** | **Partial** (`13/13` retention / `84.6%` acc on `mp3`, `aac`, `ogg`, `opus`) | `≥ 90%` accuracy on held-out multi-speaker codec sets | Sample size `n = 13` (Wilson CI spans `57.8%–95.7%`), and two procedural test clips misclassify |
| **Telephony, 8 kHz, Reverb, DNS64-sim & Multi-Gen** | **Below 90+ Target** (`61.5%–69.2%` accuracy on `resample_8k_to_16k`, `reverb_rt60_400ms`, `telephony`, `enhance_dns64_sim`, `transcode_chain_multi`) | `≥ 90%` accuracy with narrow 95% CIs (`n ≥ 500`) | Model/calibration sensitivity to narrowband attenuation, room RT60 `400 ms`, high-frequency denoiser stripping, and two-hop compression (`mp3 -> opus`) |
| **Layer 3 Active Semantic Verification** | **Fallback Only** (`acoustic_cadence_fallback`) | Live local Whisper ASR (`faster-whisper` or `openai-whisper`) | Neither Whisper package is installed in `.venv` |

### Exact Remaining Blockers Before Claiming a True 90+ Detection Score
1. **Small & Imbalanced Local Evaluation Set (`n = 13`):** The repository `samples/` directory holds only `1` genuine sample (`sample_human_like.wav`), `10` EdgeTTS neural spoof clips, and `2` synthetic fixture clips (`sample_synthetic_like.wav`, `synthetic_test.wav`). Wilson 95% CIs (`[0.578, 0.957]`) are far too wide to substantiate a 90+ generalization claim without running a speaker-disjoint & codec-disjoint benchmark of `n ≥ 500+` real vs. multi-vocoder clips (e.g., ASVspoof2021 DF/LA + external genuine speech).
2. **Severe Degradation Under Narrowband, Reverberation, Denoising & Multi-Hop Transcoding:** Accuracy falls to `0.615` on `resample_8k_to_16k` and `reverb_rt60_400ms`, and `0.692` on `telephony`, `enhance_dns64_sim`, and `transcode_chain_multi` (`Δ risk` down to `-0.1318`). Also `noisy_15db` raises baseline genuine risk (`+0.2191` mean shift, flipping `sample_human_like.wav` false-positive risk upward). Re-training/fine-tuning with real `ffmpeg` codec + reverberation + neural denoiser augmentations is needed before raising narrowband/reverb accuracy above `90%`.
3. **Layer 3 ASR Unavailable Locally:** Without `faster-whisper` or `openai-whisper` installed, passive/challenge semantic challenge matching falls back to `acoustic_cadence_fallback` unless `transcript_hint` is supplied.
4. **Simulated Neural Enhancers:** `enhance_dns64_sim` and `enhance_deepfilternet3_sim` should be cross-checked against actual external DNS64 / DeepFilterNet3 inference outputs on held-out audio.
