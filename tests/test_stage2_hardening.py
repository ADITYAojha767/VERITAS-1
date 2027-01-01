"""Stage 2 verification tests: WebSocket backpressure/ring-buffer, TTL cleanup, and Ed25519+RS provenance."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import json
import os
import re
import socket
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import requests
import soundfile as sf
import uvicorn
import websockets

from backend.app import SessionLLRAggregator, create_app
from backend.pattern_memory import PatternMemoryConfig, PatternMemoryStore
from backend.report_pdf import build_forensic_pdf_bytes
from backend.security import BoundedAudioRingBuffer, EphemeralSandboxManager, SecurityConfig
from ml.extract_features import TARGET_SAMPLE_RATE
from ml.generate_test_sample import generate_human_like_clip
from ml.provenance import (
    PROVENANCE_CAVEAT,
    create_provenance_envelope,
    ed25519_sign,
    ed25519_verify,
    generate_ed25519_keypair,
    rs_decode,
    rs_encode,
    verify_provenance_envelope,
)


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
            raise RuntimeError("Stage 2 test server failed to start")
        yield base_url
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


class TestWebSocketAndTtlHardening(unittest.TestCase):
    def test_bounded_ring_buffer_and_aggregator_caps(self) -> None:
        rb = BoundedAudioRingBuffer(max_samples=32000)
        chunk = np.ones(8000, dtype=np.float32)
        for _ in range(50):
            rb.append(chunk)
        self.assertEqual(len(rb), 32000)

        oversized = np.ones(100000, dtype=np.float32) * 0.5
        rb.set(oversized)
        self.assertEqual(len(rb), 32000)
        self.assertTrue(np.allclose(rb.read(), 0.5))
        rb.clear()
        self.assertEqual(len(rb), 0)

        agg = SessionLLRAggregator(max_history=64)
        for i in range(250):
            agg.update(1.5 if i % 2 == 0 else 1.2)
        self.assertEqual(len(agg.active_llrs), 64)

    def test_deterministic_ttl_cleanup_uploads_and_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sandbox = EphemeralSandboxManager(tmpdir, ttl_seconds=120.0)
            up_old = sandbox.uploads_dir / "old_upload.wav"
            up_fresh = sandbox.uploads_dir / "fresh_upload.wav"
            rep_old = sandbox.reports_dir / "old_report.pdf"
            rep_fresh = sandbox.reports_dir / "fresh_report.pdf"
            for p in (up_old, up_fresh, rep_old, rep_fresh):
                p.write_bytes(b"test")

            now = time.time()
            os.utime(up_old, (now - 130.0, now - 130.0))
            os.utime(rep_old, (now - 125.0, now - 125.0))
            os.utime(up_fresh, (now - 10.0, now - 10.0))
            os.utime(rep_fresh, (now - 10.0, now - 10.0))

            removed = sandbox.sweep_expired(now=now)
            self.assertEqual(removed, 2)
            self.assertFalse(up_old.exists())
            self.assertFalse(rep_old.exists())
            self.assertTrue(up_fresh.exists())
            self.assertTrue(rep_fresh.exists())

    def test_ws_stream_concurrent_backpressure_rate_limit_and_chunk_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_cfg = SecurityConfig.from_env(
                runtime_dir=tmpdir,
                rate_limit_enabled=True,
            )
            cfg = SecurityConfig(
                runtime_dir=base_cfg.runtime_dir,
                allowed_origins=base_cfg.allowed_origins,
                max_upload_bytes=base_cfg.max_upload_bytes,
                max_audio_seconds=base_cfg.max_audio_seconds,
                temp_ttl_seconds=base_cfg.temp_ttl_seconds,
                rate_limit_enabled=True,
                inference_rpm=60,
                export_rpm=15,
                ws_messages_rpm=4,
                ws_max_concurrent=2,
            )
            store = PatternMemoryStore(
                PatternMemoryConfig(store_path=Path(tmpdir) / "patterns.json", supabase_url=None, supabase_key=None)
            )
            app = create_app(security_config=cfg, pattern_store=store)

            human = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
            pcm_b64 = base64.b64encode((np.clip(human, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()).decode("ascii")
            oversized_pcm = np.zeros(TARGET_SAMPLE_RATE * 17, dtype=np.int16)
            oversized_b64 = base64.b64encode(oversized_pcm.tobytes()).decode("ascii")

            with _running_server(app) as base_url:
                ws_url = base_url.replace("http://", "ws://") + "/ws/stream"

                async def _exercise_ws() -> None:
                    # 1. Concurrency cap: 2 active allowed, 3rd gets deterministic server_busy + close 1013
                    async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws1:
                        async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws2:
                            self.assertEqual(app.state.ws_active_connections, 2)
                            async with websockets.connect(ws_url, max_size=4 * 1024 * 1024) as ws3:
                                busy_msg = json.loads(await ws3.recv())
                                self.assertEqual(busy_msg["type"], "error")
                                self.assertEqual(busy_msg["code"], "server_busy")

                            # 2. Oversized chunk frame rejected cleanly without growing buffer
                            await ws1.send(json.dumps({"audio_b64": oversized_b64, "sample_rate": TARGET_SAMPLE_RATE}))
                            big_err = json.loads(await ws1.recv())
                            self.assertEqual(big_err["type"], "error")
                            self.assertEqual(big_err["code"], "chunk_too_large")

                            # 3. Rate limit backpressure after exceeding ws_messages_rpm=4
                            got_rate_limit = False
                            for idx in range(6):
                                await ws2.send(
                                    json.dumps({"audio_b64": pcm_b64, "sample_rate": TARGET_SAMPLE_RATE})
                                    if idx == 0
                                    else json.dumps({"type": "ping"})
                                )
                                reply = json.loads(await ws2.recv())
                                if reply.get("code") == "rate_limited":
                                    got_rate_limit = True
                                    break
                            self.assertTrue(got_rate_limit)

                    # Wait briefly for server finally block to decrement active count
                    for _ in range(20):
                        if app.state.ws_active_connections == 0:
                            break
                        await asyncio.sleep(0.05)
                    self.assertEqual(app.state.ws_active_connections, 0)

                asyncio.run(_exercise_ws())


class TestProvenanceAttestationAndCaveats(unittest.TestCase):
    def test_rfc8032_ed25519_vectors_and_rs_recovery(self) -> None:
        # RFC 8032 Section 7.1 TEST 1 (empty message)
        sk1 = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        expected_pk1 = bytes.fromhex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        expected_sig1 = bytes.fromhex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        )
        _, pk1 = generate_ed25519_keypair(seed=sk1)
        self.assertEqual(pk1, expected_pk1)
        sig1 = ed25519_sign(sk1, b"")
        self.assertEqual(sig1, expected_sig1)
        self.assertTrue(ed25519_verify(pk1, b"", sig1))

        # RFC 8032 Section 7.1 TEST 2 (1-byte message 0x72)
        sk2 = bytes.fromhex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
        expected_pk2 = bytes.fromhex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c")
        expected_sig2 = bytes.fromhex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        )
        _, pk2 = generate_ed25519_keypair(seed=sk2)
        self.assertEqual(pk2, expected_pk2)
        self.assertEqual(ed25519_sign(sk2, b"\x72"), expected_sig2)
        self.assertTrue(ed25519_verify(pk2, b"\x72", expected_sig2))

        # Reed-Solomon FEC repairs up to 8 corrupted bytes in a 144-byte block (nsym=16)
        payload = bytes(range(128))
        cw = bytearray(rs_encode(payload, nsym=16))
        for pos in (0, 11, 27, 45, 72, 99, 128, 143):
            cw[pos] ^= 0xA5
        recovered, n_fixed = rs_decode(bytes(cw), nsym=16)
        self.assertEqual(recovered, payload)
        self.assertEqual(n_fixed, 8)

    def test_provenance_positive_rs_transport_repair_and_negative_controls(self) -> None:
        clip = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
        buf = io.BytesIO()
        sf.write(buf, clip, TARGET_SAMPLE_RATE, format="WAV", subtype="PCM_16")
        audio_bytes = buf.getvalue()

        sk, pk = generate_ed25519_keypair(seed=b"veritas-stage2-test-key-seed-001")
        _wrong_sk, wrong_pk = generate_ed25519_keypair(seed=b"veritas-wrong-signer-seed-000002")

        env = create_provenance_envelope(audio_bytes, private_seed=sk, key_id="unit-key-1", metadata={"source": "mic"})
        res_clean = verify_provenance_envelope(env, audio_bytes, expected_public_key=pk)
        self.assertTrue(res_clean["verified"])
        self.assertEqual(res_clean["status"], "attested_valid")
        self.assertIn("signer accountability", res_clean["caveat"].lower())
        self.assertEqual(res_clean["caveat"], PROVENANCE_CAVEAT)

        # Simulate noisy transport corrupting 5 bytes inside the Reed-Solomon FEC envelope
        noisy_env = dict(env)
        rs_raw = bytearray(base64.b64decode(env["rs_fec_envelope_b64"]))
        for p in (3, 19, 55, 88, 130):
            rs_raw[p] ^= 0x5A
        noisy_env["rs_fec_envelope_b64"] = base64.b64encode(bytes(rs_raw)).decode("ascii")
        res_repaired = verify_provenance_envelope(noisy_env, audio_bytes, expected_public_key=pk)
        self.assertTrue(res_repaired["verified"])
        self.assertEqual(res_repaired["rs_errors_corrected"], 5)

        # Negative control 1: unsigned clip
        res_unsigned = verify_provenance_envelope(None, audio_bytes)
        self.assertFalse(res_unsigned["verified"])
        self.assertEqual(res_unsigned["status"], "unsigned")

        # Negative control 2: wrong signer public key
        res_wrong_key = verify_provenance_envelope(env, audio_bytes, expected_public_key=wrong_pk)
        self.assertFalse(res_wrong_key["verified"])
        self.assertEqual(res_wrong_key["status"], "invalid_signature")

        # Negative control 3: modified audio payload (single byte bit-flip)
        tampered_audio = bytearray(audio_bytes)
        tampered_audio[-5] ^= 0x01
        res_tampered_audio = verify_provenance_envelope(env, bytes(tampered_audio), expected_public_key=pk)
        self.assertFalse(res_tampered_audio["verified"])
        self.assertEqual(res_tampered_audio["status"], "digest_mismatch")

        # Negative control 4: corrupted manifest + unrecoverable (>8) RS errors
        tampered_manifest_env = dict(env)
        tampered_manifest_env["manifest"] = {**env["manifest"], "key_id": "forged-key"}
        res_tampered_manifest = verify_provenance_envelope(tampered_manifest_env, audio_bytes, expected_public_key=pk)
        self.assertFalse(res_tampered_manifest["verified"])

        unrecoverable_env = dict(env)
        bad_rs = bytearray(base64.b64decode(env["rs_fec_envelope_b64"]))
        for p in range(12):
            bad_rs[p] ^= 0xFF
        unrecoverable_env["rs_fec_envelope_b64"] = base64.b64encode(bytes(bad_rs)).decode("ascii")
        res_unrec = verify_provenance_envelope(unrecoverable_env, audio_bytes, expected_public_key=pk)
        self.assertFalse(res_unrec["verified"])
        self.assertEqual(res_unrec["status"], "corrupted_unrecoverable")

    def test_api_score_and_pdf_include_provenance_and_probe_caveats(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = SecurityConfig.from_env(runtime_dir=tmpdir, rate_limit_enabled=False)
            store = PatternMemoryStore(
                PatternMemoryConfig(store_path=Path(tmpdir) / "patterns.json", supabase_url=None, supabase_key=None)
            )
            app = create_app(security_config=cfg, pattern_store=store)

            clip = generate_human_like_clip(duration_sec=2.0, sample_rate=TARGET_SAMPLE_RATE)
            buf = io.BytesIO()
            sf.write(buf, clip, TARGET_SAMPLE_RATE, format="WAV", subtype="PCM_16")
            wav_bytes = buf.getvalue()
            wav_b64 = base64.b64encode(wav_bytes).decode("ascii")

            sk, _ = generate_ed25519_keypair(seed=b"veritas-stage2-api-seed-00000003")
            env = create_provenance_envelope(wav_bytes, private_seed=sk, key_id="api-test-key")

            with _running_server(app) as base_url:
                score_signed = requests.post(
                    f"{base_url}/api/score",
                    json={"filename": "signed.wav", "audio_b64": wav_b64, "provenance_envelope": env},
                    timeout=10.0,
                )
                self.assertEqual(score_signed.status_code, 200)
                body = score_signed.json()
                self.assertTrue(body["provenance"]["verified"])
                self.assertEqual(body["provenance"]["status"], "attested_valid")
                self.assertIn("covert-channel", body["diagnostic_caveat"])

                pdf_bytes = build_forensic_pdf_bytes(
                    {
                        "session_metadata": {
                            "generated_at_iso": "2027-01-01T00:00:00Z",
                            "input_source": "signed.wav",
                            "duration_sec": body["duration_sec"],
                            "sample_rate": TARGET_SAMPLE_RATE,
                            "native_sample_rate": TARGET_SAMPLE_RATE,
                            "hop_sec": 1.0,
                            "model_artifact": "veritas_model_int8.onnx",
                            "backend": "onnx_int8",
                            "calibration": {"temperature": body["temperature"], "spoof_alert_threshold": body["calibrated_threshold"]},
                        },
                        "verdict": {
                            "final_verdict": body["verdict"],
                            "overall_risk_score": body["risk_score"],
                            "tandem_rejected": False,
                            "trimmed_mean_llr": body["trimmed_mean_llr"],
                            "trimmed_p_spoof": body["risk_score"],
                            "active_voiced_windows": 1,
                            "silence_windows_gated": 0,
                        },
                        "layer1_acoustic": {"avg_inference_ms": 20.0, "windows": []},
                        "layer3_challenge_response": {"executed": False},
                        "provenance": body["provenance"],
                        "diagnostic_caveat": body["diagnostic_caveat"],
                    }
                )
                self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
                streams = re.findall(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.DOTALL)
                decoded_text = b""
                for st in streams:
                    try:
                        decoded_text += zlib.decompress(st)
                    except Exception:
                        decoded_text += st
                self.assertIn(b"Provenance Attestation", decoded_text)
                self.assertIn(b"covert-channel", decoded_text)

                report_html = requests.get(f"{base_url}/report", timeout=5.0)
                self.assertEqual(report_html.status_code, 200)
                self.assertIn("Provenance Attestation", report_html.text)
                self.assertIn("covert-channel", report_html.text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
