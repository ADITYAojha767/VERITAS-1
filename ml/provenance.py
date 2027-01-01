"""Optional offline provenance & integrity attestation helper for VERITAS (Ed25519 + Reed-Solomon).

IMPORTANT SECURITY & FORENSIC FRAMING:
- A valid Ed25519 + Reed-Solomon attestation proves ONLY byte/content integrity and cryptographic
  signer accountability for an audio payload + bound manifest across noisy/lossy transport.
- A valid signature does NOT prove semantic truthfulness, live speaker presence, or immunity to
  AI resynthesis, voice conversion, or acoustic recapture (playing signed audio into a microphone).
- Unsigned clips receive status="unsigned" and fall back exclusively to acoustic/prosody forensics.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone
from typing import Any

PROVENANCE_CAVEAT = (
    "Integrity & signer accountability ONLY: a valid Ed25519 + Reed-Solomon attestation proves "
    "bit-level payload integrity and key-holder accountability across transport. It does NOT "
    "establish semantic truthfulness, live speaker presence, or immunity to resynthesis, "
    "voice conversion, or acoustic recapture."
)

# --- Pure-Python RFC 8032 Ed25519 Primitives ---
_Q = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = -121665 * pow(121666, _Q - 2, _Q) % _Q
_I = pow(2, (_Q - 1) // 4, _Q)


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_D * y * y + 1, _Q - 2, _Q) % _Q
    x = pow(xx, (_Q + 3) // 8, _Q)
    if (x * x - xx) % _Q != 0:
        x = (x * _I) % _Q
    if x % 2 != 0:
        x = _Q - x
    return x


_BY = 4 * pow(5, _Q - 2, _Q) % _Q
_BX = _xrecover(_BY)
_B = (_BX % _Q, _BY % _Q, 1, (_BX * _BY) % _Q)


def _ed_add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _Q
    b = ((y1 + x1) * (y2 + x2)) % _Q
    c = (t1 * 2 * _D * t2) % _Q
    d = (z1 * 2 * z2) % _Q
    e = b - a
    f = d - c
    g = d + c
    h = b + a
    return ((e * f) % _Q, (g * h) % _Q, (f * g) % _Q, (e * h) % _Q)


def _ed_double(p: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return _ed_add(p, p)


def _ed_scalarmult(p: tuple[int, int, int, int], e: int) -> tuple[int, int, int, int]:
    q = (0, 1, 1, 0)
    cur = p
    k = e
    while k > 0:
        if k & 1:
            q = _ed_add(q, cur)
        cur = _ed_double(cur)
        k >>= 1
    return q


def _ed_encodepoint(p: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = p
    zi = pow(z, _Q - 2, _Q)
    x = (x * zi) % _Q
    y = (y * zi) % _Q
    bits = y | ((x & 1) << 255)
    return bits.to_bytes(32, "little")


def _ed_decodepoint(s: bytes) -> tuple[int, int, int, int] | None:
    if len(s) != 32:
        return None
    y_plus = int.from_bytes(s, "little")
    y = y_plus & ((1 << 255) - 1)
    x_sign = (y_plus >> 255) & 1
    if y >= _Q:
        return None
    u = (y * y - 1) % _Q
    v = (_D * y * y + 1) % _Q
    v3 = pow(v, 3, _Q)
    v7 = pow(v, 7, _Q)
    x = (u * v3 * pow((u * v7) % _Q, (_Q - 5) // 8, _Q)) % _Q
    vx2 = (v * x * x) % _Q
    if vx2 == (-u) % _Q:
        x = (x * _I) % _Q
    elif vx2 != u:
        return None
    if x == 0 and x_sign == 1:
        return None
    if (x & 1) != x_sign:
        x = _Q - x
    return (x, y, 1, (x * y) % _Q)


def _ed_secret_expand(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError("Ed25519 private seed must be exactly 32 bytes")
    h = hashlib.sha512(seed).digest()
    a = bytearray(h[:32])
    a[0] &= 248
    a[31] &= 63
    a[31] |= 64
    return int.from_bytes(bytes(a), "little"), h[32:]


def generate_ed25519_keypair(seed: bytes | None = None) -> tuple[bytes, bytes]:
    """Generate an RFC 8032 Ed25519 (private_seed_32b, public_key_32b) pair."""
    sk_seed = bytes(seed) if seed is not None else secrets.token_bytes(32)
    a, _ = _ed_secret_expand(sk_seed)
    pk = _ed_encodepoint(_ed_scalarmult(_B, a))
    return sk_seed, pk


def ed25519_sign(private_seed: bytes, message: bytes) -> bytes:
    """Sign message using an RFC 8032 32-byte Ed25519 private seed, returning 64-byte signature."""
    a, prefix = _ed_secret_expand(private_seed)
    pk = _ed_encodepoint(_ed_scalarmult(_B, a))
    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    big_r = _ed_encodepoint(_ed_scalarmult(_B, r))
    k = int.from_bytes(hashlib.sha512(big_r + pk + message).digest(), "little") % _L
    s = (r + k * a) % _L
    return big_r + s.to_bytes(32, "little")


def ed25519_verify(public_key: bytes, message: bytes, signature: bytes) -> bool:
    """Verify an RFC 8032 64-byte Ed25519 signature against 32-byte public_key."""
    if len(public_key) != 32 or len(signature) != 64:
        return False
    a_pt = _ed_decodepoint(public_key)
    r_pt = _ed_decodepoint(signature[:32])
    if a_pt is None or r_pt is None:
        return False
    s_val = int.from_bytes(signature[32:], "little")
    if s_val >= _L:
        return False
    k = int.from_bytes(hashlib.sha512(signature[:32] + public_key + message).digest(), "little") % _L
    sb = _ed_scalarmult(_B, s_val)
    r_plus_ka = _ed_add(r_pt, _ed_scalarmult(a_pt, k))
    return hmac.compare_digest(_ed_encodepoint(sb), _ed_encodepoint(r_plus_ka))


# --- Pure-Python Systematic GF(256) Reed-Solomon FEC (prim=0x11D) ---
_GF_EXP = [0] * 512
_GF_LOG = [0] * 256
_x_val = 1
for _idx in range(255):
    _GF_EXP[_idx] = _x_val
    _GF_LOG[_x_val] = _idx
    _x_val <<= 1
    if _x_val & 0x100:
        _x_val ^= 0x11D
for _idx in range(255, 512):
    _GF_EXP[_idx] = _GF_EXP[_idx - 255]


def _gf_mul(x: int, y: int) -> int:
    if x == 0 or y == 0:
        return 0
    return _GF_EXP[_GF_LOG[x] + _GF_LOG[y]]


def _gf_div(x: int, y: int) -> int:
    if y == 0:
        raise ZeroDivisionError("GF(256) division by zero")
    if x == 0:
        return 0
    return _GF_EXP[(_GF_LOG[x] + 255 - _GF_LOG[y]) % 255]


def _gf_pow(x: int, power: int) -> int:
    return _GF_EXP[(_GF_LOG[x] * power) % 255]


def _gf_poly_scale(p: list[int], x: int) -> list[int]:
    return [_gf_mul(c, x) for c in p]


def _gf_poly_add(p: list[int], q: list[int]) -> list[int]:
    r = [0] * max(len(p), len(q))
    for i in range(len(p)):
        r[i + len(r) - len(p)] = p[i]
    for i in range(len(q)):
        r[i + len(r) - len(q)] ^= q[i]
    return r


def _gf_poly_mul(p: list[int], q: list[int]) -> list[int]:
    r = [0] * (len(p) + len(q) - 1)
    for j in range(len(q)):
        for i in range(len(p)):
            r[i + j] ^= _gf_mul(p[i], q[j])
    return r


def _gf_poly_eval(poly: list[int], x: int) -> int:
    y = poly[0]
    for c in poly[1:]:
        y = _gf_mul(y, x) ^ c
    return y


def _rs_generator_poly(nsym: int) -> list[int]:
    g = [1]
    for i in range(nsym):
        g = _gf_poly_mul(g, [1, _gf_pow(2, i)])
    return g


def rs_encode(data: bytes, nsym: int = 16) -> bytes:
    """Encode data (<= 255 - nsym bytes) with systematic Reed-Solomon FEC parity symbols."""
    if nsym <= 0 or len(data) + nsym > 255:
        raise ValueError(f"Block size len(data)={len(data)} + nsym={nsym} must fit in GF(256) codeword (<=255)")
    gen = _rs_generator_poly(nsym)
    msg_out = list(data) + [0] * nsym
    for i in range(len(data)):
        coef = msg_out[i]
        if coef != 0:
            for j in range(1, len(gen)):
                msg_out[i + j] ^= _gf_mul(gen[j], coef)
    msg_out[: len(data)] = list(data)
    return bytes(msg_out)


def rs_decode(codeword: bytes, nsym: int = 16) -> tuple[bytes, int]:
    """Decode and repair up to floor(nsym/2) symbol errors, returning (payload, n_repaired)."""
    if len(codeword) <= nsym or len(codeword) > 255:
        raise ValueError("Invalid Reed-Solomon codeword length")
    msg = list(codeword)
    synd = [_gf_poly_eval(msg, _gf_pow(2, i)) for i in range(nsym)]
    if max(synd) == 0:
        return bytes(msg[:-nsym]), 0

    # Berlekamp-Massey error locator polynomial
    err_loc = [1]
    old_loc = [1]
    for i in range(nsym):
        delta = synd[i]
        for j in range(1, len(err_loc)):
            delta ^= _gf_mul(err_loc[-(j + 1)], synd[i - j])
        old_loc.append(0)
        if delta != 0:
            if len(old_loc) > len(err_loc):
                new_loc = _gf_poly_scale(old_loc, delta)
                old_loc = _gf_poly_scale(err_loc, _gf_div(1, delta))
                err_loc = new_loc
            err_loc = _gf_poly_add(err_loc, _gf_poly_scale(old_loc, delta))

    errs = len(err_loc) - 1
    if errs * 2 > nsym:
        raise ValueError("Too many corrupted symbols to recover with Reed-Solomon")

    # Chien search: err_loc[::-1] has roots at X_k = 2^i where pos = msg_len - 1 - i
    err_pos: list[int] = []
    msg_len = len(msg)
    rev_loc = list(reversed(err_loc))
    for i in range(msg_len):
        if _gf_poly_eval(rev_loc, _gf_pow(2, i)) == 0:
            err_pos.append(msg_len - 1 - i)
    if len(err_pos) != errs:
        raise ValueError("Could not locate all Reed-Solomon error positions")

    # Forney algorithm: Omega(z) = (S(z) * Lambda(z)) mod z^nsym; Y_k = Omega(X_k^-1) / Lambda'(X_k^-1)
    err_eval = _gf_poly_mul(synd[::-1], err_loc)[-nsym:]
    deg = len(err_loc) - 1
    err_loc_prime = [c for idx, c in enumerate(err_loc[:-1]) if (deg - idx) % 2 == 1]
    # Note: formalize odd terms shifted down by 1 -> in GF(2^m), evaluate formal derivative sum_{odd k} c_k z^{k-1}
    d_coeffs = [0] * max(1, deg)
    for idx, c in enumerate(err_loc[:-1]):
        pwr = deg - idx
        if pwr % 2 == 1:
            # new power is pwr - 1 -> position in d_coeffs (len=deg, max power deg-1) is (deg - 1) - (pwr - 1) = idx
            d_coeffs[idx] = c

    for pos in err_pos:
        x_k = _gf_pow(2, msg_len - 1 - pos)
        xi_inv = _gf_div(1, x_k)
        y_err = _gf_poly_eval(err_eval, xi_inv)
        denom = _gf_poly_eval(d_coeffs, xi_inv)
        if denom == 0:
            raise ValueError("Reed-Solomon Forney denominator zero")
        msg[pos] ^= _gf_mul(x_k, _gf_div(y_err, denom))

    verify_synd = [_gf_poly_eval(msg, _gf_pow(2, i)) for i in range(nsym)]
    if max(verify_synd) != 0:
        raise ValueError("Reed-Solomon error correction verification failed")

    return bytes(msg[:-nsym]), len(err_pos)


# --- Content-Bound Audio Attestation API ---
def compute_audio_digest(audio_bytes: bytes) -> str:
    """Compute canonical SHA-256 hex digest over raw audio bytes."""
    return hashlib.sha256(audio_bytes).hexdigest()


def _canonical_json_bytes(obj: dict[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def create_provenance_envelope(
    audio_bytes: bytes,
    private_seed: bytes,
    *,
    key_id: str = "veritas-dev-key-1",
    metadata: dict[str, Any] | None = None,
    nsym: int = 16,
) -> dict[str, Any]:
    """Create a content-bound Ed25519 + Reed-Solomon integrity attestation for an audio clip."""
    _, public_key = generate_ed25519_keypair(seed=private_seed)
    audio_sha256 = compute_audio_digest(audio_bytes)
    clean_meta = dict(metadata or {})
    manifest = {
        "key_id": str(key_id),
        "audio_sha256": audio_sha256,
        "byte_length": len(audio_bytes),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": clean_meta,
    }
    manifest_bytes = _canonical_json_bytes(manifest)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    sig = ed25519_sign(private_seed, manifest_bytes)

    # Pack compact binary attestation token inside Reed-Solomon FEC (audio_sha[32] + manifest_sha[32] + sig[64] = 128 bytes)
    compact_token = (
        bytes.fromhex(audio_sha256)
        + bytes.fromhex(manifest_sha256)
        + sig
    )
    rs_packet = rs_encode(compact_token, nsym=nsym)

    return {
        "version": 1,
        "algorithm": f"Ed25519+RS({len(rs_packet)},{len(compact_token)})",
        "key_id": str(key_id),
        "public_key_b64": base64.b64encode(public_key).decode("ascii"),
        "audio_sha256": audio_sha256,
        "manifest_sha256": manifest_sha256,
        "manifest": manifest,
        "signature_b64": base64.b64encode(sig).decode("ascii"),
        "rs_fec_envelope_b64": base64.b64encode(rs_packet).decode("ascii"),
        "rs_nsym": int(nsym),
        "integrity_only": True,
        "caveat": PROVENANCE_CAVEAT,
    }


def verify_provenance_envelope(
    envelope: dict[str, Any] | None,
    audio_bytes: bytes,
    *,
    expected_public_key: bytes | None = None,
) -> dict[str, Any]:
    """Verify an audio clip against an optional Ed25519 + Reed-Solomon provenance envelope.

    Distinguishes unsigned clips from validly signed clips and survives transport byte errors
    up to floor(rs_nsym / 2) bytes inside the FEC token without accepting forged/corrupted clips.
    """
    actual_sha256 = compute_audio_digest(audio_bytes)
    if envelope is None:
        return {
            "present": False,
            "verified": False,
            "status": "unsigned",
            "actual_audio_sha256": actual_sha256,
            "rs_errors_corrected": 0,
            "integrity_only": True,
            "caveat": PROVENANCE_CAVEAT,
            "detail": "No cryptographic provenance envelope attached (unsigned clip).",
        }

    if not isinstance(envelope, dict):
        return {
            "present": True,
            "verified": False,
            "status": "malformed_envelope",
            "actual_audio_sha256": actual_sha256,
            "rs_errors_corrected": 0,
            "integrity_only": True,
            "caveat": PROVENANCE_CAVEAT,
            "detail": "Malformed provenance envelope.",
        }

    rs_repaired = 0
    nsym = int(envelope.get("rs_nsym") or 16)
    token_audio_sha: str | None = None
    token_manifest_sha: str | None = None
    token_sig: bytes | None = None

    rs_b64 = envelope.get("rs_fec_envelope_b64")
    if isinstance(rs_b64, str) and rs_b64:
        try:
            codeword = base64.b64decode(rs_b64)
            raw_token, rs_repaired = rs_decode(codeword, nsym=nsym)
            if len(raw_token) != 128:
                raise ValueError("Unexpected decoded RS token size")
            token_audio_sha = raw_token[:32].hex()
            token_manifest_sha = raw_token[32:64].hex()
            token_sig = raw_token[64:128]
        except Exception as exc:
            return {
                "present": True,
                "verified": False,
                "status": "corrupted_unrecoverable",
                "actual_audio_sha256": actual_sha256,
                "rs_errors_corrected": 0,
                "integrity_only": True,
                "caveat": PROVENANCE_CAVEAT,
                "detail": f"Reed-Solomon decoding failed: {exc}",
            }

    manifest = envelope.get("manifest")
    if not isinstance(manifest, dict):
        return {
            "present": True,
            "verified": False,
            "status": "malformed_manifest",
            "actual_audio_sha256": actual_sha256,
            "rs_errors_corrected": rs_repaired,
            "integrity_only": True,
            "caveat": PROVENANCE_CAVEAT,
            "detail": "Missing bound manifest in provenance envelope.",
        }

    manifest_bytes = _canonical_json_bytes(manifest)
    computed_manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    # Check content binding against both manifest.audio_sha256 and FEC-recovered token digest
    claimed_audio_sha = str(manifest.get("audio_sha256") or "")
    if token_audio_sha is not None and not hmac.compare_digest(token_audio_sha, actual_sha256):
        return {
            "present": True,
            "verified": False,
            "status": "digest_mismatch",
            "actual_audio_sha256": actual_sha256,
            "expected_audio_sha256": token_audio_sha,
            "rs_errors_corrected": rs_repaired,
            "integrity_only": True,
            "caveat": PROVENANCE_CAVEAT,
            "detail": "Audio payload SHA-256 does not match signed FEC digest.",
        }
    if not hmac.compare_digest(claimed_audio_sha, actual_sha256):
        return {
            "present": True,
            "verified": False,
            "status": "digest_mismatch",
            "actual_audio_sha256": actual_sha256,
            "expected_audio_sha256": claimed_audio_sha,
            "rs_errors_corrected": rs_repaired,
            "integrity_only": True,
            "caveat": PROVENANCE_CAVEAT,
            "detail": "Audio payload SHA-256 does not match manifest digest.",
        }
    if token_manifest_sha is not None and not hmac.compare_digest(token_manifest_sha, computed_manifest_sha):
        return {
            "present": True,
            "verified": False,
            "status": "manifest_mismatch",
            "actual_audio_sha256": actual_sha256,
            "rs_errors_corrected": rs_repaired,
            "integrity_only": True,
            "caveat": PROVENANCE_CAVEAT,
            "detail": "Canonical manifest digest mismatch.",
        }

    try:
        pub_key = (
            bytes(expected_public_key)
            if expected_public_key is not None
            else base64.b64decode(str(envelope.get("public_key_b64") or ""))
        )
        sig_bytes = token_sig if token_sig is not None else base64.b64decode(str(envelope.get("signature_b64") or ""))
    except Exception:
        return {
            "present": True,
            "verified": False,
            "status": "invalid_signature",
            "actual_audio_sha256": actual_sha256,
            "rs_errors_corrected": rs_repaired,
            "integrity_only": True,
            "caveat": PROVENANCE_CAVEAT,
            "detail": "Malformed Ed25519 key or signature encoding.",
        }

    sig_ok = ed25519_verify(pub_key, manifest_bytes, sig_bytes)
    if not sig_ok:
        return {
            "present": True,
            "verified": False,
            "status": "invalid_signature",
            "actual_audio_sha256": actual_sha256,
            "rs_errors_corrected": rs_repaired,
            "integrity_only": True,
            "caveat": PROVENANCE_CAVEAT,
            "detail": "Ed25519 signature verification failed (wrong key or tampered signature/manifest).",
        }

    return {
        "present": True,
        "verified": True,
        "status": "attested_valid",
        "key_id": manifest.get("key_id") or envelope.get("key_id"),
        "algorithm": envelope.get("algorithm", "Ed25519+RS"),
        "actual_audio_sha256": actual_sha256,
        "manifest_sha256": computed_manifest_sha,
        "rs_errors_corrected": rs_repaired,
        "integrity_only": True,
        "caveat": PROVENANCE_CAVEAT,
        "detail": (
            f"Valid Ed25519 attestation verified (Reed-Solomon repaired {rs_repaired} corrupted byte(s)). "
            "Proves integrity & signer accountability only."
        )
        if rs_repaired > 0
        else "Valid Ed25519 attestation verified. Proves integrity & signer accountability only.",
    }
