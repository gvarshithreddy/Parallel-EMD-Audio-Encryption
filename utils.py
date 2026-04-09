import numpy as np
import hashlib
import os
import signal
from PyEMD import EMD
from typing import Tuple

# ---------- Constants ----------
S = 1 << 60
WARMUP = 25_000                   # warmup iterations for deep chaotic attractor
FIXED_POINT_SCALE = 10**16
SAMPLE_DTYPE = np.int16
_CHAOTIC_ITERS_PER_BLOCK = 16     # chaotic iterations accumulated per hash block
_KDF_ROUNDS = 3                   # key derivation rounds

# ================================================================
#  EMD helper
# ================================================================

def emd_worker(args):
    segment, emd_iter, idx = args
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if np.all(segment == segment[0]) or np.any(np.isnan(segment)):
            return idx, np.zeros((0, len(segment))), segment

        emd = EMD()
        emd.FIXE_H = emd_iter
        imfs = emd.emd(segment)

        if imfs.ndim == 1:
            return idx, np.zeros((0, len(segment))), imfs
        return idx, imfs[:-1, :], imfs[-1, :]
    except Exception:
        return idx, np.zeros((0, len(segment))), segment

# ================================================================
#  Key derivation
# ================================================================

def derive_key_sha3_512(password: str, salt: bytes = None) -> Tuple[bytes, bytes]:
    """Iterative SHA3-512 key derivation with salt."""
    if salt is None:
        salt = os.urandom(16)
    # Multi-round hashing for better key mixing
    key = salt + password.encode('utf-8')
    for _ in range(_KDF_ROUNDS):
        h = hashlib.sha3_512()
        h.update(key)
        h.update(salt)
        key = h.digest()
    return key, salt

# ================================================================
#  Chaotic-map helpers (fixed-point arithmetic)
# ================================================================

def _logistic_step(x: int, r: int) -> int:
    """Single logistic map iteration: x_{n+1} = r*x*(S-x) / S^2"""
    return (r * x * (S - x)) // (S * S)

def _sine_step(x: int, r: int) -> int:
    """Single sine map iteration: x_{n+1} = |mu * sin(pi * x)|"""
    x_f = float(x) / S
    mu_f = float(r) / S
    return int(np.abs(mu_f * np.sin(np.pi * x_f)) * S) % S

def _chaotic_step(x: int, r: int, mapname: str) -> int:
    if mapname == "logistic":
        return _logistic_step(x, r)
    else:
        return _sine_step(x, r)

def _warmup_chaotic(x0: int, r: int, mapname: str) -> int:
    """Run WARMUP iterations to reach the deep chaotic attractor."""
    x = x0
    for _ in range(WARMUP):
        x = _chaotic_step(x, r, mapname)
        if x <= 0 or x >= S:
            x = (x0 ^ r) % (S - 2) + 1
    return x

# ================================================================
#  Per-stream seed (domain separation)
# ================================================================

def per_stream_seed(base_hash: bytes, mapname: str, row_idx: int, imf_idx: int) -> bytes:
    h = hashlib.sha3_512()
    h.update(base_hash)
    ctx = f"m={mapname}|r={row_idx}|i={imf_idx}".encode('utf-8')
    h.update(ctx)
    return h.digest()

# ================================================================
#  Keystream generation  (chaotic map + SHA3 block hashing)
# ================================================================

def keystream_for_map(mapname: str, base_hash: bytes,
                      row_idx: int, imf_idx: int, length: int) -> np.ndarray:
    """
    Generate a cryptographically-strong keystream seeded by chaotic maps.

    Construction (per output block):
        1.  Accumulate _CHAOTIC_ITERS_PER_BLOCK raw chaotic states.
        2.  Inner hash  = SHA3-256(block_counter || accumulated_states)
        3.  Outer hash  = SHA3-512(seed || block_counter || inner_hash)
        4.  Append outer hash digest (64 bytes) to output.

    The double-hash provides two layers of whitening:
    - Inner SHA3-256 destroys any bias in chaotic states
    - Outer SHA3-512 mixes in the unique seed for domain separation
    """
    seed = per_stream_seed(base_hash, mapname, row_idx, imf_idx)
    blocks = [int.from_bytes(seed[i:i+8], 'big') for i in range(0, 64, 8)]

    # Derive chaotic parameters from seed
    if mapname == "logistic":
        r_base = int(3.99999 * S)
        r_variation = ((blocks[0] ^ blocks[1]) % int(0.00001 * S))
        r = r_base + r_variation
        x0 = (blocks[2] ^ blocks[3]) % (S - 2) + 1
    else:
        mu_base = int(0.999 * S)
        mu_variation = ((blocks[4] ^ blocks[5]) % int(0.001 * S))
        r = mu_base + mu_variation
        x0 = (blocks[6] ^ blocks[7]) % (S - 2) + 1

    # --- WARMUP: reach the deep chaotic attractor ---
    x = _warmup_chaotic(x0, r, mapname)

    # --- Generate keystream blocks ---
    out = bytearray()
    block_num = 0
    while len(out) < length:
        # Accumulate chaotic state across multiple iterations
        state_buf = block_num.to_bytes(8, 'big')
        for _ in range(_CHAOTIC_ITERS_PER_BLOCK):
            x = _chaotic_step(x, r, mapname)
            if x <= 0 or x >= S:
                x = (x0 ^ r ^ block_num) % (S - 2) + 1
            state_buf += x.to_bytes(8, 'big')

        # Inner hash: whiten accumulated chaotic states
        inner = hashlib.sha3_256(state_buf).digest()

        # Outer hash: mix seed + counter + inner for domain separation
        h = hashlib.sha3_512()
        h.update(seed)
        h.update(block_num.to_bytes(8, 'big'))
        h.update(inner)
        out.extend(h.digest())
        block_num += 1

    return np.frombuffer(bytes(out[:length]), dtype=np.uint8)

# ================================================================
#  XOR encryption / decryption
# ================================================================

def xor_with_keystream_int(samples_int: np.ndarray, k8: np.ndarray) -> np.ndarray:
    """XOR int16 samples with a uint8 keystream."""
    sample_bytes = samples_int.view(np.uint8)
    ks_len_needed = len(sample_bytes)

    if len(k8) < ks_len_needed:
        k8 = np.tile(k8, (ks_len_needed // len(k8) + 1))[:ks_len_needed]
    else:
        k8 = k8[:ks_len_needed]

    xored = np.bitwise_xor(sample_bytes, k8)
    return xored.view(np.int16)

# ================================================================
#  Parallel batch worker (encrypt / decrypt one segment's IMFs)
# ================================================================

def process_batch_worker(args):
    imfs_row, base_hash, row_idx, is_decrypt, scale_factors_row = args
    info = np.iinfo(SAMPLE_DTYPE)
    processed_row, new_scales = [], []

    for j in range(imfs_row.shape[0]):
        imf_data = imfs_row[j, :]

        if not is_decrypt:
            imf_max = np.max(np.abs(imf_data)) or 1.0
            imf_int = np.clip(
                np.rint((imf_data / imf_max) * info.max),
                info.min, info.max
            ).astype(SAMPLE_DTYPE)
            new_scales.append(imf_max)
        else:
            imf_int = imf_data
            imf_max = scale_factors_row[j]

        # Keystream length = number of bytes in the int16 array
        ks_length = len(imf_int) * 2

        mod = j % 3
        if mod == 0:
            k8 = keystream_for_map("logistic", base_hash, row_idx, j, ks_length)
        elif mod == 1:
            k8 = keystream_for_map("sine", base_hash, row_idx, j, ks_length)
        else:
            # Combine two independent maps
            ks_log = keystream_for_map("logistic", base_hash, row_idx, j, ks_length)
            ks_sin = keystream_for_map("sine", base_hash, row_idx, j, ks_length)
            k8 = np.bitwise_xor(ks_log, ks_sin)

        res_int = xor_with_keystream_int(imf_int, k8)
        processed_row.append(
            (res_int.astype(np.float64) / info.max) * imf_max
            if is_decrypt else res_int
        )

    return row_idx, np.array(processed_row), new_scales
