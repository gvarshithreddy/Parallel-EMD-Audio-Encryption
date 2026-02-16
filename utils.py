import numpy as np
import hashlib
import os
import signal
from PyEMD import EMD
from typing import Tuple

# ---------- Constants ----------
S = 1 << 60
WARMUP = 32
FIXED_POINT_SCALE = 10**16
SAMPLE_DTYPE = np.int16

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
    except Exception as e:
        return idx, np.zeros((0, len(segment))), segment

def derive_key_sha3_512(password: str, salt: bytes = None) -> Tuple[bytes, bytes]:
    if salt is None:
        salt = os.urandom(16)
    h = hashlib.sha3_512()
    h.update(salt)
    h.update(password.encode('utf-8'))
    return h.digest(), salt

def per_stream_seed(base_hash: bytes, mapname: str, row_idx: int, imf_idx: int) -> bytes:
    h = hashlib.sha3_512()
    h.update(base_hash)
    ctx = f"m={mapname}|r={row_idx}|i={imf_idx}".encode('utf-8')
    h.update(ctx)
    return h.digest()

def gen_logistic_seq(x0_fp: int, r_fp: int, length: int) -> np.ndarray:
    x = x0_fp
    for _ in range(WARMUP):
        x = (r_fp * x * (S - x)) // (S * S)
    results = np.empty(length, dtype=np.float64)
    for i in range(length):
        results[i] = x / S
        x = (r_fp * x * (S - x)) // (S * S)
        if x <= 0 or x >= S: x = (x0_fp + i) % S
    return results

def gen_sine_seq(x0_fp: int, mu_fp: int, length: int) -> np.ndarray:
    x_val = x0_fp
    mu_float = float(mu_fp) / S
    for _ in range(WARMUP):
        x_f = float(x_val) / S
        x_val = int(np.abs(mu_float * np.sin(np.pi * x_f)) * S) % S
    results = np.empty(length, dtype=np.float64)
    for i in range(length):
        results[i] = x_val / S
        x_f = float(x_val) / S
        x_val = int(np.abs(mu_float * np.sin(np.pi * x_f)) * S) % S
        if x_val == 0: x_val = (x0_fp + i) % S
    return results

def keystream_for_map(mapname: str, base_hash: bytes, row_idx: int, imf_idx: int, length: int) -> np.ndarray:
    seed = per_stream_seed(base_hash, mapname, row_idx, imf_idx)
    blocks = [int.from_bytes(seed[i:i+8], 'big') for i in range(0, 64, 8)]
    if mapname == "logistic":
        r = int(3.57 * S) + ((blocks[0] ^ blocks[1]) % int(0.43 * S))
        x0 = (blocks[2] ^ blocks[3]) % (S - 2) + 1
        seq = gen_logistic_seq(x0, r, length)
    else:
        mu = int(0.95 * S) + ((blocks[4] ^ blocks[5]) % int(0.05 * S))
        x0 = (blocks[6] ^ blocks[7]) % (S - 2) + 1
        seq = gen_sine_seq(x0, mu, length)
    return (np.floor(np.clip(seq, 0, 1) * FIXED_POINT_SCALE).astype(np.uint64) % 256).astype(np.uint8)

def xor_with_keystream_int(samples_int: np.ndarray, k8: np.ndarray) -> np.ndarray:
    k16 = (k8.astype(np.uint16) << 8) | k8.astype(np.uint16)
    return np.bitwise_xor(samples_int.view(np.uint16), k16).view(np.int16)

def process_batch_worker(args):
    imfs_row, base_hash, row_idx, is_decrypt, scale_factors_row = args
    info = np.iinfo(SAMPLE_DTYPE)
    processed_row, new_scales = [], []
    
    for j in range(imfs_row.shape[0]):
        imf_data = imfs_row[j, :]
        L = len(imf_data)
        
        if not is_decrypt:
            imf_max = np.max(np.abs(imf_data)) or 1.0
            imf_int = np.clip(np.rint((imf_data / imf_max) * info.max), info.min, info.max).astype(SAMPLE_DTYPE)
            new_scales.append(imf_max)
        else:
            imf_int = imf_data
            imf_max = scale_factors_row[j]

        mod = j % 3
        if mod == 0: k8 = keystream_for_map("logistic", base_hash, row_idx, j, L)
        elif mod == 1: k8 = keystream_for_map("sine", base_hash, row_idx, j, L)
        else: k8 = np.bitwise_xor(keystream_for_map("logistic", base_hash, row_idx, j, L), 
                                  keystream_for_map("sine", base_hash, row_idx, j, L))

        res_int = xor_with_keystream_int(imf_int, k8)
        processed_row.append((res_int.astype(np.float64) / info.max) * imf_max if is_decrypt else res_int)

    return row_idx, np.array(processed_row), new_scales