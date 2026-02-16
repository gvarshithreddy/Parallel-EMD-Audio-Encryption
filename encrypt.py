import numpy as np
import soundfile as sf
import pickle, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from utils import emd_worker, process_batch_worker, derive_key_sha3_512

MAX_WORKERS = max(1, (os.cpu_count() or 4) - 1)

def encrypt(input_path, output_path, password, segment_length):
    PASSWORD = password if password else "mysuperpw"
    SEGMENT_LENGTH = segment_length if segment_length else 4096
    samples, sr = sf.read(input_path)
    if samples.ndim > 1: samples = np.mean(samples, axis=1)
    
    orig_len = len(samples)
    max_abs = np.max(np.abs(samples)) or 1.0
    samples /= max_abs

    num_rows = int(np.ceil(orig_len / SEGMENT_LENGTH))
    padded = np.zeros(num_rows * SEGMENT_LENGTH)
    padded[:orig_len] = samples
    mat = padded.reshape(num_rows, SEGMENT_LENGTH)

    base_hash, salt = derive_key_sha3_512(PASSWORD)
    all_imfs, residues = [None]*num_rows, [None]*num_rows

    print(f"🚀 Starting EMD on {num_rows} segments...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as exe:
        futs = [exe.submit(emd_worker, (mat[i], 10, i)) for i in range(num_rows)]
        for f in as_completed(futs):
            idx, imfs, res = f.result()
            all_imfs[idx], residues[idx] = imfs, res

    print("🔐 Encrypting IMFs...")
    enc_imfs, scales = [None]*num_rows, [None]*num_rows
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as exe:
        futs = [exe.submit(process_batch_worker, (all_imfs[i], base_hash, i, False, [])) for i in range(num_rows)]
        for f in as_completed(futs):
            idx, data, sc = f.result()
            enc_imfs[idx], scales[idx] = data, sc

    with open(output_path, 'wb') as f:
        pickle.dump({'imfs': enc_imfs, 'residues': residues, 'salt': salt, 
                     'scales': scales, 'sr': sr, 'orig_len': orig_len, 'max_abs': max_abs}, f)
    print(f"✅ Saved to {output_path}")

if __name__ == "__main__":
    encrypt()