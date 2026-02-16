import numpy as np
import soundfile as sf
import pickle, os
from concurrent.futures import ProcessPoolExecutor, as_completed
from utils import process_batch_worker, derive_key_sha3_512

MAX_WORKERS = max(1, (os.cpu_count() or 4) - 1)

def decrypt(input_path, output_path, password):
    PASSWORD = password if password else "mysuperpw"
    with open(input_path, 'rb') as f:
        data = pickle.load(f)

    base_hash, _ = derive_key_sha3_512(PASSWORD, data['salt'])
    num_rows = len(data['imfs'])
    dec_imfs = [None] * num_rows

    print("🔓 Decrypting IMFs...")
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as exe:
        futs = [exe.submit(process_batch_worker, (data['imfs'][i], base_hash, i, True, data['scales'][i])) 
                for i in range(num_rows)]
        for f in as_completed(futs):
            idx, imf_data, _ = f.result()
            dec_imfs[idx] = imf_data

    reconstructed = []
    for i in range(num_rows):
        row = np.sum(dec_imfs[i], axis=0) + data['residues'][i] if len(dec_imfs[i]) > 0 else data['residues'][i]
        reconstructed.append(row)

    final = np.concatenate(reconstructed)[:data['orig_len']] * data['max_abs']
    sf.write(output_path, final, data['sr'])
    print(f"✅ Restored to {output_path}")

if __name__ == "__main__":
    decrypt()