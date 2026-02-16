# An Audio Encryption Scheme using Parallel  
Empirical Mode Decomposition and Multi-Chaotic  
map encryption

A compact implementation of an audio encryption pipeline that uses Empirical Mode Decomposition (EMD) in parallel on audio segments and a multi-chaotic-map based encryption of the resulting Intrinsic Mode Functions (IMFs). This repository contains the backend scripts to encrypt WAV files into a serialized `.dat` archive and to decrypt them back to WAV using a password-derived key.

## Features
- Segment-wise EMD applied in parallel for speed
- IMF-level processing and multi-chaotic-map encryption
- Simple command-line interface for encrypt/decrypt

## Repository layout

- `main.py` — CLI entrypoint (encrypt / decrypt). 
- `encrypt.py` — performs EMD segmentation, IMF processing and saves encrypted `.dat`.
- `decrypt.py` — restores IMFs and reconstructs the WAV.
- `utils.py` — helper functions: EMD workers, key derivation, batch processing.
- `requirements.txt` — Python dependencies.

## Installation

1. Clone the repo and change into the project directory:

```powershell
git clone https://github.com/gvarshithreddy/Parallel-EMD-Audio-Encryption.git
cd MajorProject
```

2. Create a Python virtual environment and activate it.

- Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

- Windows (cmd):

```cmd
python -m venv venv
venv\Scripts\activate.bat
```

- macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Usage (examples):

Encrypt a WAV file:

```bash
python main.py encrypt -i path/to/input.wav -o encrypted.dat -p "yourpassword" -s 4096
```

Decrypt the `.dat` back to WAV:

```bash
python main.py decrypt -i encrypted.dat -o restored.wav -p "yourpassword"
```

## Minimum PC requirements

- OS: Windows 10 / macOS 10.15+ / modern Linux distro
- CPU: 4-core (recommended) — the pipeline uses multiple processes
- RAM: 8 GB (16 GB recommended for large audio files)
- Disk: 500 MB free for project and dependencies + space for audio files
- Python: 3.10+ recommended (verify with `python --version`)

Notes: Performance scales with number of CPU cores and available RAM; large inputs (hour-long WAVs at high sample rates) will require more memory and disk I/O.

## Output (Screenshots)

1. Encryption
<!-- inlcude an image -->
![Encryption Terminal Output](./screenshots/terminal-encrypt.png)

2. Decryption
<!-- include an image -->
![Decryption Terminal Output](./screenshots/terminal-decrypt.png)

3. Original Audio Spectrogram
<!-- include an image -->
![Original Audio Spectrogram](./screenshots/original_spectrogram.png)

4. Decrypted Audio Spectrogram
<!-- include an image -->
![Decrypted Audio Spectrogram](./screenshots/decrypted_spectrogram.png)
## License
This project is licensed under the MIT License