"""
Comprehensive Audio Encryption Evaluation Script
Calculates security and quality metrics for academic paper
"""

import numpy as np
import soundfile as sf
import pickle
import matplotlib.pyplot as plt
from scipy.stats import entropy
from pathlib import Path
import sys


class AudioEvaluator:
    """Evaluate audio encryption quality and security metrics."""
    
    def __init__(self, original_wav, encrypted_dat, decrypted_wav):
        """Initialize paths and load audio data."""
        self.original_path = Path(original_wav)
        self.encrypted_path = Path(encrypted_dat)
        self.decrypted_path = Path(decrypted_wav)
        
        # Load audio data
        self.original_audio, self.sr_orig = sf.read(str(self.original_path))
        self.decrypted_audio, self.sr_dec = sf.read(str(self.decrypted_path))
        
        # Convert stereo to mono if necessary
        if self.original_audio.ndim > 1:
            self.original_audio = np.mean(self.original_audio, axis=1)
        if self.decrypted_audio.ndim > 1:
            self.decrypted_audio = np.mean(self.decrypted_audio, axis=1)
        
        # Load encrypted data
        with open(self.encrypted_path, 'rb') as f:
            self.encrypted_data = pickle.load(f)
        
        # Extract encrypted IMFs for analysis
        self.encrypted_imfs = self._extract_encrypted_imfs()
        
        self.metrics = {}
    
    def _extract_encrypted_imfs(self):
        """Extract all encrypted IMFs from the .dat file."""
        all_imfs = []
        for row_imfs in self.encrypted_data['imfs']:
            if row_imfs is not None:
                for imf in row_imfs:
                    all_imfs.append(imf)
        return np.array(all_imfs) if all_imfs else np.array([])
    
    # =====================================================================
    # SECTION 1: SIGNAL QUALITY METRICS (Original vs. Decrypted)
    # =====================================================================
    
    def calculate_snr(self):
        """
        Signal-to-Noise Ratio (dB)
        SNR = 10 * log10(P_signal / P_noise)
        Should be HIGH (>> 0 dB) for perfect reconstruction
        """
        # Align signals to same length
        min_len = min(len(self.original_audio), len(self.decrypted_audio))
        signal = self.original_audio[:min_len]
        noisy = self.decrypted_audio[:min_len]
        
        # Noise = error between original and decrypted
        noise = signal - noisy
        
        signal_power = np.mean(signal ** 2)
        noise_power = np.mean(noise ** 2)
        
        if noise_power == 0:
            snr = float('inf')
        else:
            snr = 10 * np.log10(signal_power / noise_power)
        
        self.metrics['SNR (dB)'] = snr
        return snr
    
    def calculate_psnr(self):
        """
        Peak Signal-to-Noise Ratio (dB)
        PSNR = 10 * log10(MAX^2 / MSE)
        Should be HIGH (> 20 dB) for good reconstruction
        """
        # Align signals
        min_len = min(len(self.original_audio), len(self.decrypted_audio))
        signal = self.original_audio[:min_len]
        noisy = self.decrypted_audio[:min_len]
        
        # Use peak value of original signal
        max_value = np.max(np.abs(signal)) or 1.0
        mse = np.mean((signal - noisy) ** 2)
        
        if mse == 0:
            psnr = float('inf')
        else:
            psnr = 10 * np.log10((max_value ** 2) / mse)
        
        self.metrics['PSNR (dB)'] = psnr
        return psnr
    
    def calculate_correlation_original_vs_decrypted(self):
        """
        Correlation Coefficient between original and decrypted audio
        Should be near 1.0 (perfect reconstruction = 1.0)
        """
        min_len = min(len(self.original_audio), len(self.decrypted_audio))
        signal = self.original_audio[:min_len]
        noisy = self.decrypted_audio[:min_len]
        
        cc = np.corrcoef(signal, noisy)[0, 1]
        self.metrics['CC (Original vs. Decrypted)'] = cc
        return cc
    
    def calculate_rmse(self):
        """
        Root Mean Square Error between original and decrypted audio
        Should be near 0 for perfect reconstruction
        """
        min_len = min(len(self.original_audio), len(self.decrypted_audio))
        signal = self.original_audio[:min_len]
        noisy = self.decrypted_audio[:min_len]
        
        rmse = np.sqrt(np.mean((signal - noisy) ** 2))
        self.metrics['RMSE'] = rmse
        return rmse
    
    # =====================================================================
    # SECTION 2: SECURITY METRICS (Original vs. Encrypted)
    # =====================================================================
    
    def calculate_shannon_entropy(self, data, bins=256):
        """
        Calculate Shannon Entropy: H(X) = -Σ p(x) * log2(p(x))
        Measures randomness/uncertainty in data
        Maximum for uniform distribution: log2(bins)
        """
        # Handle empty or constant data
        if len(data) == 0:
            return 0
        
        # Convert to float and handle int16 range [-32768, 32767]
        data_float = np.asarray(data, dtype=np.float64)
        
        # Normalize data - use safe operations to avoid overflow
        data_min = np.min(data_float)
        data_max = np.max(data_float)
        
        if data_max == data_min:
            data_normalized = np.zeros_like(data_float)
        else:
            # Use safe division to avoid overflow warnings
            with np.errstate(over='ignore', under='ignore'):
                data_normalized = (data_float - data_min) / (data_max - data_min + 1e-10)
                data_normalized = np.clip(data_normalized, 0, 1)
        
        # Create histogram
        hist, _ = np.histogram(data_normalized, bins=bins, range=(0, 1))
        hist = hist.astype(np.float64) / np.sum(hist)  # Normalize to probability distribution
        
        # Filter out zero probabilities to avoid log(0)
        hist = hist[hist > 0]
        
        if len(hist) == 0:
            return 0
        
        # Calculate entropy
        entropy_val = -np.sum(hist * np.log2(hist + 1e-10))  # Add epsilon to avoid log(0)
        return np.clip(entropy_val, 0, np.log2(bins))  # Clip to valid range
    
    def calculate_entropy_metrics(self):
        """Calculate and compare Shannon Entropy of original vs encrypted audio."""
        entropy_original = self.calculate_shannon_entropy(self.original_audio)
        
        # Flatten encrypted IMFs for entropy calculation
        if len(self.encrypted_imfs) > 0:
            entropy_encrypted = self.calculate_shannon_entropy(
                self.encrypted_imfs.flatten()
            )
        else:
            entropy_encrypted = 0
        
        self.metrics['Shannon Entropy (Original)'] = entropy_original
        self.metrics['Shannon Entropy (Encrypted)'] = entropy_encrypted
        
        return entropy_original, entropy_encrypted
    
    def calculate_correlation_original_vs_encrypted(self):
        """
        Correlation Coefficient between original and encrypted data
        Should be near 0 (no correlation = good encryption)
        """
        if len(self.encrypted_imfs) == 0:
            cc = 0
        else:
            # Flatten both arrays
            orig_flat = self.original_audio.flatten()
            enc_flat = self.encrypted_imfs.flatten()
            
            # Match lengths
            min_len = min(len(orig_flat), len(enc_flat))
            
            try:
                cc = np.corrcoef(orig_flat[:min_len], enc_flat[:min_len])[0, 1]
                # Handle NaN cases
                if np.isnan(cc):
                    cc = 0
            except:
                cc = 0
        
        self.metrics['CC (Original vs. Encrypted)'] = cc
        return cc
    
    def generate_histogram_plot(self, output_file="histogram_comparison.png"):
        """
        Generate side-by-side histogram comparing original and encrypted amplitude distributions
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Original audio histogram
        axes[0].hist(self.original_audio, bins=256, alpha=0.7, color='blue', edgecolor='black')
        axes[0].set_title('Original Audio Distribution', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Amplitude')
        axes[0].set_ylabel('Frequency')
        axes[0].grid(True, alpha=0.3)
        
        # Encrypted data histogram
        if len(self.encrypted_imfs) > 0:
            encrypted_flat = self.encrypted_imfs.flatten()
            axes[1].hist(encrypted_flat, bins=256, alpha=0.7, color='red', edgecolor='black')
        axes[1].set_title('Encrypted IMF Distribution', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Amplitude')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"📊 Histogram saved to: {output_file}")
        plt.close()
        
        return output_file
    
    # =====================================================================
    # SECTION 3: COMPREHENSIVE EVALUATION
    # =====================================================================
    
    def evaluate_all(self):
        """Run all evaluation metrics."""
        print("\n" + "="*70)
        print("🔍 AUDIO ENCRYPTION EVALUATION REPORT")
        print("="*70 + "\n")
        
        # Signal Quality Metrics
        print("📊 SIGNAL QUALITY METRICS (Original vs. Decrypted)")
        print("-" * 70)
        self.calculate_snr()
        self.calculate_psnr()
        self.calculate_correlation_original_vs_decrypted()
        self.calculate_rmse()
        
        # Security Metrics
        print("🔐 SECURITY METRICS (Original vs. Encrypted)")
        print("-" * 70)
        self.calculate_entropy_metrics()
        self.calculate_correlation_original_vs_encrypted()
        
        # Generate visualization
        self.generate_histogram_plot()
        
        return self.metrics
    
    def print_markdown_table(self):
        """Print metrics as a formatted markdown table for paper inclusion."""
        print("\n" + "="*70)
        print("📋 RESULTS TABLE (Markdown Format)")
        print("="*70 + "\n")
        
        print("| Metric | Value |")
        print("|--------|-------|")
        
        for key, value in self.metrics.items():
            if isinstance(value, float):
                if np.isinf(value):
                    formatted_value = "∞"
                elif key in ['SNR (dB)', 'PSNR (dB)']:
                    formatted_value = f"{value:.2f}"
                else:
                    formatted_value = f"{value:.6f}"
            else:
                formatted_value = str(value)
            
            print(f"| {key} | {formatted_value} |")
        
        print()
    
    def print_summary(self):
        """Print interpretation summary."""
        print("="*70)
        print("📝 INTERPRETATION SUMMARY")
        print("="*70 + "\n")
        
        snr = self.metrics.get('SNR (dB)', 0)
        psnr = self.metrics.get('PSNR (dB)', 0)
        cc_quality = self.metrics.get('CC (Original vs. Decrypted)', 0)
        rmse = self.metrics.get('RMSE', 0)
        cc_security = self.metrics.get('CC (Original vs. Encrypted)', 0)
        entropy_orig = self.metrics.get('Shannon Entropy (Original)', 0)
        entropy_enc = self.metrics.get('Shannon Entropy (Encrypted)', 0)
        
        # Debug information
        print("🔧 DEBUG INFORMATION:")
        print("-" * 70)
        print(f"   Original audio: min={np.min(self.original_audio):.4f}, "
              f"max={np.max(self.original_audio):.4f}, "
              f"shape={self.original_audio.shape}")
        if len(self.encrypted_imfs) > 0:
            enc_flat = self.encrypted_imfs.flatten()
            print(f"   Encrypted IMFs: min={np.min(enc_flat):.4f}, "
                  f"max={np.max(enc_flat):.4f}, shape={self.encrypted_imfs.shape}")
        print()
        
        print("✅ Signal Quality Analysis:")
        if np.isinf(snr) or snr > 100:
            print("   • Perfect signal reconstruction (SNR → ∞)")
        elif snr > 40:
            print(f"   • Excellent reconstruction quality (SNR = {snr:.2f} dB)")
        elif snr > 20:
            print(f"   • Good reconstruction quality (SNR = {snr:.2f} dB)")
        else:
            print(f"   ⚠️  Moderate reconstruction quality (SNR = {snr:.2f} dB)")
        
        print(f"   • Correlation with original: {cc_quality:.6f} (target: 1.0)")
        print(f"   • RMSE: {rmse:.6e} (target: ≈0)")
        
        print("\n🔐 Encryption Security Analysis:")
        print(f"   • Correlation with encrypted: {cc_security:.6f} (target: ≈0)")
        print(f"   • Original entropy: {entropy_orig:.4f} bits/sample")
        print(f"   • Encrypted entropy: {entropy_enc:.4f} bits/sample")
        print(f"   • Entropy change: {entropy_enc - entropy_orig:+.4f} bits/sample")
        
        # Add warnings if entropy is suspicious
        if entropy_enc < 2.0:
            print(f"   ⚠️  WARNING: Encrypted entropy is very low ({entropy_enc:.4f})!")
            print(f"      Expected range for good encryption: 7.5-8.0 bits/sample")
            print(f"      This may indicate:")
            print(f"      - Encrypted data is not uniformly distributed")
            print(f"      - IMF extraction is problematic")
            print(f"      - Check that encryption is actually running")
        elif entropy_enc < 7.0:
            print(f"   ⚠️  Encrypted entropy ({entropy_enc:.4f}) could be higher")
            print(f"      (Expected: 7.5-8.0 bits for strong encryption)")
        else:
            print(f"   ✅ Excellent encryption entropy level ({entropy_enc:.4f})")
        
        if entropy_enc - entropy_orig < 0:
            print(f"   ⚠️  WARNING: Entropy DECREASED (should increase with encryption)")
            print(f"      Entropy gain should be positive, got {entropy_enc - entropy_orig:.4f}")
        elif entropy_enc - entropy_orig < 1.0:
            print(f"   ⚠️  Low entropy gain ({entropy_enc - entropy_orig:.4f} bits)")
            print(f"      Expected: > 2.0 bits for strong diffusion")
        else:
            print(f"   ✅ Good entropy gain ({entropy_enc - entropy_orig:.4f} bits)")
        
        if abs(cc_security) < 0.1:
            print("   ✅ Encryption decorrelates original signal (good)")
        else:
            print("   ⚠️  Residual correlation detected (investigate)")
        
        print("\n" + "="*70 + "\n")


def main():
    """Main execution."""
    if len(sys.argv) != 4:
        print("Usage: python evaluate.py <original.wav> <encrypted.dat> <decrypted.wav>")
        sys.exit(1)
    
    original_wav = sys.argv[1]
    encrypted_dat = sys.argv[2]
    decrypted_wav = sys.argv[3]
    
    # Validate files exist
    for fpath in [original_wav, encrypted_dat, decrypted_wav]:
        if not Path(fpath).exists():
            print(f"❌ File not found: {fpath}")
            sys.exit(1)
    
    # Run evaluation
    evaluator = AudioEvaluator(original_wav, encrypted_dat, decrypted_wav)
    evaluator.evaluate_all()
    evaluator.print_markdown_table()
    evaluator.print_summary()


if __name__ == "__main__":
    main()
