import argparse
import sys
from encrypt import encrypt
from decrypt import decrypt

def main():
    parser = argparse.ArgumentParser(
        description="🔐 Chaotic EMD Audio Encryption Tool",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=True  # This is the 'help' tag
    )
    
    subparsers = parser.add_subparsers(dest="mode", help="Execution mode (encrypt or decrypt)")

    # Encryption Subcommand
    enc_parser = subparsers.add_parser("encrypt", help="Encrypt a WAV file")
    enc_parser.add_argument("-i", "--input", required=True, help="Path to original WAV file")
    enc_parser.add_argument("-o", "--output", default="encrypted.dat", help="Path to save encrypted data")
    enc_parser.add_argument("-p", "--password", required=True, help="Secret password")
    enc_parser.add_argument("-s", "--segment", type=int, default=4096, help="EMD segment length")

    # Decryption Subcommand
    dec_parser = subparsers.add_parser("decrypt", help="Decrypt a .dat file")
    dec_parser.add_argument("-i", "--input", required=True, help="Path to encrypted .dat file")
    dec_parser.add_argument("-o", "--output", default="decrypted.wav", help="Path to save decrypted WAV")
    dec_parser.add_argument("-p", "--password", required=True, help="Secret password")

    # If user just types 'python main.py' without args
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()

    try:
        if args.mode == "encrypt":
            encrypt(args.input, args.output, args.password, args.segment)
        elif args.mode == "decrypt":
            decrypt(args.input, args.output, args.password)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()