"""
Download PKLot dataset sample or full archive for validation.

PKLot reference: Almeida et al., "PKLot — A robust dataset for parking lot classification"
http://www.inf.ufpr.br/vri/databases/PKLot.zip
"""

import os
import zipfile
import urllib.request

PKLOT_URL = "http://www.inf.ufpr.br/vri/databases/PKLot.zip"
SAMPLE_URLS = [
    "https://raw.githubusercontent.com/ultralytics/assets/main/parking.jpg",
]
DATA_DIR = "data/PKLot"


def download_file(url, dest):
    """Download a file with progress."""
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    print(f"⬇️  Downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"✅ Saved to {dest}")


def download_full_pklot():
    """Download and extract the full PKLot dataset (~1.2 GB)."""
    zip_path = os.path.join("data", "PKLot.zip")
    os.makedirs("data", exist_ok=True)

    if not os.path.exists(zip_path):
        try:
            download_file(PKLOT_URL, zip_path)
        except Exception as e:
            print(f"❌ Full PKLot download failed: {e}")
            print("   Use setup_pklot_sample.py for local video-based validation.")
            return False

    if not os.path.isdir(DATA_DIR):
        print("📦 Extracting PKLot.zip (this may take a few minutes)...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall("data")
        print(f"✅ Extracted to {DATA_DIR}/")

    return True


def main():
    print("PKLot Dataset Setup")
    print("=" * 50)
    print("Option 1: Local sample (recommended, fast)")
    print("  python setup_pklot_sample.py")
    print()
    print("Option 2: Full PKLot dataset download")
    choice = input("Download full PKLot? [y/N]: ").strip().lower()

    if choice == "y":
        if download_full_pklot():
            print("\n✅ PKLot ready. Run: python evaluate_detection.py")
    else:
        print("\nSkipping full download.")
        print("Run: python setup_pklot_sample.py")


if __name__ == "__main__":
    main()
