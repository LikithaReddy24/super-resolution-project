"""
Download DIV2K Dataset
======================
Downloads the DIV2K training + validation images used as test input
for the Super-Resolution 3D Pipeline.

Total size: ~8 GB  (HR images) + ~2 GB (LR images)
If you only want to test quickly, use --lr-only to skip the large HR sets.

Usage
-----
  python data/download_div2k.py            # download everything (~10 GB)
  python data/download_div2k.py --lr-only  # download only LR images (~2 GB, enough to run pipeline)
"""

import os
import sys
import zipfile
import argparse
import urllib.request

# ─────────────────────────────────────────────────────────────────────────────
# Dataset URLs  (official ETH Zürich / CVL server)
# ─────────────────────────────────────────────────────────────────────────────
DATASETS = {
    "DIV2K_train_LR_bicubic_X4": {
        "url" : "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_LR_bicubic_X4.zip",
        "dest": "data/raw/div2k",
        "size": "~480 MB",
        "required": True,     # needed to run pipeline
    },
    "DIV2K_valid_LR_bicubic_X4": {
        "url" : "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_LR_bicubic_X4.zip",
        "dest": "data/raw/div2k",
        "size": "~120 MB",
        "required": False,
    },
    "DIV2K_train_HR": {
        "url" : "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
        "dest": "data/raw/div2k",
        "size": "~7.1 GB  (large!)",
        "required": False,    # only needed for PSNR/SSIM evaluation vs ground truth
    },
    "DIV2K_valid_HR": {
        "url" : "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
        "dest": "data/raw/div2k",
        "size": "~1.9 GB",
        "required": False,
    },
}


def progress_bar(count, block_size, total_size):
    downloaded = count * block_size
    pct = min(downloaded * 100 // total_size, 100)
    mb  = downloaded / 1_048_576
    tot = total_size / 1_048_576
    bar = "=" * (pct // 5) + "-" * (20 - pct // 5)
    print(f"\r  [{bar}] {pct:3d}%  {mb:.1f} / {tot:.1f} MB", end="", flush=True)


def download_and_extract(name: str, info: dict):
    dest_dir = info["dest"]
    os.makedirs(dest_dir, exist_ok=True)

    zip_path = os.path.join(dest_dir, f"{name}.zip")

    hr = "-"*60
    print(f"\n{hr}")
    print(f"  Downloading : {name}")
    print(f"  Size        : {info['size']}")
    print(f"  URL         : {info['url']}")
    print(f"  Saving to   : {dest_dir}/")
    print(f"\n{hr}")

    try:
        urllib.request.urlretrieve(info["url"], zip_path, reporthook=progress_bar)
        print()  # newline after progress bar
    except Exception as e:
        print(f"\n  ERROR downloading {name}: {e}")
        return False

    print(f"  Extracting {name}.zip ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest_dir)
        os.remove(zip_path)
        print(f"  Done  →  {dest_dir}/")
    except Exception as e:
        print(f"  ERROR extracting: {e}")
        return False

    return True


def main():
    ap = argparse.ArgumentParser(description="Download DIV2K dataset for the SR 3D pipeline")
    ap.add_argument("--lr-only", action="store_true",
                    help="Download only LR images (~600 MB). Enough to run the pipeline.")
    ap.add_argument("--all", action="store_true",
                    help="Download everything including large HR sets (~10 GB total)")
    args = ap.parse_args()

    # Decide which datasets to download
    if args.lr_only:
        to_download = {k: v for k, v in DATASETS.items() if "LR" in k}
    elif args.all:
        to_download = DATASETS
    else:
        # Default: only required datasets
        to_download = {k: v for k, v in DATASETS.items() if v["required"]}

    print()
    print("  Super-Resolution 3D Pipeline — DIV2K Dataset Downloader")
    print(f"  Downloading {len(to_download)} dataset(s):\n")
    for name, info in to_download.items():
        req = "  [required]" if info["required"] else ""
        print(f"    • {name}  ({info['size']}){req}")

    print()
    confirm = input("  Continue? (y/n): ").strip().lower()
    if confirm != "y":
        print("  Cancelled.")
        sys.exit(0)

    failed = []
    for name, info in to_download.items():
        ok = download_and_extract(name, info)
        if not ok:
            failed.append(name)

    hr_double = "="*60
    print(f"\n{hr_double}")
    if not failed:
        print("  All downloads complete!")
        print("  You can now run:  python pipeline.py")
    else:
        print(f"  {len(failed)} download(s) failed: {failed}")
        print("  Try running the script again, or download manually from:")
        print("  https://data.vision.ee.ethz.ch/cvl/DIV2K/")
    print(f"{hr_double}\n")


if __name__ == "__main__":
    main()
