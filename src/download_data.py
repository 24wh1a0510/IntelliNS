"""
download_data.py
=================
Fetches (or helps you place) the REAL ESA Anomaly Dataset - Mission1 subset.

Source of truth:
  Data (Zenodo record):  https://zenodo.org/records/12528696
  Paper:                 https://arxiv.org/abs/2406.17826
  Official code/loader:  https://github.com/kplabs-pl/ESA-ADB
  Dataset landing repo:  https://github.com/esa/anomaly-dataset

Why this script exists
-----------------------
The full ESA Anomaly Dataset (all 3 missions) is tens of GB. This prototype
only needs ESA-Mission1, and even that mission ships several train/test cuts
(3/10/21/42 months of training data, all evaluated against an 84-month test
set). We only need ONE such train/test pair to build and demo the pipeline,
so by default this script grabs the smallest one (3_months) plus the shared
84-month test file, and the two metadata tables (channels.csv, labels.csv).

Usage
-----
    python download_data.py                 # download the small (3-month) split
    python download_data.py --split 10      # download the 10-month split instead
    python download_data.py --list          # show what's on Zenodo without downloading

If your machine can't reach Zenodo (e.g. you're behind a restrictive
firewall/sandbox), download the files manually from the link above and place
them under data/raw/ using the same relative paths this script would have
used (printed below / in data/README.md).
"""
import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import requests

ZENODO_RECORD_ID = "12528696"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "raw"

# Relative paths inside the dataset archive structure, per ESA-ADB's own
# datasets.csv manifest (verified against the official ESA-ADB repository).
MISSION1_SUBDIR = "multivariate/ESA-Mission1-semi-supervised"
TEST_FILE = "84_months.test.csv"
VALID_SPLITS = {"3": "3_months.train.csv", "10": "10_months.train.csv",
                 "21": "21_months.train.csv", "42": "42_months.train.csv"}
METADATA_FILES = ["channels.csv", "labels.csv", "anomaly_types.csv"]


def list_zenodo_files():
    """Print the files available in the Zenodo record without downloading."""
    r = requests.get(ZENODO_API, timeout=30)
    r.raise_for_status()
    rec = r.json()
    files = rec.get("files", [])
    print(f"Zenodo record {ZENODO_RECORD_ID} ({rec.get('metadata', {}).get('title', '')})")
    print(f"{len(files)} file(s):")
    for f in files:
        size_mb = f.get("size", 0) / 1e6
        print(f"  - {f['key']}  ({size_mb:,.1f} MB)")
    return files


def _find_file_entry(files, wanted_suffix):
    for f in files:
        if f["key"].endswith(wanted_suffix) or wanted_suffix in f["key"]:
            return f
    return None


def _download(url, dest: Path, expected_checksum=None, max_retries=10):
    """Download *url* to *dest*, resuming partial downloads and retrying on failure."""
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  already have {dest.name}, skipping")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, max_retries + 1):
        resume_pos = tmp.stat().st_size if tmp.exists() else 0
        headers = {"Range": f"bytes={resume_pos}-"} if resume_pos else {}

        try:
            with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                # 416 = range not satisfiable (server doesn't support resume or file complete)
                if r.status_code == 416:
                    # Treat the partial file as complete and fall through to rename
                    print(f"  server returned 416 — treating partial file as complete")
                    tmp.rename(dest)
                    return
                r.raise_for_status()

                total = r.headers.get("Content-Length")
                total = int(total) + resume_pos if total else None
                downloaded = resume_pos

                mode = "ab" if resume_pos else "wb"
                if resume_pos:
                    print(f"  resuming {dest.name} from {resume_pos / 1e6:.1f} MB "
                          f"(attempt {attempt}/{max_retries})...")
                else:
                    print(f"  downloading {dest.name} "
                          f"({'%.0f MB' % (total / 1e6) if total else 'size unknown'}) "
                          f"(attempt {attempt}/{max_retries})...")

                with open(tmp, mode) as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                        if chunk:
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if total:
                                pct = downloaded / total * 100
                                bar = "#" * int(pct / 5)
                                print(f"\r    [{bar:<20}] {pct:5.1f}%  "
                                      f"{downloaded/1e6:.0f}/{total/1e6:.0f} MB", end="", flush=True)
                print()  # newline after progress bar

            # Download completed successfully
            tmp.rename(dest)
            break

        except (requests.exceptions.ChunkedEncodingError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout) as e:
            print(f"\n  Download interrupted ({type(e).__name__}). "
                  f"{'Retrying...' if attempt < max_retries else 'No more retries.'}")
            if attempt < max_retries:
                wait = min(2 ** attempt, 60)  # exponential backoff, cap at 60s
                print(f"  Waiting {wait}s before retry {attempt + 1}/{max_retries}...")
                time.sleep(wait)
            else:
                print(f"  Partial file kept at: {tmp}")
                print(f"  Re-run the script to resume from where it left off.")
                raise

    if expected_checksum:
        h = hashlib.md5(open(dest, "rb").read()).hexdigest()
        if not expected_checksum.endswith(h):
            print(f"  WARNING: checksum mismatch for {dest.name}")


def download_mission1(split="3"):
    """
    Download a manageable ESA-Mission1 subset: one train split + the shared
    test file + the metadata (channels/labels/anomaly-types) tables.

    Because the Zenodo record typically bundles files as zip archives per
    collection, this function tries a couple of strategies and falls back to
    printing manual instructions if the layout doesn't match what it expects
    (Zenodo record contents can change over time).
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {list(VALID_SPLITS)}")

    print("Querying Zenodo record metadata...")
    try:
        files = list_zenodo_files()
    except Exception as e:  # network blocked, record moved, etc.
        print(f"\nCould not reach Zenodo ({e}).")
        _print_manual_instructions(split)
        sys.exit(1)

    # Strategy 1: a single zip for the whole dataset / Mission1 collection
    candidate = _find_file_entry(files, "Mission1") or _find_file_entry(files, "mission1")
    if candidate is None and len(files) == 1:
        candidate = files[0]

    if candidate is not None and candidate["key"].endswith(".zip"):
        zip_path = RAW_DIR / candidate["key"]
        _download(candidate["links"]["self"], zip_path)
        print("  extracting only the files we need (Mission1 split + metadata)...")
        wanted = {VALID_SPLITS[split], TEST_FILE, *METADATA_FILES}
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                if any(member.endswith(w) for w in wanted):
                    zf.extract(member, RAW_DIR)
        print(f"Done. Files extracted under {RAW_DIR}")
        return

    # Strategy 2: individual files are listed directly on the record
    train_key = VALID_SPLITS[split]
    to_get = [train_key, TEST_FILE, *METADATA_FILES]
    got_any = False
    for key in to_get:
        entry = _find_file_entry(files, key)
        if entry:
            dest = RAW_DIR / MISSION1_SUBDIR / entry["key"]
            _download(entry["links"]["self"], dest)
            got_any = True
    if got_any:
        print(f"Done. Files placed under {RAW_DIR / MISSION1_SUBDIR}")
    else:
        print("Could not automatically match the expected filenames in this Zenodo record.")
        _print_manual_instructions(split)


def _print_manual_instructions(split):
    train_name = VALID_SPLITS[split]
    print(f"""
MANUAL DOWNLOAD INSTRUCTIONS
-----------------------------
1. Open https://zenodo.org/records/{ZENODO_RECORD_ID} in a browser.
2. Download the ESA-Mission1 (semi-supervised) collection.
3. From it, place these files (keeping this relative structure) here:

   {RAW_DIR}/{MISSION1_SUBDIR}/{train_name}
   {RAW_DIR}/{MISSION1_SUBDIR}/{TEST_FILE}
   {RAW_DIR}/{MISSION1_SUBDIR}/channels.csv
   {RAW_DIR}/{MISSION1_SUBDIR}/labels.csv
   {RAW_DIR}/{MISSION1_SUBDIR}/anomaly_types.csv   (optional)

Once placed, re-run:  python src/inspect_data.py
""")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", default="3", choices=list(VALID_SPLITS),
                     help="Which Mission1 training split (months) to download. Default: 3 (smallest).")
    ap.add_argument("--list", action="store_true", help="Only list files on Zenodo, don't download.")
    args = ap.parse_args()

    if args.list:
        list_zenodo_files()
    else:
        download_mission1(args.split)
