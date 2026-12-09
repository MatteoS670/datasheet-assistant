"""Download the 10 datasheets into data/ from Texas Instruments' website.

The PDFs are also committed in the repository (18 MB in total), so this script
is only needed to rebuild data/ from scratch or check the sources.

Usage:
    python scripts/download_data.py            # skip files already present
    python scripts/download_data.py --force    # download everything again
"""
import argparse
import sys
import urllib.request
from pathlib import Path

try:  # use the OS certificate store (needed behind antivirus HTTPS scanning)
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BASE_URL = "https://www.ti.com/lit/ds/symlink/{name}.pdf"
DATASHEETS = ["ads1115", "ina219", "lm317", "lm358", "ne555",
              "sn5476", "sn74hc74", "sn74ls00", "tmp102", "ua78"]


def download(name: str, force: bool) -> bool:
    target = DATA_DIR / f"{name}.pdf"
    if target.exists() and not force:
        print(f"[skip] {target.name} already present")
        return True
    url = BASE_URL.format(name=name)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (datasheet-assistant)"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            content = response.read()
    except OSError as exc:
        print(f"[fail] {url}: {exc}")
        return False
    if not content.startswith(b"%PDF"):
        print(f"[fail] {url}: the server did not return a PDF")
        return False
    target.write_bytes(content)
    print(f"[ok]   {target.name} ({len(content) / 1e6:.1f} MB)")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="download files that already exist")
    args = parser.parse_args()

    DATA_DIR.mkdir(exist_ok=True)
    results = [download(name, args.force) for name in DATASHEETS]
    sys.exit(0 if all(results) else 1)
