"""Download and inspect public phishing and benign URL datasets.

Sources & Licences:
1. PhishTank Verified Online Feed (http://data.phishtank.com/data/online-valid.csv)
   Licence: Free for non-commercial / academic research use with attribution.
2. OpenPhish Public Community Feed (https://openphish.com/feed.txt)
   Licence: Free community feed for research/non-commercial use.
3. UCI PhiUSIIL Phishing URL Dataset (UCI ID 967)
   https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip
   Licence: CC BY 4.0 (Prasad & Chandra, 2024).
4. Tranco Top Sites List (https://tranco-list.eu/top-1m.csv.zip)
   Licence: Open research list (Le Pochat et al., NDSS 2019).
"""

from pathlib import Path
import zipfile
import requests


RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
HEADERS = {"User-Agent": "CET433-AI-Phishing-Research-Project/1.0"}


def download_file(url: str, dest: Path, timeout: int = 60) -> Path:
    """Stream-download a URL to `dest` if not already present or empty."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size:,} bytes)")
        return dest

    print(f"[download] {url} -> {dest.name}")
    with requests.get(url, stream=True, timeout=timeout, headers=HEADERS) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
    print(f"[done] {dest.name} ({dest.stat().st_size:,} bytes)")
    return dest


def main() -> None:
    download_file(
        "https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt",
        RAW_DIR / "openphish_feed.txt",
    )
    download_file(
        "http://data.phishtank.com/data/online-valid.csv",
        RAW_DIR / "phishtank_verified.csv",
    )
    phiusiil_zip = download_file(
        "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip",
        RAW_DIR / "uci_phiusiil.zip",
        timeout=120,
    )
    with zipfile.ZipFile(phiusiil_zip, "r") as zf:
        zf.extractall(RAW_DIR / "uci_phiusiil")
        print(f"[extract] uci_phiusiil -> {[m for m in zf.namelist()]}")

    download_file(
        "https://raw.githubusercontent.com/ebubekirbbr/pdd/master/input/data_legitimate_36400.json",
        RAW_DIR / "buber_legitimate_36400.json",
    )
    download_file(
        "https://huggingface.co/datasets/zefang-liu/phishing-email-dataset/resolve/main/Phishing_Email.csv",
        RAW_DIR / "phishing_emails.csv",
        timeout=120,
    )


if __name__ == "__main__":
    main()
