"""Download the InsightFace ONNX models into ./models/.

    python tools/download_models.py            # buffalo_s (small, RK3576-friendly)
    python tools/download_models.py --pack l   # buffalo_l (accurate, for reference)

Both packs ship a SCRFD detector with 5 keypoints and an ArcFace recognizer.
Phase 0-1 only needs the detector; the recognizer is fetched now so Phase 4 does
not stall on a download.

The two packs also give us a reference pair for Phase 6: buffalo_l embeddings
are the accuracy yardstick that the quantized RKNN model has to be measured
against.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"

PACKS = {
    "s": (
        "buffalo_s",
        "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip",
    ),
    "l": (
        "buffalo_l",
        "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
    ),
}

# Only these two roles matter to us; the packs also contain age/gender and 2d106
# landmark models we do not use yet.
WANTED_PREFIXES = ("det_", "w600k_")


def _report(count: int, block: int, total: int) -> None:
    if total <= 0:
        return
    pct = min(100.0, count * block * 100.0 / total)
    sys.stdout.write(f"\r  {pct:5.1f}%  ({total / 1e6:.1f} MB)")
    sys.stdout.flush()


def download(url: str, dest: Path) -> Path:
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp, reporthook=_report)  # noqa: S310
    sys.stdout.write("\n")
    tmp.replace(dest)
    return dest


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(zip_path: Path, out_dir: Path) -> list[Path]:
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if not name.endswith(".onnx") or not name.startswith(WANTED_PREFIXES):
                continue
            target = out_dir / name
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch InsightFace ONNX models")
    ap.add_argument("--pack", choices=sorted(PACKS), default="s", help="buffalo_s or buffalo_l")
    ap.add_argument("--keep-zip", action="store_true", help="do not delete the downloaded archive")
    ap.add_argument("--force", action="store_true", help="re-download even if models exist")
    args = ap.parse_args()

    pack_name, url = PACKS[args.pack]
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    existing = sorted(p for p in MODELS_DIR.glob("*.onnx") if p.name.startswith(WANTED_PREFIXES))
    if existing and not args.force:
        print("models already present (use --force to re-download):")
        for p in existing:
            print(f"  {p.name}  {p.stat().st_size / 1e6:.1f} MB")
        return 0

    zip_path = MODELS_DIR / f"{pack_name}.zip"
    try:
        download(url, zip_path)
    except Exception as exc:  # noqa: BLE001
        print(f"\nERROR: download failed: {exc}", file=sys.stderr)
        print(
            "\nManual fallback:\n"
            f"  1. Download {url}\n"
            f"  2. Unzip it and copy det_*.onnx and w600k_*.onnx into {MODELS_DIR}\n"
            "  3. Point detector.model_path in config/default.yaml at the det_*.onnx file",
            file=sys.stderr,
        )
        return 1

    files = extract(zip_path, MODELS_DIR)
    if not args.keep_zip:
        zip_path.unlink(missing_ok=True)

    if not files:
        print(f"ERROR: no matching .onnx found inside {pack_name}.zip", file=sys.stderr)
        return 1

    print(f"\nextracted into {MODELS_DIR}:")
    for f in sorted(files):
        print(f"  {f.name}  {f.stat().st_size / 1e6:.1f} MB  sha256={sha256(f)[:16]}")

    det = next((f for f in files if f.name.startswith("det_")), None)
    if det is not None:
        print(f"\nSet detector.model_path in config/default.yaml to: models/{det.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
