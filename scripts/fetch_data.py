"""Download the raw QM9 files used by the revised pipeline.

Two artefacts are needed:

1. ``data/gdb9.sdf`` + ``data/gdb9.sdf.csv`` — the DeepChem mirror of QM9,
   used for properties and for recovering canonical SMILES with RDKit.
2. ``data/uncharacterized.txt`` — the canonical QM9 list of 3,054 molecules
   whose Corina geometry and B3LYP geometry disagree.  It is *flagged and
   excluded*, not silently dropped.

After this script, run ``python scripts/build_dataset.py``.
"""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(parents=True, exist_ok=True)

QM9_ZIP = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip"
UNCHARACTERIZED = (
    "https://huggingface.co/datasets/LMucko/qm9/resolve/main/uncharacterized.txt"
)


def download(url: str, dest: Path, timeout: int = 300) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"exists: {dest.relative_to(ROOT)} ({dest.stat().st_size:,} bytes)")
        return
    print(f"downloading {url}")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
        tmp.replace(dest)
    print(f"saved: {dest.relative_to(ROOT)} ({dest.stat().st_size:,} bytes)")


def main() -> int:
    zip_path = DATA / "qm9.zip"
    download(QM9_ZIP, zip_path)
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            print("archive contents:", names)
            for member in names:
                target = DATA / Path(member).name
                if not target.is_file():
                    with zf.open(member) as src, open(target, "wb") as dst:
                        dst.write(src.read())
                    print(f"extracted: {target.relative_to(ROOT)}")
    download(UNCHARACTERIZED, DATA / "uncharacterized.txt")

    print("\nNext: python scripts/build_dataset.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
