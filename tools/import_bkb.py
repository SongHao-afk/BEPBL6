"""Put a brand-folder BKB (for example data_bkb_v0006_embedded) inside this backend and build its index.

    python tools/import_bkb.py D:\\Crawl_BKB\\data_bkb_v0006_embedded            # into data/bkb (BKB_DIR default)
    python tools/import_bkb.py SOURCE --dest D:\\somewhere\\bkb --copy
    python tools/import_bkb.py --reindex                                         # only rebuild data/bkb/index.json

Files are hard-linked when source and destination are on the same drive (no extra disk space) and copied
otherwise. Brands already in the destination are left as they are, so brands added by reviewers are kept.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.bkb import build_index  # noqa: E402


def place(source: Path, target: Path, copy: bool) -> None:
    if target.exists():
        return
    if not copy:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", type=Path, help="folder that holds brands/ and manifest.json")
    parser.add_argument("--dest", type=Path, default=ROOT / "data" / "bkb")
    parser.add_argument("--copy", action="store_true", help="copy files instead of hard-linking them")
    parser.add_argument("--reindex", action="store_true", help="only rebuild index.json in --dest")
    args = parser.parse_args()
    if not args.reindex:
        if not args.source or not (args.source / "brands").is_dir():
            parser.error("source must be a folder that contains brands/")
        (args.dest / "brands").mkdir(parents=True, exist_ok=True)
        folders = sorted(p for p in (args.source / "brands").iterdir() if p.is_dir())
        added = files = 0
        for number, folder in enumerate(folders, 1):
            if not (folder / "brand.json").is_file():
                continue
            target = args.dest / "brands" / folder.name
            if not target.exists():
                added += 1
            for path in folder.rglob("*"):
                if path.is_file():
                    out = target / path.relative_to(folder)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    place(path, out, args.copy)
                    files += 1
            if number % 1000 == 0:
                print(f"  {number}/{len(folders)} brand folders", flush=True)
        if (args.source / "manifest.json").is_file() and not (args.dest / "manifest.json").exists():
            shutil.copy2(args.source / "manifest.json", args.dest / "manifest.json")
        print(f"{added} new brand folders, {files} files checked -> {args.dest}")
    if not (args.dest / "brands").is_dir():
        parser.error(f"no brands/ in {args.dest}")
    index = build_index(args.dest)
    print(f"index.json: {len(index['brands'])} brands")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
