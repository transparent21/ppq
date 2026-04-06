import os
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / 'ppq_tcn_dataset'

VIDEO_EXTS = {'.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv'}
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.gif'}

EXCLUDE_DIRS = {
    # add any dirs to exclude entirely if needed in future
}


def should_include(path: Path) -> bool:
    rel = path.relative_to(DATASET_DIR).as_posix()
    ext = path.suffix.lower()

    # Exclude videos under raw_data/videos
    if rel.startswith('raw_data/videos/') and ext in VIDEO_EXTS:
        return False

    # Exclude frame images under raw_data/frames/segments
    if rel.startswith('raw_data/frames/segments/') and ext in IMAGE_EXTS:
        return False

    # Optional: ignore __pycache__ inside dataset (rare)
    if '__pycache__' in rel.split('/'):
        return False

    return True


def build_zip(dest_zip: Path, dry_run: bool = False):
    if not DATASET_DIR.exists():
        raise FileNotFoundError(f'Dataset directory not found: {DATASET_DIR}')

    files_included = []
    files_excluded = []

    for root, dirs, files in os.walk(DATASET_DIR):
        # prune excluded dirs
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for name in files:
            p = Path(root) / name
            if should_include(p):
                files_included.append(p)
            else:
                files_excluded.append(p)

    if dry_run:
        print(f'[DRY-RUN] Would include {len(files_included)} files, exclude {len(files_excluded)} files')
        return files_included, files_excluded

    # write zip
    with zipfile.ZipFile(dest_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files_included:
            arcname = p.relative_to(ROOT).as_posix()
            zf.write(p, arcname)

    return files_included, files_excluded


def main():
    parser = argparse.ArgumentParser(description='Package ppq_tcn_dataset excluding segment images and videos.')
    parser.add_argument('--dest', type=str, default=str(ROOT / 'ppq_tcn_dataset_nolarge.zip'), help='Destination zip path')
    parser.add_argument('--dry-run', action='store_true', help='Only report include/exclude counts')
    args = parser.parse_args()

    dest_zip = Path(args.dest)
    included, excluded = build_zip(dest_zip, dry_run=args.dry_run)

    if args.dry_run:
        print(f'[DRY-RUN] Include: {len(included)} | Exclude: {len(excluded)}')
    else:
        size_mb = dest_zip.stat().st_size / (1024 * 1024)
        print(f'Created: {dest_zip} | Files: {len(included)} | Size: {size_mb:.2f} MB')
        print(f'Excluded files: {len(excluded)} (videos under raw_data/videos/*, images under raw_data/frames/segments/*)')


if __name__ == '__main__':
    main()
