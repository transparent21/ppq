import os
import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEGMENTS_ROOT = ROOT / 'ppq_tcn_dataset' / 'raw_data' / 'frames' / 'segments'

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.gif'}


def find_first_segment(video_dir: Path) -> Path | None:
    if not video_dir.is_dir():
        return None
    segments = sorted([p for p in video_dir.iterdir() if p.is_dir()])
    return segments[0] if segments else None


def collect_images(segment_dir: Path):
    images = []
    for p in sorted(segment_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            images.append(p)
    return images


def zip_images(video_id: str, segment_dir: Path, images: list[Path], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"{video_id}_{segment_dir.name}.zip"

    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for img in images:
            arcname = f"{segment_dir.name}/{img.name}"
            zf.write(img, arcname)

    return zip_path


def main():
    parser = argparse.ArgumentParser(description='Package images from the first segment of each video into zip files.')
    parser.add_argument('--segments_root', type=str, default=str(SEGMENTS_ROOT), help='Segments root folder')
    parser.add_argument('--out_dir', type=str, default=str(ROOT / 'ppq_tcn_dataset' / 'annotations' / 'first_segment_zips'), help='Output folder for zips')
    args = parser.parse_args()

    segments_root = Path(args.segments_root)
    out_dir = Path(args.out_dir)

    if not segments_root.exists():
        raise FileNotFoundError(f"Segments root not found: {segments_root}")

    created = []
    skipped = []

    for video_dir in sorted([p for p in segments_root.iterdir() if p.is_dir()]):
        video_id = video_dir.name
        first_segment = find_first_segment(video_dir)
        if not first_segment:
            skipped.append((video_id, 'no segments'))
            continue
        images = collect_images(first_segment)
        if not images:
            skipped.append((video_id, f'no images in {first_segment.name}'))
            continue
        zip_path = zip_images(video_id, first_segment, images, out_dir)
        created.append(zip_path)

    print(f"Created {len(created)} zip files in {out_dir}")
    if skipped:
        print(f"Skipped {len(skipped)} videos:")
        for vid, reason in skipped:
            print(f"- {vid}: {reason}")


if __name__ == '__main__':
    main()
