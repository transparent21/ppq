import argparse
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SEGMENTS_DIR = os.path.join(ROOT, 'ppq_tcn_dataset', 'raw_data', 'frames', 'segments')
VIDEOS_DIR = os.path.join(ROOT, 'ppq_tcn_dataset', 'raw_data', 'videos')
ANNOTATIONS_DIR = os.path.join(ROOT, 'ppq_tcn_dataset', 'annotations')
LABEL_MAP_PATH = os.path.join(ANNOTATIONS_DIR, 'label_map.json')
SEGMENT_LABEL_MAP_PATH = os.path.join(ANNOTATIONS_DIR, 'segment_label_map.json')


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def ensure_annotations_dir():
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)


def _is_video_file(filename):
    ext = os.path.splitext(filename)[1].lower()
    return ext in {'.mp4', '.mov', '.avi', '.mkv', '.wmv', '.flv'}


def _is_video_id_stem(stem):
    # Keep only numeric IDs like 001, 012, 26.
    return stem.isdigit()


def ensure_label_maps():
    if os.path.isfile(LABEL_MAP_PATH) and os.path.isfile(SEGMENT_LABEL_MAP_PATH):
        return

    if not os.path.isdir(VIDEOS_DIR):
        raise FileNotFoundError(
            f"Missing label maps and videos directory not found for bootstrap: {VIDEOS_DIR}"
        )

    label_dirs = sorted(
        d for d in os.listdir(VIDEOS_DIR)
        if os.path.isdir(os.path.join(VIDEOS_DIR, d))
    )
    if not label_dirs:
        raise RuntimeError(
            "Cannot bootstrap label maps: no class folders found under raw_data/videos"
        )

    label_map = {label_name: idx for idx, label_name in enumerate(label_dirs)}
    segment_label_map = {}

    for label_name in label_dirs:
        label_id = label_map[label_name]
        label_path = os.path.join(VIDEOS_DIR, label_name)
        for filename in sorted(os.listdir(label_path)):
            file_path = os.path.join(label_path, filename)
            if not os.path.isfile(file_path) or not _is_video_file(filename):
                continue
            stem = os.path.splitext(filename)[0]
            if not _is_video_id_stem(stem):
                continue
            video_id = stem.zfill(3)
            segment_label_map[video_id] = label_id

    if not segment_label_map:
        raise RuntimeError(
            "Cannot bootstrap segment_label_map: no numeric video IDs found in raw_data/videos"
        )

    write_json(LABEL_MAP_PATH, label_map)
    write_json(SEGMENT_LABEL_MAP_PATH, segment_label_map)
    print(
        f"Bootstrapped missing maps: {LABEL_MAP_PATH}, {SEGMENT_LABEL_MAP_PATH} "
        f"(labels={len(label_map)}, videos={len(segment_label_map)})"
    )


def collect_samples():
    label_map = load_json(LABEL_MAP_PATH)
    segment_label_map = load_json(SEGMENT_LABEL_MAP_PATH)

    # Reverse map for label name lookup
    id_to_label = {int(v): k for k, v in label_map.items()}

    samples = []
    missing_video_ids = []
    missing_files = []

    if not os.path.isdir(SEGMENTS_DIR):
        raise FileNotFoundError(f"Segments directory not found: {SEGMENTS_DIR}")

    for video_id in sorted(os.listdir(SEGMENTS_DIR)):
        video_path = os.path.join(SEGMENTS_DIR, video_id)
        if not os.path.isdir(video_path):
            continue
        if video_id not in segment_label_map:
            missing_video_ids.append(video_id)
            continue

        label_id = int(segment_label_map[video_id])
        label_name = id_to_label.get(label_id, None)

        for seg_name in sorted(os.listdir(video_path)):
            seg_path = os.path.join(video_path, seg_name)
            if not os.path.isdir(seg_path):
                continue
            skel_path = os.path.join(seg_path, 'skeleton_sequence.json')
            if not os.path.isfile(skel_path):
                missing_files.append(skel_path)
                continue

            rel_path = os.path.relpath(skel_path, ROOT).replace('\\', '/')
            samples.append({
                'video_id': video_id,
                'segment_id': seg_name,
                'skeleton_path': rel_path,
                'label': label_id,
                'label_name': label_name,
            })

    return samples, missing_video_ids, missing_files


def write_json(path, data):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def summarize(samples):
    total = len(samples)
    per_label = Counter(s['label'] for s in samples)
    per_video = Counter(s['video_id'] for s in samples)
    return {
        'total_samples': total,
        'per_label': dict(sorted(per_label.items())),
        'per_video': dict(sorted(per_video.items())),
    }


def main():
    parser = argparse.ArgumentParser(description='Build dataset annotations from frames/segments using label maps.')
    parser.add_argument('--output', default=os.path.join(ANNOTATIONS_DIR, 'dataset.json'), help='Output dataset JSON path')
    parser.add_argument('--summary', default=os.path.join(ANNOTATIONS_DIR, 'dataset_summary.json'), help='Output summary JSON path')
    parser.add_argument('--include_missing', action='store_true', help='Include lists of missing items in summary (video IDs and skeleton files)')
    args = parser.parse_args()

    ensure_annotations_dir()
    ensure_label_maps()
    samples, missing_vids, missing_files = collect_samples()

    write_json(args.output, samples)
    summary_payload = {
        'summary': summarize(samples)
    }
    if args.include_missing:
        summary_payload['missing_video_ids_in_map'] = sorted(missing_vids)
        summary_payload['missing_skeleton_files'] = sorted(missing_files)
    write_json(args.summary, summary_payload)

    print(f"Wrote dataset: {args.output} ({len(samples)} samples)")
    if missing_vids:
        print(f"Warning: {len(missing_vids)} video IDs not in segment_label_map.json: {', '.join(sorted(missing_vids))}")
    if missing_files:
        print(f"Warning: {len(missing_files)} missing skeleton_sequence.json files")


if __name__ == '__main__':
    main()
