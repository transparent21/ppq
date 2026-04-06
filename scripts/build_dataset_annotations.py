import argparse
import json
import os
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEGMENTS_DIR = os.path.join(ROOT, 'ppq_tcn_dataset', 'raw_data', 'frames', 'segments')
ANNOTATIONS_DIR = os.path.join(ROOT, 'ppq_tcn_dataset', 'annotations')
LABEL_MAP_PATH = os.path.join(ANNOTATIONS_DIR, 'label_map.json')
SEGMENT_LABEL_MAP_PATH = os.path.join(ANNOTATIONS_DIR, 'segment_label_map.json')


def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def ensure_annotations_dir():
    os.makedirs(ANNOTATIONS_DIR, exist_ok=True)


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
