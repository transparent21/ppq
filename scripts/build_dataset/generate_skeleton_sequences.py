#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import util


PointXY = Tuple[float, float]


class BackendRegistry:
    def __init__(self) -> None:
        self._builders: Dict[str, Callable[[str], object]] = {}

    def register(self, name: str, builder: Callable[[str], object]) -> None:
        self._builders[name] = builder

    def build(self, name: str, model_path: str):
        if name not in self._builders:
            raise ValueError(f"Unknown pose backend: {name}. Available: {sorted(self._builders.keys())}")
        return self._builders[name](model_path)


BODY_BACKENDS = BackendRegistry()
HAND_BACKENDS = BackendRegistry()


def _build_openpose_body(model_path: str):
    from src.body import Body as OpenPoseBody

    return OpenPoseBody(model_path)


def _build_openpose_hand(model_path: str):
    from src.hand import Hand as OpenPoseHand

    return OpenPoseHand(model_path)


BODY_BACKENDS.register("openpose", _build_openpose_body)
HAND_BACKENDS.register("openpose", _build_openpose_hand)


class Body:
    # Wrapper to keep API stable while allowing backend replacement.
    def __init__(self, model_path: str, backend: Optional[str] = None):
        backend_name = backend or os.getenv("PPQ_BODY_BACKEND", "openpose")
        self.impl = BODY_BACKENDS.build(backend_name, model_path)

    def __call__(self, image_bgr: np.ndarray):
        return self.impl(image_bgr)


class Hand:
    # Wrapper to keep API stable while allowing backend replacement.
    def __init__(self, model_path: str, backend: Optional[str] = None):
        backend_name = backend or os.getenv("PPQ_HAND_BACKEND", "openpose")
        self.impl = HAND_BACKENDS.build(backend_name, model_path)

    def __call__(self, image_bgr: np.ndarray):
        return self.impl(image_bgr)


def _zero_hand_points() -> List[List[float]]:
    return [[0.0, 0.0, 1.0] for _ in range(21)]


def _person_keypoints_from_subset_row(candidate: np.ndarray, subset_row: np.ndarray) -> List[List[float]]:
    body_points: List[List[float]] = []
    for j in range(18):
        idx = int(subset_row[j])
        if idx < 0 or idx >= len(candidate):
            body_points.append([0.0, 0.0, 0.0])
            continue
        x, y, score = candidate[idx][0], candidate[idx][1], candidate[idx][2]
        body_points.append([float(x), float(y), float(score)])
    return body_points


def _bbox_from_body(body_points: Sequence[Sequence[float]]) -> List[int]:
    valid = [(p[0], p[1]) for p in body_points if p[2] > 0 and (p[0] != 0 or p[1] != 0)]
    if not valid:
        return [0, 0, 0, 0]

    xs = [p[0] for p in valid]
    ys = [p[1] for p in valid]
    x1, x2 = int(min(xs)), int(max(xs))
    y1, y2 = int(min(ys)), int(max(ys))
    return [x1, y1, max(0, x2 - x1), max(0, y2 - y1)]


def _bbox_center(bbox: Sequence[int]) -> Tuple[float, float]:
    x, y, w, h = bbox
    return float(x) + float(w) / 2.0, float(y) + float(h) / 2.0


def _choose_person_index(
    candidate: np.ndarray,
    subset: np.ndarray,
    strategy: str,
    fixed_index: Optional[int],
    point_xy: Optional[PointXY],
    frame_shape: Tuple[int, int],
) -> Optional[int]:
    if subset is None or len(subset) == 0:
        return None

    bboxes = []
    for i in range(len(subset)):
        body = _person_keypoints_from_subset_row(candidate, subset[i])
        bboxes.append(_bbox_from_body(body))

    if strategy == "fixed_index":
        if fixed_index is None:
            return 0
        if fixed_index < 0:
            return 0
        return min(fixed_index, len(subset) - 1)

    if strategy == "largest_first":
        areas = [b[2] * b[3] for b in bboxes]
        return int(np.argmax(areas))

    if strategy == "center_first":
        h, w = frame_shape
        center = (w / 2.0, h / 2.0)
        d2 = []
        for b in bboxes:
            cx, cy = _bbox_center(b)
            d2.append((cx - center[0]) ** 2 + (cy - center[1]) ** 2)
        return int(np.argmin(d2))

    if strategy == "point_first":
        if point_xy is None:
            raise ValueError("strategy=point_first requires point_xy")
        d2 = []
        for b in bboxes:
            cx, cy = _bbox_center(b)
            d2.append((cx - point_xy[0]) ** 2 + (cy - point_xy[1]) ** 2)
        return int(np.argmin(d2))

    raise ValueError(f"Unsupported strategy: {strategy}")


def _extract_hand_points_for_person(
    frame_bgr: np.ndarray,
    candidate: np.ndarray,
    subset_row: np.ndarray,
    hand_estimation: Hand,
) -> Dict[str, List[List[float]]]:
    hands = {"left": _zero_hand_points(), "right": _zero_hand_points()}

    person_subset = np.expand_dims(subset_row.astype(int), axis=0)
    hands_list = util.handDetect(candidate, person_subset, frame_bgr)
    if not hands_list:
        return hands

    best_by_side: Dict[str, Tuple[int, int, int, bool]] = {}
    for x, y, w, is_left in hands_list:
        side = "left" if is_left else "right"
        if side not in best_by_side or w > best_by_side[side][2]:
            best_by_side[side] = (x, y, w, is_left)

    for side, (x, y, w, _is_left) in best_by_side.items():
        crop = frame_bgr[y:y + w, x:x + w, :]
        if crop.size == 0:
            continue
        peaks = hand_estimation(crop)
        pts = _zero_hand_points()
        if peaks is None or len(peaks) == 0:
            hands[side] = pts
            continue

        peaks = np.asarray(peaks)
        for i in range(min(21, len(peaks))):
            px, py = float(peaks[i][0]), float(peaks[i][1])
            if px == 0.0 and py == 0.0:
                pts[i] = [0.0, 0.0, 1.0]
            else:
                pts[i] = [px + float(x), py + float(y), 1.0]
        hands[side] = pts

    return hands


def process_segment(
    seg_dir: Path,
    body_estimation: Body,
    hand_estimation: Optional[Hand],
    strategy: str = "largest_first",
    fixed_index: Optional[int] = None,
    point_xy: Optional[PointXY] = None,
    include_hands: bool = False,
) -> Path:
    seg_path = Path(seg_dir)
    frame_paths = sorted([p for p in seg_path.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    if not frame_paths:
        raise RuntimeError(f"No frame images found in segment: {seg_path}")

    segment_id = seg_path.name
    video_id = seg_path.parent.name
    frames_payload: List[Dict] = []

    for frame_path in frame_paths:
        frame = cv2.imread(str(frame_path))
        if frame is None:
            continue

        candidate, subset = body_estimation(frame)
        chosen_idx = _choose_person_index(
            candidate=candidate,
            subset=subset,
            strategy=strategy,
            fixed_index=fixed_index,
            point_xy=point_xy,
            frame_shape=frame.shape[:2],
        )
        if chosen_idx is None:
            continue

        body_points = _person_keypoints_from_subset_row(candidate, subset[chosen_idx])
        person_bbox = _bbox_from_body(body_points)

        if include_hands and hand_estimation is not None:
            hands = _extract_hand_points_for_person(
                frame_bgr=frame,
                candidate=candidate,
                subset_row=subset[chosen_idx],
                hand_estimation=hand_estimation,
            )
        else:
            hands = {"left": _zero_hand_points(), "right": _zero_hand_points()}

        frames_payload.append(
            {
                "filename": frame_path.name,
                "person_bbox": person_bbox,
                "body": body_points,
                "hands": hands,
            }
        )

    payload = {
        "segment_id": segment_id,
        "video_id": video_id,
        "strategy": strategy,
        "frames": frames_payload,
    }
    out_json = seg_path / "skeleton_sequence.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    return out_json


def get_point_xy_interactive(image_path: str) -> PointXY:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    win_name = "Select target point and press Enter"
    state = {"point": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["point"] = (float(x), float(y))

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        canvas = image.copy()
        if state["point"] is not None:
            x, y = int(state["point"][0]), int(state["point"][1])
            cv2.drawMarker(canvas, (x, y), (0, 255, 0), markerType=cv2.MARKER_CROSS, markerSize=24, thickness=2)
            cv2.circle(canvas, (x, y), 8, (0, 255, 0), 2)

        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        # Enter confirms, Esc/Q cancels.
        if key in (13, 10):
            if state["point"] is None:
                continue
            break
        if key in (27, ord("q"), ord("Q")):
            cv2.destroyWindow(win_name)
            raise RuntimeError("Point selection canceled")

    cv2.destroyWindow(win_name)
    return state["point"]


def _iter_segment_dirs(segments_root: Path, video_id: Optional[str]) -> List[Path]:
    if video_id:
        vdir = segments_root / video_id
        if not vdir.exists():
            return []
        return sorted([p for p in vdir.iterdir() if p.is_dir()], key=lambda p: p.name)

    out: List[Path] = []
    for vdir in sorted([p for p in segments_root.iterdir() if p.is_dir()], key=lambda p: p.name):
        out.extend(sorted([p for p in vdir.iterdir() if p.is_dir()], key=lambda p: p.name))
    return out


def _read_point_map(path: Optional[str]) -> Dict[str, PointXY]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    out: Dict[str, PointXY] = {}
    for k, v in payload.items():
        if not isinstance(v, (list, tuple)) or len(v) != 2:
            continue
        out[str(k)] = (float(v[0]), float(v[1]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate skeleton_sequence.json from segment frame folders")
    parser.add_argument("--segments_root", type=str, default=str(ROOT / "ppq_tcn_dataset" / "raw_data" / "frames" / "segments"))
    parser.add_argument("--video_id", type=str, default=None)
    parser.add_argument("--strategy", type=str, default="largest_first", choices=["largest_first", "center_first", "fixed_index", "point_first"])
    parser.add_argument("--fixed_index", type=int, default=None)
    parser.add_argument("--point", type=float, nargs=2, default=None)
    parser.add_argument("--point_map", type=str, default=None)
    parser.add_argument("--interactive_point", action="store_true")
    parser.add_argument("--include_hands", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--body_model", type=str, default=str(ROOT / "model" / "body_pose_model.pth"))
    parser.add_argument("--hand_model", type=str, default=str(ROOT / "model" / "hand_pose_model.pth"))
    args = parser.parse_args()

    body_estimation = Body(args.body_model)
    hand_estimation = Hand(args.hand_model)

    seg_dirs = _iter_segment_dirs(Path(args.segments_root), args.video_id.zfill(3) if args.video_id else None)
    if not seg_dirs:
        raise RuntimeError("No segment folders found")

    point_map = _read_point_map(args.point_map)
    global_point = tuple(args.point) if args.point is not None else None
    resolved_points: Dict[str, PointXY] = {}

    for seg_dir in seg_dirs:
        out_json = seg_dir / "skeleton_sequence.json"
        if out_json.exists() and not args.overwrite:
            continue

        this_video_id = seg_dir.parent.name
        point_xy = None
        if args.strategy == "point_first":
            if this_video_id in point_map:
                point_xy = point_map[this_video_id]
            elif global_point is not None:
                point_xy = global_point
            elif args.interactive_point:
                first_frame = sorted([p for p in seg_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])[0]
                point_xy = get_point_xy_interactive(str(first_frame))
            else:
                raise ValueError("strategy=point_first requires --point, --point_map, or --interactive_point")
            resolved_points[this_video_id] = point_xy

        process_segment(
            seg_dir=seg_dir,
            body_estimation=body_estimation,
            hand_estimation=hand_estimation,
            strategy=args.strategy,
            fixed_index=args.fixed_index,
            point_xy=point_xy,
            include_hands=args.include_hands,
        )
        print(f"[OK] {out_json}")

    if resolved_points:
        points_out = ROOT / "ppq_tcn_dataset" / "annotations" / "points_used.json"
        with open(points_out, "w", encoding="utf-8") as f:
            json.dump({k: [v[0], v[1]] for k, v in sorted(resolved_points.items())}, f, ensure_ascii=False, indent=2)
        print(f"[POINT] Saved: {points_out}")


if __name__ == "__main__":
    main()
