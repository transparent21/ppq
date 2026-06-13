from __future__ import annotations

import json
import math
import re
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


LAB_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = LAB_ROOT.parent
DEFAULT_CONFIG_PATH = LAB_ROOT / "configs" / "hit800ms_t48.json"


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload) -> None:
    ensure_under_lab(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_text(path: Path, text: str) -> None:
    ensure_under_lab(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_config(path: Optional[Path] = None) -> Dict:
    return load_json(path or DEFAULT_CONFIG_PATH)


def resolve_project_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def resolve_lab_path(value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    return LAB_ROOT / path


def ensure_under_lab(path: Path) -> None:
    resolved = path.resolve()
    lab = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab)
    except ValueError as exc:
        raise ValueError(f"Refusing to write outside lab directory: {resolved}") from exc


def rel_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def parse_frame_rate(value: str) -> float:
    if not value:
        return 0.0
    if "/" in value:
        num, den = value.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f else 0.0
    return float(value)


def run_ffprobe(video_path: Path) -> Dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate,r_frame_rate,nb_frames,duration,width,height",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        payload = subprocess.check_output(cmd, text=True, encoding="utf-8", errors="ignore")
        data = json.loads(payload)
    except (FileNotFoundError, subprocess.CalledProcessError, json.JSONDecodeError):
        return {}
    streams = data.get("streams") or []
    return streams[0] if streams else {}


def video_metadata(video_path: Path, hit_header: Optional[Dict[str, str]] = None) -> Dict:
    hit_header = hit_header or {}
    stream = run_ffprobe(video_path)
    fps = parse_frame_rate(stream.get("avg_frame_rate", "0/1"))
    if fps <= 0:
        fps = parse_frame_rate(stream.get("r_frame_rate", "0/1"))
    if fps <= 0 and hit_header.get("Video FPS"):
        fps = float(hit_header["Video FPS"])

    duration = float(stream.get("duration") or 0.0)
    total_frames = int(stream.get("nb_frames") or 0)
    if total_frames <= 0 and hit_header.get("Total Frames"):
        total_frames = int(float(hit_header["Total Frames"]))
    if total_frames <= 0 and duration > 0 and fps > 0:
        total_frames = int(round(duration * fps))

    return {
        "fps": float(fps),
        "total_frames": int(total_frames),
        "duration_sec": float(duration),
        "width": int(stream.get("width") or 0),
        "height": int(stream.get("height") or 0),
        "metadata_source": "ffprobe" if stream else "hit_doc_header",
    }


def parse_hit_doc(path: Path) -> Tuple[Dict[str, str], List[Dict]]:
    header: Dict[str, str] = {}
    hits: List[Dict] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            match = re.match(r"#\s*([^:]+):\s*(.*)$", line)
            if match:
                header[match.group(1).strip()] = match.group(2).strip()
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            hits.append(
                {
                    "frame": int(parts[0]),
                    "time_sec": float(parts[1]),
                    "timecode": parts[2] if len(parts) > 2 else "",
                    "line_number": line_number,
                }
            )
        except ValueError:
            continue
    return header, hits


def find_videos(video_root: Path) -> Tuple[Dict[str, Path], Dict[str, List[Path]]]:
    by_id: Dict[str, Path] = {}
    duplicates: Dict[str, List[Path]] = {}
    for path in sorted(video_root.rglob("*.mp4")):
        if path.stat().st_size <= 1024:
            continue
        video_id = path.stem.zfill(3)
        if video_id in by_id:
            duplicates.setdefault(video_id, [by_id[video_id]]).append(path)
            continue
        by_id[video_id] = path
    return by_id, duplicates


def load_annotations(annotation_file: Path) -> List[Dict]:
    rows = load_json(annotation_file)
    if not isinstance(rows, list):
        raise ValueError(f"Annotation file must be a list: {annotation_file}")
    samples: List[Dict] = []
    required = {"video_id", "segment_id", "skeleton_path", "label", "label_name"}
    for row in rows:
        if not required.issubset(row):
            continue
        samples.append(
            {
                "video_id": str(row["video_id"]).zfill(3),
                "segment_id": str(row["segment_id"]),
                "skeleton_path": str(row["skeleton_path"]),
                "label": int(row["label"]),
                "label_name": str(row["label_name"]),
            }
        )
    return samples


def segment_ordinal(segment_id: str) -> int:
    match = re.search(r"_(\d+)$", str(segment_id))
    if not match:
        raise ValueError(f"Cannot infer hit ordinal from segment_id={segment_id!r}")
    return int(match.group(1))


def label_hist(rows: Sequence[Dict]) -> Dict[str, int]:
    hist = Counter(str(int(row["label"])) for row in rows)
    return {key: hist[key] for key in sorted(hist.keys(), key=int)}


def label_name_map(rows: Sequence[Dict]) -> Dict[str, str]:
    names: Dict[str, str] = {}
    for row in rows:
        names[str(int(row["label"]))] = str(row["label_name"])
    return {key: names[key] for key in sorted(names.keys(), key=int)}


def video_counts(rows: Sequence[Dict]) -> Dict[str, int]:
    counts = Counter(str(row["video_id"]).zfill(3) for row in rows)
    return {key: counts[key] for key in sorted(counts.keys())}


def fps_bucket(fps: float) -> str:
    return f"{fps:.2f}"


def markdown_table(headers: Sequence[str], rows: Iterable[Sequence]) -> str:
    out = ["| " + " | ".join(headers) + " |"]
    out.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        out.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(out)


def linspace_indices(start: float, end: float, count: int) -> List[int]:
    if count <= 0:
        raise ValueError("target_len must be positive")
    if count == 1:
        return [int(math.floor((start + end) / 2.0 + 0.5))]
    step = (end - start) / float(count - 1)
    return [int(math.floor(start + step * i + 0.5)) for i in range(count)]


def parse_frame_number(filename: str) -> Optional[int]:
    match = re.search(r"frame_(\d+)", str(filename))
    if not match:
        return None
    return int(match.group(1))
