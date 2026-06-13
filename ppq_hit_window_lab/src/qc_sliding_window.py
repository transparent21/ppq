#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from common import DEFAULT_CONFIG_PATH, load_config, load_json, resolve_lab_path, write_json
from render_window_qc import render_sample_image, render_sample_video


STATE_VERSION = 1


def parse_video_ids(value: str) -> List[str]:
    out: List[str] = []
    for item in value.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        out.append(item.zfill(3))
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Manage sliding-window QC overlay cache by video id")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--state_path", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Start or reset the sliding QC queue")
    init.add_argument("--start_video", default="001")
    init.add_argument("--window_size", type=int, default=3)
    init.add_argument("--prefetch_size", type=int, default=None)
    init.add_argument("--render_mode", choices=["images", "videos", "both"], default="videos")
    init.add_argument("--video_fps", type=float, default=8.0)
    init.add_argument("--max_width", type=int, default=960)
    init.add_argument("--overwrite", action="store_true")

    prepare = sub.add_parser("prepare", help="Render current and prefetched QC cache")
    prepare.add_argument("--render_mode", choices=["images", "videos", "both"], default=None)
    prepare.add_argument("--video_fps", type=float, default=None)
    prepare.add_argument("--max_width", type=int, default=None)
    prepare.add_argument("--overwrite", action="store_true")

    advance = sub.add_parser("advance", help="Confirm current videos and move the window forward")
    advance.add_argument("--problem_video_ids", default="")
    advance.add_argument("--note", default="")
    advance.add_argument("--keep_current_cache", action="store_true")
    advance.add_argument("--render_mode", choices=["images", "videos", "both"], default=None)
    advance.add_argument("--video_fps", type=float, default=None)
    advance.add_argument("--max_width", type=int, default=None)
    advance.add_argument("--overwrite", action="store_true")

    mark = sub.add_parser("mark-problem", help="Mark videos as problematic so their cache is preserved")
    mark.add_argument("--video_ids", required=True)
    mark.add_argument("--note", default="")

    unmark = sub.add_parser("unmark-problem", help="Remove videos from the problematic preserve list")
    unmark.add_argument("--video_ids", required=True)

    sub.add_parser("status", help="Show current queue status")
    return parser.parse_args()


def unique_video_ids(samples: Sequence[Dict]) -> List[str]:
    seen = set()
    ids: List[str] = []
    for sample in samples:
        video_id = str(sample["video_id"]).zfill(3)
        if video_id in seen:
            continue
        seen.add(video_id)
        ids.append(video_id)
    return ids


def samples_by_video(samples: Sequence[Dict]) -> Dict[str, List[Dict]]:
    by_video: Dict[str, List[Dict]] = {}
    for sample in samples:
        by_video.setdefault(str(sample["video_id"]).zfill(3), []).append(sample)
    return by_video


def default_paths(config: Dict, dataset_arg: Path | None, state_arg: Path | None) -> Dict[str, Path]:
    artifact_dir = resolve_lab_path(config["artifact_dir"])
    dataset_path = dataset_arg or artifact_dir / f"{config['name']}_dataset.json"
    root = artifact_dir / "qc_sliding_window" / dataset_path.stem
    state_path = state_arg or root / "state.json"
    cache_dir = root / "cache"
    return {"dataset": dataset_path, "root": root, "state": state_path, "cache": cache_dir}


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load_state(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"QC state not found. Run init first: {path}")
    return load_json(path)


def save_state(path: Path, state: Dict) -> None:
    state["updated_at"] = now_iso()
    write_json(path, state)


def next_ids(all_ids: Sequence[str], start_index: int, count: int) -> List[str]:
    if count <= 0 or start_index >= len(all_ids):
        return []
    return list(all_ids[start_index : min(len(all_ids), start_index + count)])


def index_after(all_ids: Sequence[str], ids: Sequence[str]) -> int:
    if not ids:
        return 0
    positions = [all_ids.index(video_id) for video_id in ids if video_id in all_ids]
    return max(positions) + 1 if positions else 0


def video_cache_dir(cache_dir: Path, video_id: str) -> Path:
    return cache_dir / str(video_id).zfill(3)


def remove_video_cache(cache_dir: Path, video_id: str) -> bool:
    path = video_cache_dir(cache_dir, video_id)
    if not path.exists():
        return False
    shutil.rmtree(path)
    return True


def render_videos(
    video_ids: Iterable[str],
    by_video: Dict[str, List[Dict]],
    cache_dir: Path,
    render_mode: str,
    video_fps: float,
    max_width: int,
    overwrite: bool,
) -> Dict[str, Dict]:
    results: Dict[str, Dict] = {}
    for video_id in video_ids:
        video_id = str(video_id).zfill(3)
        video_dir = video_cache_dir(cache_dir, video_id)
        image_dir = video_dir / "images"
        clip_dir = video_dir / "videos"
        video_results = {"images": [], "videos": []}
        for sample in by_video.get(video_id, []):
            if render_mode in {"images", "both"}:
                video_results["images"].append(render_sample_image(sample, image_dir, "middle", max_width, overwrite))
            if render_mode in {"videos", "both"}:
                video_results["videos"].append(render_sample_video(sample, clip_dir, video_fps, max_width, overwrite))
        manifest = {
            "video_id": video_id,
            "render_mode": render_mode,
            "video_fps": video_fps,
            "max_width": max_width,
            "sample_count": len(by_video.get(video_id, [])),
            "results": video_results,
        }
        write_json(video_dir / "render_manifest.json", manifest)
        flat = video_results["images"] + video_results["videos"]
        results[video_id] = {
            "sample_count": len(by_video.get(video_id, [])),
            "artifact_dir": str(video_dir),
            "ok": sum(1 for row in flat if row.get("ok")),
            "total": len(flat),
        }
    return results


def merge_settings(state: Dict, args: argparse.Namespace) -> Dict:
    settings = dict(state.get("render_settings", {}))
    for key in ("render_mode", "video_fps", "max_width"):
        value = getattr(args, key, None)
        if value is not None:
            settings[key] = value
    settings.setdefault("render_mode", "videos")
    settings.setdefault("video_fps", 8.0)
    settings.setdefault("max_width", 960)
    return settings


def print_status(state: Dict, cache_dir: Path) -> None:
    payload = {
        "current": state.get("current_video_ids", []),
        "prefetch": state.get("prefetch_video_ids", []),
        "next_start_index": state.get("next_start_index"),
        "problem_video_ids": sorted(state.get("problem_videos", {}).keys()),
        "reviewed_ok": state.get("reviewed_ok", []),
        "cache_dir": str(cache_dir),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = default_paths(config, args.dataset, args.state_path)
    samples = load_json(paths["dataset"])
    all_ids = unique_video_ids(samples)
    by_video = samples_by_video(samples)

    if args.command == "init":
        start_video = str(args.start_video).zfill(3)
        if start_video not in all_ids:
            raise ValueError(f"Unknown start video id: {start_video}")
        start_index = all_ids.index(start_video)
        prefetch_size = args.prefetch_size if args.prefetch_size is not None else args.window_size
        current = next_ids(all_ids, start_index, args.window_size)
        prefetch = next_ids(all_ids, start_index + len(current), prefetch_size)
        state = {
            "version": STATE_VERSION,
            "created_at": now_iso(),
            "dataset": str(paths["dataset"]),
            "window_size": args.window_size,
            "prefetch_size": prefetch_size,
            "current_video_ids": current,
            "prefetch_video_ids": prefetch,
            "next_start_index": start_index + len(current) + len(prefetch),
            "problem_videos": {},
            "reviewed_ok": [],
            "render_settings": {
                "render_mode": args.render_mode,
                "video_fps": args.video_fps,
                "max_width": args.max_width,
            },
        }
        save_state(paths["state"], state)
        render_ids = current + prefetch
        results = render_videos(render_ids, by_video, paths["cache"], args.render_mode, args.video_fps, args.max_width, args.overwrite)
        print(json.dumps({"state": str(paths["state"]), "rendered": results, "current": current, "prefetch": prefetch}, ensure_ascii=False, indent=2))
        return

    state = load_state(paths["state"])

    if args.command == "status":
        print_status(state, paths["cache"])
        return

    if args.command == "mark-problem":
        for video_id in parse_video_ids(args.video_ids):
            state.setdefault("problem_videos", {})[video_id] = {"note": args.note, "marked_at": now_iso()}
        save_state(paths["state"], state)
        print_status(state, paths["cache"])
        return

    if args.command == "unmark-problem":
        for video_id in parse_video_ids(args.video_ids):
            state.setdefault("problem_videos", {}).pop(video_id, None)
        save_state(paths["state"], state)
        print_status(state, paths["cache"])
        return

    settings = merge_settings(state, args)
    if args.command == "prepare":
        render_ids = state.get("current_video_ids", []) + state.get("prefetch_video_ids", [])
        results = render_videos(
            render_ids,
            by_video,
            paths["cache"],
            settings["render_mode"],
            float(settings["video_fps"]),
            int(settings["max_width"]),
            args.overwrite,
        )
        state["render_settings"] = settings
        save_state(paths["state"], state)
        print(json.dumps({"rendered": results, "current": state.get("current_video_ids", []), "prefetch": state.get("prefetch_video_ids", [])}, ensure_ascii=False, indent=2))
        return

    if args.command == "advance":
        for video_id in parse_video_ids(args.problem_video_ids):
            state.setdefault("problem_videos", {})[video_id] = {"note": args.note, "marked_at": now_iso()}
        current = list(state.get("current_video_ids", []))
        problem = set(state.get("problem_videos", {}).keys())
        removed: List[str] = []
        preserved: List[str] = []
        for video_id in current:
            if video_id in problem or args.keep_current_cache:
                preserved.append(video_id)
                continue
            if remove_video_cache(paths["cache"], video_id):
                removed.append(video_id)
            state.setdefault("reviewed_ok", []).append(video_id)

        new_current = list(state.get("prefetch_video_ids", []))
        prefetch_size = int(state.get("prefetch_size") or state.get("window_size") or len(new_current) or 3)
        new_prefetch = next_ids(all_ids, int(state.get("next_start_index", index_after(all_ids, new_current))), prefetch_size)
        state["current_video_ids"] = new_current
        state["prefetch_video_ids"] = new_prefetch
        state["next_start_index"] = int(state.get("next_start_index", 0)) + len(new_prefetch)
        state["render_settings"] = settings
        save_state(paths["state"], state)
        rendered = render_videos(
            new_prefetch,
            by_video,
            paths["cache"],
            settings["render_mode"],
            float(settings["video_fps"]),
            int(settings["max_width"]),
            args.overwrite,
        )
        print(
            json.dumps(
                {
                    "removed_cache": removed,
                    "preserved_cache": preserved,
                    "current": new_current,
                    "prefetch": new_prefetch,
                    "rendered_prefetch": rendered,
                    "state": str(paths["state"]),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return


if __name__ == "__main__":
    main()
