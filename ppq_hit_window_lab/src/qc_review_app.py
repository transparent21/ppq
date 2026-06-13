#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
import subprocess
import sys
import time
import cv2
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Sequence
from urllib.parse import parse_qs, unquote, urlparse

from common import DEFAULT_CONFIG_PATH, load_config, load_json, resolve_lab_path, write_json
from qc_sliding_window import (
    default_paths,
    index_after,
    next_ids,
    now_iso,
    render_videos,
    samples_by_video,
    unique_video_ids,
    video_cache_dir,
)


APP_DIR = Path(__file__).resolve().parents[1] / "web" / "qc_review_app"
DEFAULT_PAGE_SIZE = 24
QC_POSTPROCESS_NAME = "hit800ms_t48_qc"
RELABEL_REVIEW_NAME = "hit800ms_t48_qc_relabel_review"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run the local QC review web app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--state_path", type=Path, default=None)
    return parser.parse_args()


def load_state(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"QC state not found. Run qc_sliding_window.py init first: {path}")
    state = load_json(path)
    state.setdefault("problem_segments", {})
    state.setdefault("problem_videos", {})
    state.setdefault("reviewed_ok_segments", [])
    return state


def save_state(path: Path, state: Dict) -> None:
    state["updated_at"] = now_iso()
    write_json(path, state)


def sample_index(samples: Sequence[Dict]) -> Dict[str, Dict]:
    return {str(row["segment_id"]): row for row in samples}


def clip_path(cache_dir: Path, segment_id: str, video_id: str) -> Path:
    return video_cache_dir(cache_dir, video_id) / "videos" / f"{video_id}_{segment_id}_overlay.mp4"


def browser_clip_path(cache_dir: Path, segment_id: str, video_id: str) -> Path:
    return video_cache_dir(cache_dir, video_id) / "videos_h264" / f"{video_id}_{segment_id}_overlay.mp4"


def media_url(video_id: str, segment_id: str) -> str:
    return f"/media/{video_id}/{video_id}_{segment_id}_overlay.mp4"


def postprocess_dir(paths: Dict[str, Path]) -> Path:
    return paths["root"].parents[1] / "qc_postprocess" / QC_POSTPROCESS_NAME


def read_json_or(path: Path, fallback):
    if not path.exists():
        return fallback
    return load_json(path)


def ensure_browser_clip(source_path: Path, target_path: Path) -> Path:
    if target_path.exists() and target_path.stat().st_size > 1024 and target_path.stat().st_mtime >= source_path.stat().st_mtime:
        return target_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(target_path.stem + "_tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True)
    tmp_path.replace(target_path)
    return target_path


class App:
    def __init__(self, config: Dict, paths: Dict[str, Path]):
        self.config = config
        self.paths = paths
        self.samples = load_json(paths["dataset"])
        self.all_ids = unique_video_ids(self.samples)
        self.by_video = samples_by_video(self.samples)
        self.by_segment = sample_index(self.samples)
        self.postprocess_dir = postprocess_dir(paths)

    def relabel_segments(self) -> List[Dict]:
        return read_json_or(self.postprocess_dir / "relabel_segments.json", [])

    def relabel_points(self) -> Dict:
        return read_json_or(self.postprocess_dir / "relabel_points.json", {})

    def state(self) -> Dict:
        return load_state(self.paths["state"])

    def save_state(self, state: Dict) -> None:
        save_state(self.paths["state"], state)

    def list_clips(self, query: Dict[str, List[str]]) -> Dict:
        state = self.state()
        scope = query.get("scope", ["current"])[0]
        video_filter = query.get("video_id", [""])[0].strip()
        status = query.get("status", ["all"])[0]
        page = max(1, int(query.get("page", ["1"])[0] or 1))
        page_size = max(1, min(96, int(query.get("page_size", [str(DEFAULT_PAGE_SIZE)])[0] or DEFAULT_PAGE_SIZE)))

        if scope == "all_dataset":
            video_ids = list(self.all_ids)
        elif scope == "prefetch":
            video_ids = list(state.get("prefetch_video_ids", []))
        elif scope == "all_loaded":
            video_ids = list(state.get("current_video_ids", [])) + list(state.get("prefetch_video_ids", []))
        else:
            video_ids = list(state.get("current_video_ids", []))
        if video_filter:
            video_ids = [video_filter.zfill(3)] if video_filter.zfill(3) in video_ids else []

        problem_segments = state.get("problem_segments", {})
        clips: List[Dict] = []
        for video_id in video_ids:
            for sample in self.by_video.get(video_id, []):
                segment_id = str(sample["segment_id"])
                marked = segment_id in problem_segments
                if status == "problem" and not marked:
                    continue
                if status == "clean" and marked:
                    continue
                path = clip_path(self.paths["cache"], segment_id, video_id)
                browser_path = browser_clip_path(self.paths["cache"], segment_id, video_id)
                version_source = browser_path if browser_path.exists() else path
                version = int(version_source.stat().st_mtime) if version_source.exists() else 0
                clips.append(
                    {
                        "video_id": video_id,
                        "segment_id": segment_id,
                        "label_name": sample.get("label_name", ""),
                        "hit_frame": sample.get("hit_frame"),
                        "quality_flags": sample.get("quality_flags", []),
                        "exists": path.exists(),
                        "browser_ready": browser_path.exists() and browser_path.stat().st_size > 1024,
                        "size": path.stat().st_size if path.exists() else 0,
                        "src": f"{media_url(video_id, segment_id)}?v={version}",
                        "marked": marked,
                        "problem": problem_segments.get(segment_id),
                    }
                )

        total = len(clips)
        start = (page - 1) * page_size
        end = start + page_size
        return {
            "clips": clips[start:end],
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": max(1, (total + page_size - 1) // page_size),
            "scope": scope,
            "video_ids": video_ids,
        }

    def overview(self) -> Dict:
        state = self.state()
        problem_segments = state.get("problem_segments", {})
        loaded = list(state.get("current_video_ids", [])) + list(state.get("prefetch_video_ids", []))
        counts = {}
        for video_id in loaded:
            clips = self.by_video.get(video_id, [])
            counts[video_id] = {
                "samples": len(clips),
                "problems": sum(1 for row in clips if str(row["segment_id"]) in problem_segments),
                "cached": sum(1 for row in clips if clip_path(self.paths["cache"], str(row["segment_id"]), video_id).exists()),
            }
        return {
            "current": state.get("current_video_ids", []),
            "prefetch": state.get("prefetch_video_ids", []),
            "all_video_ids": self.all_ids,
            "dataset_sample_count": len(self.samples),
            "dataset_video_count": len(self.all_ids),
            "next_start_index": state.get("next_start_index"),
            "problem_segment_count": len(problem_segments),
            "problem_video_count": len({item.get("video_id") for item in problem_segments.values()}),
            "counts": counts,
            "cache_dir": str(self.paths["cache"]),
            "state_path": str(self.paths["state"]),
        }

    def mark(self, payload: Dict) -> Dict:
        state = self.state()
        segment_id = str(payload.get("segment_id", "")).strip()
        if segment_id not in self.by_segment:
            raise ValueError(f"Unknown segment_id: {segment_id}")
        sample = self.by_segment[segment_id]
        entry = {
            "video_id": str(sample["video_id"]).zfill(3),
            "segment_id": segment_id,
            "label_name": sample.get("label_name", ""),
            "problem_type": str(payload.get("problem_type") or "problem"),
            "note": str(payload.get("note") or ""),
            "marked_at": now_iso(),
        }
        state.setdefault("problem_segments", {})[segment_id] = entry
        self.save_state(state)
        return {"ok": True, "problem": entry, "overview": self.overview()}

    def unmark(self, payload: Dict) -> Dict:
        state = self.state()
        segment_id = str(payload.get("segment_id", "")).strip()
        removed = state.setdefault("problem_segments", {}).pop(segment_id, None)
        self.save_state(state)
        return {"ok": True, "removed": removed, "overview": self.overview()}

    def relabel_overview(self, query: Dict[str, List[str]]) -> Dict:
        rows = self.relabel_segments()
        points = self.relabel_points()
        status = query.get("status", ["all"])[0]
        video_filter = query.get("video_id", [""])[0].strip()
        page = max(1, int(query.get("page", ["1"])[0] or 1))
        page_size = max(1, min(96, int(query.get("page_size", [str(DEFAULT_PAGE_SIZE)])[0] or DEFAULT_PAGE_SIZE)))
        if video_filter:
            rows = [row for row in rows if str(row["video_id"]).zfill(3) == video_filter.zfill(3)]
        if status == "done":
            rows = [row for row in rows if str(row["segment_id"]) in points]
        elif status == "todo":
            rows = [row for row in rows if str(row["segment_id"]) not in points]
        total = len(rows)
        start = (page - 1) * page_size
        page_rows = []
        for row in rows[start : start + page_size]:
            segment_id = str(row["segment_id"])
            point = points.get(segment_id)
            page_rows.append(
                {
                    **row,
                    "image_src": f"/relabel_frame/{row['video_id']}/{segment_id}.jpg?v={int(point.get('saved_at_epoch', 0)) if point else 0}",
                    "point": point,
                    "done": point is not None,
                }
            )
        video_ids = sorted({str(row["video_id"]).zfill(3) for row in self.relabel_segments()})
        return {
            "segments": page_rows,
            "page": page,
            "page_size": page_size,
            "total": total,
            "total_pages": max(1, (total + page_size - 1) // page_size),
            "video_ids": video_ids,
            "done_count": sum(1 for row in self.relabel_segments() if str(row["segment_id"]) in points),
            "todo_count": sum(1 for row in self.relabel_segments() if str(row["segment_id"]) not in points),
            "postprocess_dir": str(self.postprocess_dir),
        }

    def save_relabel_point(self, payload: Dict) -> Dict:
        segment_id = str(payload.get("segment_id", "")).strip()
        row = self.by_segment.get(segment_id)
        if row is None:
            raise ValueError(f"Unknown segment_id: {segment_id}")
        x = float(payload["x"])
        y = float(payload["y"])
        x_percent = float(payload.get("x_percent", 0.0))
        y_percent = float(payload.get("y_percent", 0.0))
        points = self.relabel_points()
        entry = {
            "video_id": str(row["video_id"]).zfill(3),
            "segment_id": segment_id,
            "frame_index": int(row["hit_frame"]),
            "x": x,
            "y": y,
            "x_percent": x_percent,
            "y_percent": y_percent,
            "saved_at": now_iso(),
        }
        entry["saved_at_epoch"] = int(time.time())
        points[segment_id] = entry
        write_json(self.postprocess_dir / "relabel_points.json", points)
        return {"ok": True, "point": entry, "overview": self.relabel_overview({})}

    def delete_relabel_point(self, payload: Dict) -> Dict:
        segment_id = str(payload.get("segment_id", "")).strip()
        points = self.relabel_points()
        removed = points.pop(segment_id, None)
        write_json(self.postprocess_dir / "relabel_points.json", points)
        return {"ok": True, "removed": removed, "overview": self.relabel_overview({})}

    def relabel_review_clips(self, query: Dict[str, List[str]]) -> Dict:
        dataset_path = self.paths["root"].parents[1] / "hit800ms_t48_qc_final_dataset.json"
        rows = load_json(dataset_path)
        relabel_ids = {str(row["segment_id"]) for row in self.relabel_segments()}
        rows = [row for row in rows if str(row["segment_id"]) in relabel_ids]
        video_filter = query.get("video_id", [""])[0].strip()
        if video_filter:
            rows = [row for row in rows if str(row["video_id"]).zfill(3) == video_filter.zfill(3)]
        page = max(1, int(query.get("page", ["1"])[0] or 1))
        page_size = max(1, min(96, int(query.get("page_size", [str(DEFAULT_PAGE_SIZE)])[0] or DEFAULT_PAGE_SIZE)))
        cache_dir = self.paths["root"].parents[1] / "qc_relabel_review" / RELABEL_REVIEW_NAME / "cache"
        clips = []
        for row in rows:
            video_id = str(row["video_id"]).zfill(3)
            segment_id = str(row["segment_id"])
            source = video_cache_dir(cache_dir, video_id) / "videos" / f"{video_id}_{segment_id}_overlay.mp4"
            browser = video_cache_dir(cache_dir, video_id) / "videos_h264" / f"{video_id}_{segment_id}_overlay.mp4"
            version_source = browser if browser.exists() else source
            version = int(version_source.stat().st_mtime) if version_source.exists() else 0
            clips.append(
                {
                    "video_id": video_id,
                    "segment_id": segment_id,
                    "label_name": row.get("label_name", ""),
                    "hit_frame": row.get("hit_frame"),
                    "exists": source.exists(),
                    "browser_ready": browser.exists() and browser.stat().st_size > 1024,
                    "src": f"/relabel_review_media/{video_id}/{video_id}_{segment_id}_overlay.mp4?v={version}",
                }
            )
        total = len(clips)
        start = (page - 1) * page_size
        video_ids = sorted({str(row["video_id"]).zfill(3) for row in rows})
        return {"clips": clips[start : start + page_size], "page": page, "page_size": page_size, "total": total, "total_pages": max(1, (total + page_size - 1) // page_size), "video_ids": video_ids}

    def advance(self) -> Dict:
        state = self.state()
        current = list(state.get("current_video_ids", []))
        marked = set(state.get("problem_segments", {}).keys())
        removed: List[str] = []
        preserved: List[str] = []
        reviewed_ok = set(state.get("reviewed_ok_segments", []))

        for video_id in current:
            video_dir = video_cache_dir(self.paths["cache"], video_id)
            for sample in self.by_video.get(video_id, []):
                segment_id = str(sample["segment_id"])
                path = clip_path(self.paths["cache"], segment_id, video_id)
                browser_path = browser_clip_path(self.paths["cache"], segment_id, video_id)
                if segment_id in marked:
                    if path.exists():
                        preserved.append(segment_id)
                    continue
                if path.exists():
                    path.unlink()
                    removed.append(segment_id)
                if browser_path.exists():
                    browser_path.unlink()
                reviewed_ok.add(segment_id)
            videos_dir = video_dir / "videos"
            if videos_dir.exists() and not any(videos_dir.iterdir()):
                shutil.rmtree(videos_dir)
            browser_dir = video_dir / "videos_h264"
            if browser_dir.exists() and not any(browser_dir.iterdir()):
                shutil.rmtree(browser_dir)
            if video_dir.exists() and not any(video_dir.iterdir()):
                shutil.rmtree(video_dir)

        new_current = list(state.get("prefetch_video_ids", []))
        prefetch_size = int(state.get("prefetch_size") or state.get("window_size") or len(new_current) or 3)
        start_index = int(state.get("next_start_index", index_after(self.all_ids, new_current)))
        new_prefetch = next_ids(self.all_ids, start_index, prefetch_size)
        settings = dict(state.get("render_settings", {}))
        settings.setdefault("render_mode", "videos")
        settings.setdefault("video_fps", 8.0)
        settings.setdefault("max_width", 960)

        state["current_video_ids"] = new_current
        state["prefetch_video_ids"] = new_prefetch
        state["next_start_index"] = start_index + len(new_prefetch)
        state["reviewed_ok_segments"] = sorted(reviewed_ok)
        self.save_state(state)

        rendered = render_videos(
            new_prefetch,
            self.by_video,
            self.paths["cache"],
            str(settings["render_mode"]),
            float(settings["video_fps"]),
            int(settings["max_width"]),
            False,
        )
        return {
            "ok": True,
            "removed_segments": removed,
            "preserved_problem_segments": preserved,
            "current": new_current,
            "prefetch": new_prefetch,
            "rendered_prefetch": rendered,
            "overview": self.overview(),
        }


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            sys.stdout.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

        def send_json(self, payload, status: int = 200) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def read_json(self) -> Dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/state":
                    self.send_json(app.overview())
                    return
                if parsed.path == "/api/clips":
                    self.send_json(app.list_clips(parse_qs(parsed.query)))
                    return
                if parsed.path == "/api/relabel/segments":
                    self.send_json(app.relabel_overview(parse_qs(parsed.query)))
                    return
                if parsed.path == "/api/relabel_review/clips":
                    self.send_json(app.relabel_review_clips(parse_qs(parsed.query)))
                    return
                if parsed.path.startswith("/relabel_frame/"):
                    self.serve_relabel_frame(parsed.path)
                    return
                if parsed.path.startswith("/relabel_review_media/"):
                    self.serve_relabel_review_media(parsed.path)
                    return
                if parsed.path.startswith("/media/"):
                    self.serve_media(parsed.path)
                    return
                self.serve_static(parsed.path)
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=500)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            try:
                payload = self.read_json()
                if parsed.path == "/api/mark":
                    self.send_json(app.mark(payload))
                    return
                if parsed.path == "/api/unmark":
                    self.send_json(app.unmark(payload))
                    return
                if parsed.path == "/api/relabel/point":
                    self.send_json(app.save_relabel_point(payload))
                    return
                if parsed.path == "/api/relabel/unpoint":
                    self.send_json(app.delete_relabel_point(payload))
                    return
                if parsed.path == "/api/advance":
                    self.send_json(app.advance())
                    return
                self.send_json({"ok": False, "error": "Unknown endpoint"}, status=404)
            except Exception as exc:
                self.send_json({"ok": False, "error": str(exc)}, status=500)

        def serve_static(self, path_value: str) -> None:
            rel = "index.html" if path_value in {"", "/"} else path_value.lstrip("/")
            path = (APP_DIR / rel).resolve()
            if not str(path).startswith(str(APP_DIR.resolve())) or not path.exists():
                self.send_error(404)
                return
            data = path.read_bytes()
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def serve_media(self, path_value: str) -> None:
            parts = [unquote(part) for part in path_value.split("/") if part]
            if len(parts) != 3:
                self.send_error(404)
                return
            _, video_id, filename = parts
            path = (video_cache_dir(app.paths["cache"], video_id) / "videos" / filename).resolve()
            cache_root = app.paths["cache"].resolve()
            if not str(path).startswith(str(cache_root)) or not path.exists():
                self.send_error(404)
                return
            segment_id = filename.removeprefix(f"{video_id}_").removesuffix("_overlay.mp4")
            browser_path = browser_clip_path(app.paths["cache"], segment_id, video_id).resolve()
            if str(browser_path).startswith(str(cache_root)):
                path = ensure_browser_clip(path, browser_path).resolve()
            file_size = path.stat().st_size
            start = 0
            end = file_size - 1
            status = 200
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes="):
                status = 206
                range_value = range_header.split("=", 1)[1].split(",", 1)[0]
                start_text, _, end_text = range_value.partition("-")
                if start_text:
                    start = max(0, int(start_text))
                if end_text:
                    end = min(file_size - 1, int(end_text))
                if start > end:
                    self.send_error(416)
                    return
            length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(length))
            if status == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
            self.end_headers()
            with open(path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(1024 * 512, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def serve_relabel_frame(self, path_value: str) -> None:
            parts = [unquote(part) for part in path_value.split("/") if part]
            if len(parts) != 3:
                self.send_error(404)
                return
            _, video_id, filename = parts
            segment_id = filename.removesuffix(".jpg")
            row = app.by_segment.get(segment_id)
            if row is None or str(row["video_id"]).zfill(3) != video_id:
                self.send_error(404)
                return
            video_path = Path(row.get("source_video", ""))
            if not video_path.is_absolute():
                video_path = app.paths["dataset"].parents[2] / video_path
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                self.send_error(404)
                return
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(row["hit_frame"]))
            ok, frame = cap.read()
            cap.release()
            if not ok or frame is None:
                self.send_error(404)
                return
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                self.send_error(500)
                return
            data = encoded.tobytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def serve_relabel_review_media(self, path_value: str) -> None:
            parts = [unquote(part) for part in path_value.split("/") if part]
            if len(parts) != 3:
                self.send_error(404)
                return
            _, video_id, filename = parts
            segment_id = filename.removeprefix(f"{video_id}_").removesuffix("_overlay.mp4")
            cache_dir = app.paths["root"].parents[1] / "qc_relabel_review" / RELABEL_REVIEW_NAME / "cache"
            source = (video_cache_dir(cache_dir, video_id) / "videos" / filename).resolve()
            cache_root = cache_dir.resolve()
            if not str(source).startswith(str(cache_root)) or not source.exists():
                self.send_error(404)
                return
            browser = browser_clip_path(cache_dir, segment_id, video_id).resolve()
            path = ensure_browser_clip(source, browser).resolve()
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    paths = default_paths(config, args.dataset, args.state_path)
    app = App(config, paths)
    load_state(paths["state"])
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    url = f"http://{args.host}:{args.port}"
    print(json.dumps({"url": url, "state": str(paths["state"]), "cache": str(paths["cache"])}, ensure_ascii=False))
    server.serve_forever()


if __name__ == "__main__":
    main()
