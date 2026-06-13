#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
import mimetypes
import os
import re
import shutil
import sys
import traceback
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse, unquote

try:
    from common import DEFAULT_CONFIG_PATH, load_config, load_json, resolve_lab_path, write_json
except Exception as exc:  # pragma: no cover
    print("[ERROR] Cannot import common.py. Put this file in the same directory as your original script.", file=sys.stderr)
    raise

try:
    from render_window_qc import render_sample_image, render_sample_video
except Exception as exc:  # pragma: no cover
    print("[ERROR] Cannot import render_window_qc.py. Put this file in the same directory as your original script.", file=sys.stderr)
    raise

STATE_VERSION = 1


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Web UI for action-level sliding-window QC")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--state_path", type=Path, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--window_size", type=int, default=6, help="number of actions displayed at once")
    parser.add_argument("--prefetch_size", type=int, default=6, help="number of actions to render ahead")
    parser.add_argument("--start_video", default=None, help="optional first video_id, e.g. 001")
    parser.add_argument("--start_index", type=int, default=0, help="optional first action index if start_video is not used")
    parser.add_argument("--render_mode", choices=["videos", "images", "both"], default="videos")
    parser.add_argument("--video_fps", type=float, default=8.0)
    parser.add_argument("--max_width", type=int, default=960)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reset", action="store_true", help="reset state.json before serving")
    return parser.parse_args()


def safe_id_part(value: Any) -> str:
    text = str(value)
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", text)
    return text[:80] or "x"


def default_paths(config: Dict[str, Any], dataset_arg: Optional[Path], state_arg: Optional[Path]) -> Dict[str, Path]:
    artifact_dir = resolve_lab_path(config["artifact_dir"])
    dataset_path = dataset_arg or artifact_dir / f"{config['name']}_dataset.json"
    root = artifact_dir / "qc_action_web" / dataset_path.stem
    state_path = state_arg or root / "state.json"
    cache_dir = root / "cache"
    return {"dataset": dataset_path, "root": root, "state": state_path, "cache": cache_dir}


def get_sample_list(dataset: Any) -> List[Dict[str, Any]]:
    if isinstance(dataset, list):
        return dataset
    if isinstance(dataset, dict):
        for key in ["samples", "data", "items", "annotations"]:
            if key in dataset and isinstance(dataset[key], list):
                return dataset[key]
    raise ValueError("Dataset JSON must be a list, or a dict containing samples/data/items/annotations list.")


def infer_action_uid(sample: Dict[str, Any], index: int) -> str:
    video_id = str(sample.get("video_id", sample.get("video", "unknown"))).zfill(3)
    action_label = sample.get("label", sample.get("action", sample.get("class", "action")))
    start = sample.get("start", sample.get("start_frame", sample.get("frame_start", sample.get("begin", ""))))
    end = sample.get("end", sample.get("end_frame", sample.get("frame_end", sample.get("finish", ""))))
    explicit = sample.get("action_id") or sample.get("sample_id") or sample.get("id")
    if explicit is not None:
        return f"{video_id}__{safe_id_part(explicit)}"
    return f"{video_id}__idx{index:06d}__{safe_id_part(action_label)}__{safe_id_part(start)}-{safe_id_part(end)}"


def normalize_samples(samples: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i, sample in enumerate(samples):
        s = dict(sample)
        s["_index"] = i
        s["video_id"] = str(s.get("video_id", s.get("video", "unknown"))).zfill(3)
        s["action_id"] = infer_action_uid(s, i)
        s["action_label"] = s.get("label", s.get("action", s.get("class", "")))
        s["start_frame"] = s.get("start_frame", s.get("start", s.get("frame_start", "")))
        s["end_frame"] = s.get("end_frame", s.get("end", s.get("frame_end", "")))
        out.append(s)
    return out


def find_start_index(samples: Sequence[Dict[str, Any]], start_video: Optional[str], start_index: int) -> int:
    if start_video:
        v = str(start_video).zfill(3)
        for i, s in enumerate(samples):
            if str(s.get("video_id")).zfill(3) == v:
                return i
    return max(0, min(start_index, max(0, len(samples) - 1)))


def load_state(path: Path, samples: Sequence[Dict[str, Any]], args: argparse.Namespace) -> Dict[str, Any]:
    if args.reset and path.exists():
        path.unlink()
    if path.exists():
        return load_json(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "version": STATE_VERSION,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "cursor": find_start_index(samples, args.start_video, args.start_index),
        "window_size": args.window_size,
        "prefetch_size": args.prefetch_size,
        "render_mode": args.render_mode,
        "video_fps": args.video_fps,
        "max_width": args.max_width,
        "decisions": {},
        "history": [],
    }
    write_json(path, state)
    return state


def save_state(path: Path, state: Dict[str, Any]) -> None:
    state["updated_at"] = now_iso()
    write_json(path, state)


def action_cache_paths(cache_dir: Path, action_id: str) -> Dict[str, Path]:
    stem = safe_id_part(action_id)
    return {"video": cache_dir / f"{stem}.mp4", "image": cache_dir / f"{stem}.jpg"}


def call_renderer(func: Any, sample: Dict[str, Any], output_path: Path, *, video_fps: float, max_width: int) -> None:
    """Call project renderer with several common signatures.

    Your original project controls render_sample_video/render_sample_image.
    This adapter keeps the web app usable even if the renderer signature is slightly different.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    attempts = [
        lambda: func(sample, output_path, video_fps=video_fps, max_width=max_width),
        lambda: func(sample, str(output_path), video_fps=video_fps, max_width=max_width),
        lambda: func(sample, output_path, fps=video_fps, max_width=max_width),
        lambda: func(sample, str(output_path), fps=video_fps, max_width=max_width),
        lambda: func(sample, output_path),
        lambda: func(sample, str(output_path)),
        lambda: func(sample),
    ]
    last_exc: Optional[BaseException] = None
    for attempt in attempts:
        try:
            result = attempt()
            if isinstance(result, (str, Path)) and Path(result).exists() and Path(result) != output_path:
                shutil.copy2(result, output_path)
            return
        except TypeError as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"Renderer call failed for {output_path.name}: {last_exc}")


def ensure_cache_for_action(sample: Dict[str, Any], cache_dir: Path, render_mode: str, video_fps: float, max_width: int, overwrite: bool = False) -> Dict[str, Any]:
    paths = action_cache_paths(cache_dir, sample["action_id"])
    result: Dict[str, Any] = {"action_id": sample["action_id"], "ok": True, "errors": []}
    try:
        if render_mode in ["videos", "both"]:
            if overwrite or not paths["video"].exists():
                call_renderer(render_sample_video, sample, paths["video"], video_fps=video_fps, max_width=max_width)
            result["video"] = str(paths["video"])
        if render_mode in ["images", "both"]:
            if overwrite or not paths["image"].exists():
                call_renderer(render_sample_image, sample, paths["image"], video_fps=video_fps, max_width=max_width)
            result["image"] = str(paths["image"])
    except Exception as exc:
        result["ok"] = False
        result["errors"].append(str(exc))
    return result


def make_action_payload(sample: Dict[str, Any], cache_dir: Path, decisions: Dict[str, Any]) -> Dict[str, Any]:
    paths = action_cache_paths(cache_dir, sample["action_id"])
    decision = decisions.get(sample["action_id"], {})
    return {
        "action_id": sample["action_id"],
        "index": sample["_index"],
        "video_id": sample.get("video_id"),
        "label": sample.get("action_label", ""),
        "start_frame": sample.get("start_frame", ""),
        "end_frame": sample.get("end_frame", ""),
        "status": decision.get("status", "pending"),
        "note": decision.get("note", ""),
        "keep_cache": bool(decision.get("keep_cache", False)),
        "video_url": f"/cache/{paths['video'].name}" if paths["video"].exists() else None,
        "image_url": f"/cache/{paths['image'].name}" if paths["image"].exists() else None,
        "raw": sample,
    }


class QCApp:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.config = load_config(args.config)
        self.paths = default_paths(self.config, args.dataset, args.state_path)
        self.dataset = load_json(self.paths["dataset"])
        self.samples = normalize_samples(get_sample_list(self.dataset))
        self.state = load_state(self.paths["state"], self.samples, args)
        self.paths["cache"].mkdir(parents=True, exist_ok=True)

    def window_indices(self, include_prefetch: bool = False) -> Tuple[int, int]:
        start = int(self.state.get("cursor", 0))
        size = int(self.state.get("window_size", self.args.window_size))
        if include_prefetch:
            size += int(self.state.get("prefetch_size", self.args.prefetch_size))
        end = min(len(self.samples), start + size)
        return start, end

    def current_actions(self) -> List[Dict[str, Any]]:
        start, end = self.window_indices(False)
        return [make_action_payload(s, self.paths["cache"], self.state.get("decisions", {})) for s in self.samples[start:end]]

    def prepare(self, overwrite: bool = False) -> Dict[str, Any]:
        start, end = self.window_indices(True)
        results = []
        for sample in self.samples[start:end]:
            results.append(
                ensure_cache_for_action(
                    sample,
                    self.paths["cache"],
                    self.state.get("render_mode", self.args.render_mode),
                    float(self.state.get("video_fps", self.args.video_fps)),
                    int(self.state.get("max_width", self.args.max_width)),
                    overwrite=overwrite or self.args.overwrite,
                )
            )
        return {"prepared": results}

    def status(self) -> Dict[str, Any]:
        start, end = self.window_indices(False)
        return {
            "dataset": str(self.paths["dataset"]),
            "root": str(self.paths["root"]),
            "state_path": str(self.paths["state"]),
            "cache_dir": str(self.paths["cache"]),
            "total_actions": len(self.samples),
            "cursor": self.state.get("cursor", 0),
            "window_start": start,
            "window_end": end,
            "window_size": self.state.get("window_size"),
            "prefetch_size": self.state.get("prefetch_size"),
            "actions": self.current_actions(),
            "decision_counts": self.decision_counts(),
        }

    def decision_counts(self) -> Dict[str, int]:
        counts = {"pending": 0, "ok": 0, "problem": 0}
        decisions = self.state.get("decisions", {})
        for sample in self.samples:
            status = decisions.get(sample["action_id"], {}).get("status", "pending")
            counts[status] = counts.get(status, 0) + 1
        return counts

    def mark(self, action_id: str, status: str, note: str = "", keep_cache: Optional[bool] = None) -> Dict[str, Any]:
        if status not in ["ok", "problem", "pending"]:
            raise ValueError("status must be ok/problem/pending")
        decisions = self.state.setdefault("decisions", {})
        old = decisions.get(action_id, {})
        if keep_cache is None:
            keep_cache = True if status == "problem" else bool(old.get("keep_cache", False))
        decisions[action_id] = {
            "status": status,
            "note": note,
            "keep_cache": bool(keep_cache),
            "updated_at": now_iso(),
        }
        self.state.setdefault("history", []).append({"type": "mark", "action_id": action_id, "status": status, "note": note, "time": now_iso()})
        save_state(self.paths["state"], self.state)
        return {"ok": True, "decision": decisions[action_id]}

    def advance(self, only_if_all_marked: bool = False) -> Dict[str, Any]:
        current = self.current_actions()
        if only_if_all_marked:
            pending = [a for a in current if a["status"] == "pending"]
            if pending:
                return {"ok": False, "error": "current window still has pending actions", "pending": pending}
        old_cursor = int(self.state.get("cursor", 0))
        step = int(self.state.get("window_size", self.args.window_size))
        self.state["cursor"] = min(len(self.samples), old_cursor + step)
        self.state.setdefault("history", []).append({"type": "advance", "from": old_cursor, "to": self.state["cursor"], "time": now_iso()})
        self.cleanup_cache_for_passed_actions(old_cursor, int(self.state["cursor"]))
        save_state(self.paths["state"], self.state)
        prep = self.prepare(overwrite=False)
        return {"ok": True, "from": old_cursor, "to": self.state["cursor"], "prepare": prep, "status": self.status()}

    def cleanup_cache_for_passed_actions(self, old_cursor: int, new_cursor: int) -> None:
        decisions = self.state.get("decisions", {})
        for sample in self.samples[old_cursor:new_cursor]:
            decision = decisions.get(sample["action_id"], {})
            if decision.get("keep_cache") or decision.get("status") == "problem":
                continue
            for path in action_cache_paths(self.paths["cache"], sample["action_id"]).values():
                if path.exists():
                    path.unlink()


INDEX_HTML = r"""
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Action-level QC</title>
  <style>
    :root { --bg:#0f172a; --panel:#111827; --card:#1f2937; --text:#e5e7eb; --muted:#9ca3af; --ok:#22c55e; --bad:#ef4444; --pending:#f59e0b; --border:#374151; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--text); font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
    header { position:sticky; top:0; z-index:10; padding:14px 18px; background:rgba(15,23,42,.95); border-bottom:1px solid var(--border); display:flex; align-items:center; justify-content:space-between; gap:12px; }
    h1 { margin:0; font-size:18px; }
    .toolbar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
    button { border:1px solid var(--border); background:#243244; color:var(--text); border-radius:8px; padding:8px 10px; cursor:pointer; }
    button:hover { filter:brightness(1.15); }
    button.ok { background:#14532d; border-color:#166534; }
    button.bad { background:#7f1d1d; border-color:#991b1b; }
    button.warn { background:#78350f; border-color:#92400e; }
    button.primary { background:#1d4ed8; border-color:#2563eb; }
    main { padding:18px; }
    .meta { color:var(--muted); font-size:13px; margin-bottom:12px; }
    .grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap:14px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; }
    .card.problem { outline:2px solid var(--bad); }
    .card.okay { outline:2px solid var(--ok); }
    .card.pending { outline:1px solid var(--pending); }
    .title { padding:10px 12px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; gap:8px; font-size:14px; }
    .badge { border-radius:999px; padding:2px 8px; font-size:12px; background:#374151; }
    .badge.ok { background:#166534; }
    .badge.problem { background:#991b1b; }
    .badge.pending { background:#92400e; }
    video, img { width:100%; display:block; background:#000; aspect-ratio:16/9; object-fit:contain; }
    .info { padding:10px 12px; color:var(--muted); font-size:13px; line-height:1.6; }
    textarea { width:100%; min-height:58px; resize:vertical; background:#0b1220; color:var(--text); border:1px solid var(--border); border-radius:8px; padding:8px; margin-top:8px; }
    .actions { padding:10px 12px; display:flex; flex-wrap:wrap; gap:8px; border-top:1px solid var(--border); }
    .empty { padding:40px; text-align:center; color:var(--muted); }
    .error { white-space:pre-wrap; color:#fecaca; background:#450a0a; padding:10px 12px; border-radius:8px; margin:12px 0; display:none; }
    label { color:var(--muted); font-size:13px; display:flex; align-items:center; gap:6px; }
  </style>
</head>
<body>
<header>
  <div>
    <h1>动作级 QC 审查</h1>
    <div class="meta" id="meta">加载中...</div>
  </div>
  <div class="toolbar">
    <label><input type="checkbox" id="syncPlay" checked> 同步循环播放</label>
    <button onclick="playAll()">播放全部</button>
    <button onclick="pauseAll()">暂停全部</button>
    <button onclick="prepare()">重新生成当前缓存</button>
    <button class="primary" onclick="advance(false)">进入下一批</button>
    <button class="warn" onclick="advance(true)">全部标完后进入下一批</button>
  </div>
</header>
<main>
  <div id="error" class="error"></div>
  <div class="grid" id="grid"></div>
</main>
<script>
let state = null;

function showError(err) {
  const box = document.getElementById('error');
  box.style.display = 'block';
  box.textContent = typeof err === 'string' ? err : (err && err.stack ? err.stack : JSON.stringify(err, null, 2));
}
function clearError() { const box = document.getElementById('error'); box.style.display = 'none'; box.textContent = ''; }
async function api(path, options={}) {
  clearError();
  const res = await fetch(path, {headers:{'Content-Type':'application/json'}, ...options});
  const data = await res.json();
  if (!res.ok || data.ok === false) throw data;
  return data;
}
async function loadStatus() {
  try {
    state = await api('/api/status');
    render();
    setTimeout(playAll, 300);
  } catch (e) { showError(e); }
}
async function prepare() {
  try { await api('/api/prepare', {method:'POST', body:JSON.stringify({overwrite:true})}); await loadStatus(); }
  catch(e) { showError(e); }
}
async function mark(actionId, status) {
  const note = document.getElementById('note-' + cssId(actionId)).value;
  const keep = document.getElementById('keep-' + cssId(actionId)).checked;
  try { await api('/api/mark', {method:'POST', body:JSON.stringify({action_id:actionId, status, note, keep_cache:keep})}); await loadStatus(); }
  catch(e) { showError(e); }
}
async function advance(requireAll) {
  try { await api('/api/advance', {method:'POST', body:JSON.stringify({only_if_all_marked:requireAll})}); await loadStatus(); }
  catch(e) { showError(e); }
}
function cssId(s) { return btoa(unescape(encodeURIComponent(s))).replaceAll('=','').replaceAll('+','-').replaceAll('/','_'); }
function render() {
  const meta = document.getElementById('meta');
  meta.textContent = `数据集动作数：${state.total_actions} ｜ 当前：${state.window_start + 1}-${state.window_end} ｜ OK：${state.decision_counts.ok || 0} ｜ 问题：${state.decision_counts.problem || 0} ｜ 未标记：${state.decision_counts.pending || 0}`;
  const grid = document.getElementById('grid');
  grid.innerHTML = '';
  if (!state.actions.length) { grid.innerHTML = '<div class="empty">已经没有更多动作了。</div>'; return; }
  for (const a of state.actions) {
    const id = cssId(a.action_id);
    const card = document.createElement('div');
    card.className = 'card ' + (a.status === 'problem' ? 'problem' : (a.status === 'ok' ? 'okay' : 'pending'));
    const media = a.video_url
      ? `<video src="${a.video_url}?t=${Date.now()}" autoplay muted loop playsinline controls></video>`
      : (a.image_url ? `<img src="${a.image_url}?t=${Date.now()}" />` : `<div class="empty">缓存未生成<br><button onclick="prepare()">生成缓存</button></div>`);
    card.innerHTML = `
      <div class="title">
        <div><b>${escapeHtml(a.video_id)}</b> / ${escapeHtml(a.label || '未命名动作')}</div>
        <span class="badge ${a.status}">${a.status}</span>
      </div>
      ${media}
      <div class="info">
        action_id: ${escapeHtml(a.action_id)}<br>
        index: ${a.index} ｜ frame: ${escapeHtml(a.start_frame)} - ${escapeHtml(a.end_frame)}
        <textarea id="note-${id}" placeholder="问题备注，例如：关键点漂移/标签错误/动作截断">${escapeHtml(a.note || '')}</textarea>
      </div>
      <div class="actions">
        <button class="ok" onclick="mark('${jsEscape(a.action_id)}','ok')">标记正常</button>
        <button class="bad" onclick="mark('${jsEscape(a.action_id)}','problem')">标记有问题</button>
        <button onclick="mark('${jsEscape(a.action_id)}','pending')">取消标记</button>
        <label><input id="keep-${id}" type="checkbox" ${a.keep_cache || a.status === 'problem' ? 'checked' : ''}> 保留该动作缓存</label>
      </div>`;
    grid.appendChild(card);
  }
}
function playAll() {
  if (!document.getElementById('syncPlay').checked) return;
  document.querySelectorAll('video').forEach(v => { v.loop = true; v.muted = true; v.play().catch(()=>{}); });
}
function pauseAll() { document.querySelectorAll('video').forEach(v => v.pause()); }
function escapeHtml(x) { return String(x ?? '').replace(/[&<>'"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;',"'":'&#39;','"':'&quot;'}[c])); }
function jsEscape(x) { return String(x).replace(/\\/g, '\\\\').replace(/'/g, "\\'"); }
loadStatus();
</script>
</body>
</html>
"""


def make_handler(app: QCApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print("[HTTP] " + fmt % args)

        def send_json(self, data: Any, status: int = 200) -> None:
            raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def send_text(self, text: str, content_type: str = "text/html; charset=utf-8") -> None:
            raw = text.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def read_body_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0") or "0")
            if n <= 0:
                return {}
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            try:
                parsed = urlparse(self.path)
                if parsed.path == "/" or parsed.path == "/index.html":
                    return self.send_text(INDEX_HTML)
                if parsed.path == "/api/status":
                    return self.send_json(app.status())
                if parsed.path.startswith("/cache/"):
                    name = Path(unquote(parsed.path[len("/cache/"):])).name
                    path = app.paths["cache"] / name
                    if not path.exists():
                        return self.send_json({"ok": False, "error": "cache file not found"}, 404)
                    ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                    data = path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                return self.send_json({"ok": False, "error": "not found"}, 404)
            except Exception as exc:
                return self.send_json({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, 500)

        def do_POST(self) -> None:
            try:
                parsed = urlparse(self.path)
                body = self.read_body_json()
                if parsed.path == "/api/prepare":
                    return self.send_json({"ok": True, **app.prepare(overwrite=bool(body.get("overwrite", False)))})
                if parsed.path == "/api/mark":
                    return self.send_json(app.mark(body["action_id"], body.get("status", "pending"), body.get("note", ""), body.get("keep_cache")))
                if parsed.path == "/api/advance":
                    return self.send_json(app.advance(only_if_all_marked=bool(body.get("only_if_all_marked", False))))
                return self.send_json({"ok": False, "error": "not found"}, 404)
            except Exception as exc:
                return self.send_json({"ok": False, "error": str(exc), "traceback": traceback.format_exc()}, 500)

    return Handler


def main() -> None:
    args = parse_args()
    app = QCApp(args)
    print(f"[INFO] Dataset: {app.paths['dataset']}")
    print(f"[INFO] State:   {app.paths['state']}")
    print(f"[INFO] Cache:   {app.paths['cache']}")
    print("[INFO] Preparing first window cache...")
    prep = app.prepare(overwrite=args.overwrite)
    failed = [x for x in prep["prepared"] if not x.get("ok")]
    if failed:
        print("[WARN] Some render tasks failed. Open the page to inspect API errors.")
        for x in failed[:5]:
            print("  -", x.get("action_id"), x.get("errors"))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(app))
    print(f"[INFO] Open: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Bye")


if __name__ == "__main__":
    main()
