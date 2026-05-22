#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import html
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[2]


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _read_csv_rows(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv_rows(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _render_html(output_dir: Path, report_rows: List[Dict], generated_at: str) -> str:
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for row in report_rows:
        grouped[str(row.get("video_id", ""))].append(row)

    sorted_video_ids = sorted(grouped.keys())

    sections: List[str] = []
    for video_id in sorted(grouped.keys()):
        cards = []
        for card_idx, r in enumerate(grouped[video_id]):
            image_path = str(r.get("image_path", ""))
            image_tag = ""
            if image_path:
                image_tag = f'<img src="{html.escape(image_path)}" alt="{html.escape(r.get("sample_key", ""))}" loading="lazy">'
            status = html.escape(str(r.get("review_status", "pending")))
            issue = html.escape(str(r.get("issue_type", "")))
            note = html.escape(str(r.get("note", "")))
            err = html.escape(str(r.get("render_error", "")))
            cards.append(
                "".join(
                    [
                        f'<div class="card" tabindex="0" data-video-id="{html.escape(video_id)}" data-card-index="{card_idx}">',
                        image_tag,
                        f'<div class="meta"><div><b>{html.escape(str(r.get("segment_id", "")))}</b></div>',
                        f'<div>status: {status}</div>',
                        f'<div>issue: {issue or "-"}</div>',
                        f'<div>frame: {html.escape(str(r.get("frame_filename", "")))}</div>',
                        f'<div>note: {note or "-"}</div>',
                        f'<div class="err">{err}</div></div>',
                        "</div>",
                    ]
                )
            )

        sections.append(
            "".join(
                [
                    f"<details open class=\"video-section\" data-video-id=\"{html.escape(video_id)}\"><summary>video_id={html.escape(video_id)} ({len(grouped[video_id])} samples)</summary>",
                    f'<div class="grid" data-video-id="{html.escape(video_id)}">',
                    "".join(cards),
                    "</div></details>",
                ]
            )
        )

    options_html = ['<option value="__all__">All videos</option>']
    for vid in sorted_video_ids:
        options_html.append(f'<option value="{html.escape(vid)}">{html.escape(vid)}</option>')

    page = f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>PPQ Skeleton QC Report</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 16px; background: #f7f9fc; color: #1d2733; }}
    h1 {{ margin: 0 0 8px; }}
        .sub {{ color: #4f647a; margin-bottom: 12px; }}
        .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }}
        .toolbar label {{ font-size: 13px; color: #2f3f52; }}
        .toolbar select, .toolbar button {{ border: 1px solid #c8d4e3; border-radius: 6px; padding: 6px 10px; background: #fff; }}
        .hint {{ font-size: 12px; color: #4f647a; }}
    details {{ margin: 10px 0; border: 1px solid #dce4ee; border-radius: 8px; background: #fff; padding: 8px; }}
    summary {{ cursor: pointer; font-weight: 700; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 10px; margin-top: 10px; }}
    .card {{ border: 1px solid #dce4ee; border-radius: 8px; overflow: hidden; background: #fff; }}
        .card:focus {{ outline: 2px solid #2b6cb0; outline-offset: 2px; }}
        .card.active {{ border-color: #2b6cb0; box-shadow: 0 0 0 2px rgba(43, 108, 176, 0.2); }}
    img {{ width: 100%; height: auto; display: block; background: #111; }}
    .meta {{ padding: 8px; font-size: 13px; line-height: 1.4; }}
    .err {{ color: #b00020; }}
        .hidden {{ display: none !important; }}
  </style>
</head>
<body>
  <h1>PPQ Skeleton QC Report</h1>
  <div class=\"sub\">generated_at={html.escape(generated_at)} | output_dir={html.escape(output_dir.as_posix())}</div>
    <div class=\"toolbar\">
        <label for=\"videoFilter\">Video filter</label>
        <select id=\"videoFilter\">{''.join(options_html)}</select>
        <button id=\"prevVideoBtn\" type=\"button\">Prev video</button>
        <button id=\"nextVideoBtn\" type=\"button\">Next video</button>
        <span class=\"hint\">Keyboard: Left/Right to flip visible cards, Up/Down to switch video</span>
    </div>
  {''.join(sections)}
    <script>
        (function () {{
            const sections = Array.from(document.querySelectorAll('.video-section'));
            const filter = document.getElementById('videoFilter');
            const prevVideoBtn = document.getElementById('prevVideoBtn');
            const nextVideoBtn = document.getElementById('nextVideoBtn');
            let activeCard = null;

            function visibleCards() {{
                return Array.from(document.querySelectorAll('.card')).filter((c) => !c.classList.contains('hidden'));
            }}

            function setActiveCard(card) {{
                if (!card) return;
                if (activeCard) activeCard.classList.remove('active');
                activeCard = card;
                activeCard.classList.add('active');
                activeCard.focus({{ preventScroll: true }});
                activeCard.scrollIntoView({{ behavior: 'smooth', block: 'center' }});
            }}

            function applyFilter(videoId) {{
                sections.forEach((sec) => {{
                    const secVid = sec.getAttribute('data-video-id');
                    const show = videoId === '__all__' || secVid === videoId;
                    sec.classList.toggle('hidden', !show);
                    if (show) sec.open = true;
                }});

                const cards = visibleCards();
                if (cards.length > 0) setActiveCard(cards[0]);
            }}

            function currentVideoIndex() {{
                return filter.selectedIndex;
            }}

            function switchVideo(offset) {{
                const next = Math.max(0, Math.min(filter.options.length - 1, currentVideoIndex() + offset));
                filter.selectedIndex = next;
                applyFilter(filter.value);
            }}

            function moveCard(offset) {{
                const cards = visibleCards();
                if (cards.length === 0) return;
                if (!activeCard || activeCard.classList.contains('hidden')) {{
                    setActiveCard(cards[0]);
                    return;
                }}
                const idx = cards.indexOf(activeCard);
                const nextIdx = Math.max(0, Math.min(cards.length - 1, idx + offset));
                setActiveCard(cards[nextIdx]);
            }}

            filter.addEventListener('change', () => applyFilter(filter.value));
            prevVideoBtn.addEventListener('click', () => switchVideo(-1));
            nextVideoBtn.addEventListener('click', () => switchVideo(1));

            document.addEventListener('keydown', (e) => {{
                if (e.key === 'ArrowRight') {{
                    e.preventDefault();
                    moveCard(1);
                }} else if (e.key === 'ArrowLeft') {{
                    e.preventDefault();
                    moveCard(-1);
                }} else if (e.key === 'ArrowDown') {{
                    e.preventDefault();
                    switchVideo(1);
                }} else if (e.key === 'ArrowUp') {{
                    e.preventDefault();
                    switchVideo(-1);
                }}
            }});

            applyFilter('__all__');
        }})();
    </script>
</body>
</html>"""
    return page


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HTML + CSV report for skeleton QC overlays")
    parser.add_argument("--samples_json", type=str, required=True)
    parser.add_argument("--render_manifest_json", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    samples_path = Path(args.samples_json)
    manifest_path = Path(args.render_manifest_json)
    output_dir = Path(args.output_dir)

    if not samples_path.exists():
        raise FileNotFoundError(f"samples_json not found: {samples_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"render_manifest_json not found: {manifest_path}")

    samples_payload = _load_json(samples_path)
    manifest_payload = _load_json(manifest_path)

    sample_rows = samples_payload.get("samples", [])
    manifest_rows = manifest_payload.get("items", [])

    manifest_by_key: Dict[str, Dict] = {}
    for item in manifest_rows:
        key = f"{item.get('sample_key', '')}::{item.get('frame_index', '')}::{item.get('frame_filename', '')}"
        manifest_by_key[key] = item

    results_path = output_dir / "results.csv"
    existing_rows = _read_csv_rows(results_path) if args.resume else []
    existing_by_key = {
        str(r.get("row_key", "")): r
        for r in existing_rows
        if str(r.get("row_key", ""))
    }

    now = datetime.now().isoformat(timespec="seconds")
    out_rows: List[Dict] = []

    for s in sample_rows:
        sample_key = str(s.get("sample_key", ""))
        related_manifest = [
            v for k, v in manifest_by_key.items()
            if k.startswith(sample_key + "::")
        ]
        if not related_manifest:
            row_key = f"{sample_key}::NA::NA"
            old = existing_by_key.get(row_key, {})
            out_rows.append(
                {
                    "row_key": row_key,
                    "sample_key": sample_key,
                    "video_id": s.get("video_id", ""),
                    "segment_id": s.get("segment_id", ""),
                    "label": s.get("label", ""),
                    "label_name": s.get("label_name", ""),
                    "frame_index": "",
                    "frame_filename": "",
                    "image_path": "",
                    "render_ok": "false",
                    "render_error": "missing render row",
                    "review_status": old.get("review_status", "pending"),
                    "issue_type": old.get("issue_type", ""),
                    "note": old.get("note", ""),
                    "updated_at": now,
                }
            )
            continue

        for m in related_manifest:
            row_key = f"{sample_key}::{m.get('frame_index', '')}::{m.get('frame_filename', '')}"
            old = existing_by_key.get(row_key, {})
            out_rows.append(
                {
                    "row_key": row_key,
                    "sample_key": sample_key,
                    "video_id": s.get("video_id", ""),
                    "segment_id": s.get("segment_id", ""),
                    "label": s.get("label", ""),
                    "label_name": s.get("label_name", ""),
                    "frame_index": m.get("frame_index", ""),
                    "frame_filename": m.get("frame_filename", ""),
                    "image_path": m.get("image_path", ""),
                    "render_ok": str(bool(m.get("ok", False))).lower(),
                    "render_error": m.get("error", ""),
                    "review_status": old.get("review_status", "pending"),
                    "issue_type": old.get("issue_type", ""),
                    "note": old.get("note", ""),
                    "updated_at": now,
                }
            )

    fieldnames = [
        "row_key",
        "sample_key",
        "video_id",
        "segment_id",
        "label",
        "label_name",
        "frame_index",
        "frame_filename",
        "image_path",
        "render_ok",
        "render_error",
        "review_status",
        "issue_type",
        "note",
        "updated_at",
    ]
    csv_write_error = ""
    try:
        _write_csv_rows(results_path, out_rows, fieldnames)
    except PermissionError as e:
        csv_write_error = str(e)

    report_html = _render_html(output_dir, out_rows, generated_at=now)
    html_path = output_dir / "index.html"
    html_path.write_text(report_html, encoding="utf-8")

    status_count: Dict[str, int] = defaultdict(int)
    for row in out_rows:
        status_count[str(row.get("review_status", "pending"))] += 1

    summary_path = output_dir / "report_summary.json"
    summary_payload = {
        "generated_at": now,
        "total_rows": len(out_rows),
        "status_count": dict(sorted(status_count.items())),
        "results_csv": results_path.as_posix(),
        "index_html": html_path.as_posix(),
    }
    if csv_write_error:
        summary_payload["csv_write_error"] = csv_write_error
    summary_path.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if csv_write_error:
        print(f"[WARN] results csv not updated (file may be in use): {results_path}")
    else:
        print(f"[OK] results csv: {results_path}")
    print(f"[OK] report html: {html_path}")
    print(f"[OK] report summary: {summary_path}")


if __name__ == "__main__":
    main()
