#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import html
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _frame_sort_key(row: Dict):
    try:
        return int(row.get("frame_index", 0))
    except Exception:
        return 0


def _render_html(output_dir: Path, grouped: Dict[str, List[Dict]], generated_at: str, max_frames: int) -> str:
    video_ids = sorted(grouped.keys())

    sections: List[str] = []
    for video_id in video_ids:
        cards: List[str] = []
        for idx, item in enumerate(grouped[video_id]):
            frames = item.get("frames", [])
            frames_json = html.escape(json.dumps(frames, ensure_ascii=False))
            first_img = html.escape(frames[0]) if frames else ""
            segment_id = html.escape(str(item.get("segment_id", "")))
            label_name = html.escape(str(item.get("label_name", "")))
            frame_count = len(frames)

            cards.append(
                "".join(
                    [
                        f'<div class="card" tabindex="0" data-video-id="{html.escape(video_id)}" data-card-index="{idx}" data-frames="{frames_json}">',
                        f'<div class="img-wrap"><img src="{first_img}" alt="{segment_id}" loading="lazy"></div>',
                        '<div class="meta">',
                        f'<div><b>{segment_id}</b> <span class="label">{label_name}</span></div>',
                        f'<div class="frame-info">1 / {frame_count}</div>',
                        '<div class="controls">',
                        '<button type="button" class="btn prev">Prev</button>',
                        '<button type="button" class="btn play">Play</button>',
                        '<button type="button" class="btn next">Next</button>',
                        '</div>',
                        '</div>',
                        '</div>',
                    ]
                )
            )

        sections.append(
            "".join(
                [
                    f'<details open class="video-section" data-video-id="{html.escape(video_id)}">',
                    f'<summary>video_id={html.escape(video_id)} ({len(grouped[video_id])} actions)</summary>',
                    '<div class="grid">',
                    "".join(cards),
                    '</div>',
                    '</details>',
                ]
            )
        )

    options = ['<option value="__all__">All videos</option>']
    for v in video_ids:
        options.append(f'<option value="{html.escape(v)}">{html.escape(v)}</option>')

    return f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>PPQ Skeleton QC Dynamic Report</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 16px; background: #f7f9fc; color: #1d2733; }}
    h1 {{ margin: 0 0 8px; }}
    .sub {{ color: #4f647a; margin-bottom: 10px; }}
    .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }}
    .toolbar label {{ font-size: 13px; color: #2f3f52; }}
    .toolbar select, .toolbar button {{ border: 1px solid #c8d4e3; border-radius: 6px; padding: 6px 10px; background: #fff; }}
    .hint {{ font-size: 12px; color: #4f647a; }}
    details {{ margin: 10px 0; border: 1px solid #dce4ee; border-radius: 8px; background: #fff; padding: 8px; }}
    summary {{ cursor: pointer; font-weight: 700; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 10px; margin-top: 10px; }}
    .card {{ border: 1px solid #dce4ee; border-radius: 8px; overflow: hidden; background: #fff; }}
    .card.active {{ border-color: #2b6cb0; box-shadow: 0 0 0 2px rgba(43,108,176,0.2); }}
    .card:focus {{ outline: 2px solid #2b6cb0; outline-offset: 2px; }}
    .img-wrap {{ background: #111; aspect-ratio: 16 / 9; display: flex; align-items: center; justify-content: center; }}
    img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
    .meta {{ padding: 8px; font-size: 13px; line-height: 1.4; }}
    .label {{ color: #4f647a; margin-left: 6px; }}
    .frame-info {{ margin: 4px 0; color: #2f3f52; }}
    .controls {{ display: flex; gap: 6px; }}
    .btn {{ border: 1px solid #c8d4e3; border-radius: 6px; padding: 4px 8px; background: #fff; font-size: 12px; cursor: pointer; }}
    .hidden {{ display: none !important; }}
  </style>
</head>
<body>
  <h1>PPQ Skeleton QC Dynamic Report</h1>
  <div class=\"sub\">generated_at={html.escape(generated_at)} | output_dir={html.escape(output_dir.as_posix())} | max_frames_per_action={max_frames}</div>
  <div class=\"toolbar\">
    <label for=\"videoFilter\">Video filter</label>
    <select id=\"videoFilter\">{''.join(options)}</select>
    <button type=\"button\" id=\"prevVideoBtn\">Prev video</button>
    <button type=\"button\" id=\"nextVideoBtn\">Next video</button>
    <button type=\"button\" id=\"toggleAllPlayBtn\">Play visible</button>
    <span class=\"hint\">Keyboard: Left/Right action card, Up/Down switch video, Space play/pause selected action</span>
  </div>
  {''.join(sections)}
  <script>
    (function () {{
      const sections = Array.from(document.querySelectorAll('.video-section'));
      const cards = Array.from(document.querySelectorAll('.card'));
      const filter = document.getElementById('videoFilter');
      const prevVideoBtn = document.getElementById('prevVideoBtn');
      const nextVideoBtn = document.getElementById('nextVideoBtn');
      const toggleAllPlayBtn = document.getElementById('toggleAllPlayBtn');
      let activeCard = null;
      let playingVisible = false;
      const timers = new Map();

      function parseFrames(card) {{
        try {{
          return JSON.parse(card.dataset.frames || '[]');
        }} catch (_) {{
          return [];
        }}
      }}

      function setFrame(card, idx) {{
        const frames = parseFrames(card);
        if (!frames.length) return;
        const safeIdx = Math.max(0, Math.min(frames.length - 1, idx));
        card.dataset.frameIdx = String(safeIdx);
        const img = card.querySelector('img');
        const info = card.querySelector('.frame-info');
        img.src = frames[safeIdx];
        info.textContent = `${{safeIdx + 1}} / ${{frames.length}}`;
      }}

      function stepFrame(card, delta) {{
        const frames = parseFrames(card);
        if (!frames.length) return;
        const current = Number(card.dataset.frameIdx || '0');
        let next = current + delta;
        if (next < 0) next = frames.length - 1;
        if (next >= frames.length) next = 0;
        setFrame(card, next);
      }}

      function playCard(card) {{
        if (timers.has(card)) return;
        const t = setInterval(() => stepFrame(card, 1), 220);
        timers.set(card, t);
        const btn = card.querySelector('.play');
        if (btn) btn.textContent = 'Pause';
      }}

      function pauseCard(card) {{
        if (!timers.has(card)) return;
        clearInterval(timers.get(card));
        timers.delete(card);
        const btn = card.querySelector('.play');
        if (btn) btn.textContent = 'Play';
      }}

      function toggleCardPlay(card) {{
        if (!card) return;
        if (timers.has(card)) pauseCard(card); else playCard(card);
      }}

      function visibleCards() {{
        return cards.filter((c) => !c.classList.contains('hidden'));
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
          const vid = sec.dataset.videoId;
          const show = videoId === '__all__' || vid === videoId;
          sec.classList.toggle('hidden', !show);
          if (show) sec.open = true;
        }});

        cards.forEach((card) => {{
          const show = videoId === '__all__' || card.dataset.videoId === videoId;
          card.classList.toggle('hidden', !show);
          if (!show) pauseCard(card);
        }});

        const v = visibleCards();
        if (v.length) setActiveCard(v[0]);
        if (playingVisible) {{
          v.forEach(playCard);
        }}
      }}

      function switchVideo(offset) {{
        const next = Math.max(0, Math.min(filter.options.length - 1, filter.selectedIndex + offset));
        filter.selectedIndex = next;
        applyFilter(filter.value);
      }}

      function moveCard(offset) {{
        const v = visibleCards();
        if (!v.length) return;
        if (!activeCard || activeCard.classList.contains('hidden')) {{
          setActiveCard(v[0]);
          return;
        }}
        const idx = v.indexOf(activeCard);
        const nextIdx = Math.max(0, Math.min(v.length - 1, idx + offset));
        setActiveCard(v[nextIdx]);
      }}

      cards.forEach((card) => {{
        setFrame(card, 0);
        card.querySelector('.prev')?.addEventListener('click', () => stepFrame(card, -1));
        card.querySelector('.next')?.addEventListener('click', () => stepFrame(card, 1));
        card.querySelector('.play')?.addEventListener('click', () => toggleCardPlay(card));
      }});

      filter.addEventListener('change', () => applyFilter(filter.value));
      prevVideoBtn.addEventListener('click', () => switchVideo(-1));
      nextVideoBtn.addEventListener('click', () => switchVideo(1));
      toggleAllPlayBtn.addEventListener('click', () => {{
        playingVisible = !playingVisible;
        const v = visibleCards();
        if (playingVisible) {{
          v.forEach(playCard);
          toggleAllPlayBtn.textContent = 'Pause visible';
        }} else {{
          v.forEach(pauseCard);
          toggleAllPlayBtn.textContent = 'Play visible';
        }}
      }});

      document.addEventListener('keydown', (e) => {{
        if (e.key === 'ArrowRight') {{ e.preventDefault(); moveCard(1); }}
        else if (e.key === 'ArrowLeft') {{ e.preventDefault(); moveCard(-1); }}
        else if (e.key === 'ArrowDown') {{ e.preventDefault(); switchVideo(1); }}
        else if (e.key === 'ArrowUp') {{ e.preventDefault(); switchVideo(-1); }}
        else if (e.key === ' ') {{ e.preventDefault(); toggleCardPlay(activeCard); }}
      }});

      applyFilter('__all__');
    }})();
  </script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dynamic HTML report (multi-frame per action)")
    parser.add_argument("--samples_json", type=str, required=True)
    parser.add_argument("--render_manifest_json", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--html_name", type=str, default="index_dynamic.html")
    parser.add_argument("--max_frames_per_action", type=int, default=10)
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

    sample_meta = {}
    for s in sample_rows:
        sample_meta[str(s.get("sample_key", ""))] = s

    frames_by_sample = defaultdict(list)
    for m in manifest_rows:
        if not bool(m.get("ok", False)):
            continue
        img = str(m.get("image_path", "")).strip()
        if not img:
            continue
        key = str(m.get("sample_key", ""))
        frames_by_sample[key].append(m)

    grouped = defaultdict(list)
    for sample_key, frames in frames_by_sample.items():
        if sample_key not in sample_meta:
            continue
        meta = sample_meta[sample_key]
        frames = sorted(frames, key=_frame_sort_key)
        frames = frames[: max(1, int(args.max_frames_per_action))]
        grouped[str(meta.get("video_id", ""))].append(
            {
                "sample_key": sample_key,
                "segment_id": meta.get("segment_id", ""),
                "label_name": meta.get("label_name", ""),
                "frames": [str(f.get("image_path", "")) for f in frames],
            }
        )

    for vid in list(grouped.keys()):
        grouped[vid] = sorted(grouped[vid], key=lambda x: str(x.get("segment_id", "")))

    now = datetime.now().isoformat(timespec="seconds")
    html_content = _render_html(output_dir, grouped, generated_at=now, max_frames=int(args.max_frames_per_action))
    html_path = output_dir / args.html_name
    html_path.write_text(html_content, encoding="utf-8")

    summary = {
        "generated_at": now,
        "html": html_path.as_posix(),
        "videos": len(grouped),
        "actions": sum(len(v) for v in grouped.values()),
        "max_frames_per_action": int(args.max_frames_per_action),
    }
    summary_path = output_dir / "dynamic_report_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] dynamic html: {html_path}")
    print(f"[OK] summary: {summary_path}")


if __name__ == "__main__":
    main()
