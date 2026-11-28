#!/usr/bin/env python3
"""Resumable parallel Video Standard v2 batch renderer for LoopModel EP.01-EP.82."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPTS_DIR.parent
MEDIA_DIR = BASE_DIR / "media"
STATE_PATH = SCRIPTS_DIR / "_v2_build_state.json"
DEFAULT_QC_DIR = Path("/Users/zaychik/.gemini/antigravity/brain/1097f002-4289-41ea-8580-ea3c1d2ff0a5/scratch/v2_sample_qc")

sys.path.insert(0, str(SCRIPTS_DIR))
import sync_course_to_html as sch

_PRINT_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def verify_mp4(mp4_path: Path, chapters_json_path: Path) -> tuple[bool, str]:
    if not mp4_path.exists() or not chapters_json_path.exists():
        return False, "missing file"
    sz = mp4_path.stat().st_size
    if sz < 200_000 or sz > 35_000_000:
        return False, f"unexpected size {sz}"
    try:
        ch_data = json.loads(chapters_json_path.read_text(encoding="utf-8"))
        total_dur_json = float(ch_data.get("totalDuration", 0))
    except Exception as exc:
        return False, f"bad chapters json: {exc}"

    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate:format=duration",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode != 0:
        return False, f"ffprobe failed: {res.stderr.strip()}"
    try:
        info = json.loads(res.stdout)
        streams = info.get("streams", [])
        vstreams = [s for s in streams if s.get("codec_type") == "video"]
        astreams = [s for s in streams if s.get("codec_type") == "audio"]
        if not vstreams or not astreams:
            return False, "missing video/audio stream"
        vs = vstreams[0]
        if vs.get("codec_name") != "h264" or int(vs.get("width", 0)) != 1920 or int(vs.get("height", 0)) != 1080:
            return False, f"bad video stream {vs}"
        if astreams[0].get("codec_name") != "aac":
            return False, f"bad audio codec {astreams[0].get('codec_name')}"
        dur = float(info.get("format", {}).get("duration", 0))
        if dur <= 10.0 or abs(dur - total_dur_json) >= 0.35:
            return False, f"duration mismatch mp4={dur:.2f} json={total_dur_json:.2f}"
    except Exception as exc:
        return False, f"parse ffprobe failed: {exc}"
    return True, "ok"


def _load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_state(state: dict[str, Any]) -> None:
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_PATH)


def render_one(
    ep_id: str,
    qc_dir: str | None,
    state: dict[str, Any],
    counter: dict[str, int],
    total: int,
    force: bool = False,
) -> tuple[str, bool, str]:
    res = sch._make_catalog()
    cat = res[0] if isinstance(res, tuple) else res
    row = next(r for r in cat if r[0] == ep_id)
    ch_fn, mp4_fn = row[4], row[5]
    mp4_path = MEDIA_DIR / mp4_fn
    ch_path = MEDIA_DIR / ch_fn

    if not force and ep_id in state:
        ok, _ = verify_mp4(mp4_path, ch_path)
        if ok:
            with _PRINT_LOCK:
                counter["done"] += 1
                idx = counter["done"]
            log(f"[{idx}/{total}] {ep_id} SKIP (state + ffprobe valid)")
            return ep_id, True, "skipped"

    t0 = time.time()
    last_err = ""
    for attempt in (1, 2):
        cmd = [sys.executable, str(SCRIPTS_DIR / "loop_video_engine_v2.py"), ep_id, "--workers", "1"]
        if qc_dir:
            cmd.extend(["--qc-dir", qc_dir])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            ok, reason = verify_mp4(mp4_path, ch_path)
            if ok:
                dt = time.time() - t0
                summary: dict[str, Any] = {}
                for ln in reversed(proc.stdout.strip().splitlines()):
                    if ln.strip().startswith("{"):
                        try:
                            summary = json.loads(ln.strip())
                            break
                        except Exception:
                            pass
                rec = {
                    "mp4": mp4_fn,
                    "size_mb": summary.get("size_mb", round(mp4_path.stat().st_size / (1024 * 1024), 2)),
                    "duration": summary.get("duration", 0.0),
                    "beats": summary.get("beats", 0),
                    "pdf_figs_used": summary.get("pdf_figs_used", 0),
                    "render_sec": round(dt, 1),
                    "ts": int(time.time()),
                }
                with _STATE_LOCK:
                    state[ep_id] = rec
                    _save_state(state)
                with _PRINT_LOCK:
                    counter["done"] += 1
                    idx = counter["done"]
                log(
                    f"[{idx}/{total}] {ep_id} OK ({dt:.1f}s, {rec['size_mb']} MB, "
                    f"beats={rec['beats']}, figs={rec['pdf_figs_used']}, attempt={attempt})"
                )
                return ep_id, True, "built"
            last_err = f"verify failed: {reason}"
        else:
            last_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}")[-800:]

        if attempt == 1:
            log(f"[RETRY] {ep_id} attempt 1 failed ({last_err.splitlines()[-1] if last_err else 'err'}), retrying in 3s...")
            time.sleep(3)

    dt = time.time() - t0
    with _PRINT_LOCK:
        counter["done"] += 1
        idx = counter["done"]
    log(f"[{idx}/{total}] {ep_id} FAILED ({dt:.1f}s): {last_err}")
    return ep_id, False, last_err


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch build LoopModel EP.01-EP.82 videos under Video Standard v2.")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent episode subprocesses (default: 8)")
    parser.add_argument("--eps", help="Comma-separated episode IDs to build, e.g. ep01,ep02")
    parser.add_argument("--skip", help="Comma-separated episode IDs to skip, e.g. ep15,ep04")
    parser.add_argument("--force", action="store_true", help="Re-render even if present in state file")
    parser.add_argument("--qc-eps", help="Comma-separated sample episodes to dump 6 QC frames each")
    parser.add_argument("--qc-dir", default=str(DEFAULT_QC_DIR), help="Directory for sample QC frames")
    args = parser.parse_args()

    res = sch._make_catalog()
    cat = res[0] if isinstance(res, tuple) else res
    all_eps = [r[0] for r in cat]

    only = {x.strip() for x in args.eps.split(",") if x.strip()} if args.eps else None
    skip = {x.strip() for x in args.skip.split(",") if x.strip()} if args.skip else set()
    qc_eps = {x.strip() for x in args.qc_eps.split(",") if x.strip()} if args.qc_eps else set()

    targets = [e for e in all_eps if (only is None or e in only) and e not in skip]
    state = _load_state()
    counter = {"done": 0}
    total = len(targets)

    log(f"Starting Video Standard v2 batch for {total} episodes (workers={args.workers}, force={args.force}, skipped={sorted(skip)})...")
    t0 = time.time()
    failed: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [
            pool.submit(render_one, ep_id, args.qc_dir if ep_id in qc_eps else None, state, counter, total, args.force)
            for ep_id in targets
        ]
        for fut in as_completed(futs):
            ep_id, ok, msg = fut.result()
            if not ok:
                failed.append((ep_id, msg))

    dt = time.time() - t0
    log(f"Batch finished {total} episodes in {dt:.1f}s ({len(failed)} failed).")
    if failed:
        for ep_id, msg in sorted(failed):
            log(f"FAILED {ep_id}: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
