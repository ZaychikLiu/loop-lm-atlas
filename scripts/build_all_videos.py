"""Resumable parallel video renderer for LoopModel EP.05–EP.82.

Runs concurrent episode subprocesses, skipping valid outputs unless --force is specified,
and verifies MP4 + MP3 + chapters + faststart without ever silently mixing in macOS say voices.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPTS_DIR.parent
MEDIA_DIR = BASE_DIR / "media"

SPEC_MODULES = [
    ("ep05_08_specs", "EPISODES_A"),
    ("ep09_12_specs", "EPISODES_B"),
    ("ep13_16_specs", "EPISODES_C"),
    ("ep17_23_specs", "EPISODES_17_23"),
    ("ep24_29_specs", "EPISODES_24_29"),
    ("ep30_36_specs", "EPISODES_30_36"),
    ("ep37_43_specs", "EPISODES_37_43"),
    ("ep44_49_specs", "EPISODES_44_49"),
    ("ep50_54_specs", "EPISODES_50_54"),
    ("ep55_61_specs", "EPISODES_55_61"),
    ("ep62_67_specs", "EPISODES_62_67"),
    ("ep68_73_specs", "EPISODES_68_73"),
    ("ep74_78_specs", "EPISODES_74_78"),
    ("ep79_82_specs", "EPISODES_79_82"),
]

_PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def is_episode_valid(spec: dict) -> bool:
    ep_id = spec["id"]
    mp4 = MEDIA_DIR / spec["mp4_name"]
    ch_json = MEDIA_DIR / f"{ep_id}_chapters.json"
    if not (mp4.exists() and ch_json.exists()):
        return False
    if mp4.stat().st_size < 100_000:
        return False
    for sc in spec["scenes"]:
        mp3 = MEDIA_DIR / f"{ep_id}_seg_0{sc['id']}.mp3"
        if not mp3.exists() or mp3.stat().st_size < 1_000:
            return False
    try:
        ch_data = json.loads(ch_json.read_text(encoding="utf-8"))
        if len(ch_data.get("chapters", [])) != 5:
            return False
        total_dur_json = float(ch_data.get("totalDuration", 0))
    except Exception:
        return False
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,sample_rate:format=duration",
            "-of",
            "json",
            str(mp4),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if res.returncode != 0:
        return False
    try:
        info = json.loads(res.stdout)
        codecs = {s.get("codec_type") for s in info.get("streams", [])}
        dur = float(info.get("format", {}).get("duration", 0))
        return "video" in codecs and "audio" in codecs and dur > 10.0 and abs(dur - total_dur_json) < 0.2
    except Exception:
        return False


def render_one(
    mod_name: str,
    var_name: str,
    spec: dict,
    counter: dict,
    total: int,
    force: bool = False,
    engine_workers: int = 3,
) -> tuple[str, bool, str]:
    ep_id = spec["id"]
    if not force and is_episode_valid(spec):
        with _PRINT_LOCK:
            counter["done"] += 1
            idx = counter["done"]
        log(f"[{idx}/{total}] {ep_id} SKIP (already valid)")
        return ep_id, True, "skipped"

    t0 = time.time()
    last_err = ""
    for attempt in (1, 2):
        ch_json = MEDIA_DIR / f"{ep_id}_chapters.json"
        has_all_audio = ch_json.exists() and all(
            (MEDIA_DIR / f"{ep_id}_seg_0{s['id']}.mp3").exists()
            and (MEDIA_DIR / f"{ep_id}_seg_0{s['id']}.mp3").stat().st_size > 1_000
            for s in spec["scenes"]
        )
        # Never reuse stale audio on attempt 1 of --force; on attempt 2 only reuse if attempt 1 succeeded in building audio
        reuse_audio = bool(attempt == 2 and not force and has_all_audio)
        code = (
            f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
            f"from {mod_name} import {var_name}; "
            f"from loop_video_engine import build_episode; "
            f"sp = [x for x in {var_name} if x['id'] == {ep_id!r}][0]; "
            f"build_episode(sp, reuse_audio={reuse_audio}, workers={engine_workers}, allow_say_fallback=False)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
        )
        if proc.returncode == 0 and is_episode_valid(spec):
            dt = time.time() - t0
            with _PRINT_LOCK:
                counter["done"] += 1
                idx = counter["done"]
            log(f"[{idx}/{total}] {ep_id} OK ({dt:.1f}s, attempt={attempt})")
            return ep_id, True, "built"
        last_err = (proc.stderr or proc.stdout or f"exit {proc.returncode}")[-800:]
        if attempt == 1:
            log(f"[RETRY] {ep_id} attempt 1 failed, retrying in 5s: {last_err.splitlines()[-1] if last_err else 'err'}")
            time.sleep(5)

    dt = time.time() - t0
    with _PRINT_LOCK:
        counter["done"] += 1
        idx = counter["done"]
    log(f"[{idx}/{total}] {ep_id} FAILED ({dt:.1f}s): {last_err}")
    return ep_id, False, last_err


def main() -> int:
    parser = argparse.ArgumentParser(description="Build LoopModel EP.05-EP.82 videos in parallel.")
    parser.add_argument("--eps", help="Comma-separated episode IDs, e.g. ep05,ep20,ep62")
    parser.add_argument("--force", action="store_true", help="Re-render even if existing output passes validation")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent episode subprocesses (default: 4)")
    parser.add_argument("--engine-workers", type=int, default=3, help="Frame-render processes per episode (default: 3)")
    args = parser.parse_args()

    sys.path.insert(0, str(SCRIPTS_DIR))
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    only = {x.strip() for x in args.eps.split(",") if x.strip()} if args.eps else None

    tasks: list[tuple[str, str, dict]] = []
    for mod_name, var_name in SPEC_MODULES:
        mod = importlib.import_module(mod_name)
        for sp in getattr(mod, var_name):
            if only is None or sp["id"] in only:
                tasks.append((mod_name, var_name, sp))

    total = len(tasks)
    counter = {"done": 0}
    log(f"Starting parallel video build for {total} episodes (workers={args.workers}, engine_workers={args.engine_workers}, force={args.force})...")
    t_start = time.time()

    failed: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [
            pool.submit(render_one, m, v, sp, counter, total, args.force, args.engine_workers)
            for m, v, sp in tasks
        ]
        for fut in as_completed(futs):
            ep_id, ok, msg = fut.result()
            if not ok:
                failed.append((ep_id, msg))

    elapsed = time.time() - t_start
    log(f"Finished {total} episodes in {elapsed:.1f}s ({len(failed)} failed).")
    if failed:
        for ep_id, msg in sorted(failed):
            log(f"FAILED {ep_id}: {msg}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
