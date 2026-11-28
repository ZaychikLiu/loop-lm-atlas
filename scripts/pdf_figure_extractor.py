#!/usr/bin/env python3
"""Automated Zotero PDF Figure Extractor for LoopModel Video Standard v2.

Maps episode arXiv IDs (from sync_course_to_html._make_catalog()) to local Zotero PDFs,
detects Figure 1..4 captions with pdfplumber, crops clean high-DPI PNGs using pdftoppm + PIL,
trims white margins cleanly, and caches manifests under scripts/_pdf_figs_cache/<ep_id>/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pdfplumber
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPTS_DIR.parent
CACHE_ROOT = SCRIPTS_DIR / "_pdf_figs_cache"
ZOTERO_DB = Path("/Users/zaychik/Zotero/zotero.sqlite")
ZOTERO_STORAGE = Path("/Users/zaychik/Zotero/storage")

sys.path.insert(0, str(SCRIPTS_DIR))
import sync_course_to_html as sch

CAPTION_RE = re.compile(r"^(?:Figure|Fig\.?)\s*(\d+)(?:\s*[:.|—–-]\s*(.*)|\s*$|\s+([A-Z(\[].*))")


def fix_ligatures(s: str) -> str:
    return (
        s.replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
    )


def build_ep_pdf_map() -> dict[str, dict[str, str]]:
    """Map ep_id -> {arxiv_id, pdf_path} via a safe read-only temp copy of zotero.sqlite."""
    res = sch._make_catalog()
    cat = res[0] if isinstance(res, tuple) else res
    ep_arxiv: dict[str, str] = {}
    for row in cat:
        ep_id, desc = row[0], row[6]
        m = re.search(r"(\d{4}\.\d{4,5})", desc)
        if m:
            ep_arxiv[ep_id] = m.group(1)

    if not ZOTERO_DB.exists():
        return {}

    aid_to_pdf: dict[str, str] = {}
    with tempfile.NamedTemporaryFile(suffix=".sqlite") as tf:
        shutil.copy2(ZOTERO_DB, tf.name)
        con = sqlite3.connect(tf.name)
        rows = con.execute(
            """
            SELECT v.value, att.key, ia.path
            FROM items p
            JOIN itemData d ON p.itemID = d.itemID
            JOIN itemDataValues v ON d.valueID = v.valueID
            JOIN itemAttachments ia ON ia.parentItemID = p.itemID
            JOIN items att ON att.itemID = ia.itemID
            WHERE ia.contentType = 'application/pdf'
              AND (v.value LIKE '%arxiv%' OR v.value GLOB '*[0-9][0-9][0-9][0-9].[0-9][0-9][0-9][0-9]*')
            """
        ).fetchall()
        con.close()

    for val, akey, apath in rows:
        if not apath or not apath.startswith("storage:"):
            continue
        full = ZOTERO_STORAGE / akey / apath[len("storage:") :]
        if not full.exists():
            continue
        for aid in re.findall(r"\b(\d{4}\.\d{4,5})\b", str(val)):
            aid_to_pdf.setdefault(aid, str(full))

    out: dict[str, dict[str, str]] = {}
    for ep_id, aid in ep_arxiv.items():
        if aid in aid_to_pdf:
            out[ep_id] = {"arxiv_id": aid, "pdf_path": aid_to_pdf[aid]}
    return out


def _group_word_lines(page: pdfplumber.page.Page) -> list[dict[str, Any]]:
    pw = float(page.width)
    words = page.extract_words(use_text_flow=False, keep_blank_chars=False)
    buckets: dict[int, list[dict[str, Any]]] = {}
    for w in words:
        yk = round(w["top"] / 3.5)
        buckets.setdefault(yk, []).append(w)
    lines = []
    for yk in sorted(buckets):
        row = sorted(buckets[yk], key=lambda x: x["x0"])
        segs: list[list[dict[str, Any]]] = []
        cur: list[dict[str, Any]] = []
        for w in row:
            # Split only across the genuine 2-column center gutter so single-column captions stay intact.
            if cur and float(cur[-1]["x1"]) < 0.52 * pw and float(w["x0"]) > 0.48 * pw and (float(w["x0"]) - float(cur[-1]["x1"])) > 12.0:
                segs.append(cur)
                cur = [w]
            else:
                cur.append(w)
        if cur:
            segs.append(cur)
        for seg in segs:
            txt = fix_ligatures(" ".join(x["text"] for x in seg)).strip()
            lines.append(
                {
                    "text": txt,
                    "x0": min(x["x0"] for x in seg),
                    "x1": max(x["x1"] for x in seg),
                    "top": min(x["top"] for x in seg),
                    "bottom": max(x["bottom"] for x in seg),
                    "n_words": len(seg),
                }
            )
    return lines


def _trim_white_border(img: Image.Image, pad: int = 16, thresh: int = 246) -> Image.Image:
    arr = np.asarray(img.convert("RGB"))
    mask = np.any(arr < thresh, axis=2)
    if not np.any(mask):
        return img
    ys, xs = np.where(mask)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(arr.shape[0], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(arr.shape[1], int(xs.max()) + 1 + pad)
    return img.crop((x0, y0, x1, y1))


def _is_valid_figure(img: Image.Image) -> bool:
    w, h = img.size
    if w < 260 or h < 110:
        return False
    ratio = w / max(1, h)
    if ratio < 0.55 or ratio > 6.5:
        return False
    arr = np.asarray(img.convert("L"))
    ink_frac = float(np.mean(arr < 238))
    return 0.008 <= ink_frac <= 0.85


def _is_prose_line(ln: dict[str, Any], col_w: float) -> bool:
    txt = ln["text"]
    lw = ln["x1"] - ln["x0"]
    if ln["x0"] < 42.0 or lw < 0.50 * col_w:
        return False
    if CAPTION_RE.match(txt) or re.match(r"^(?:Table)\s*\d+[:.\s]", txt, re.I):
        return False
    if re.match(r"^\([a-z]\)\s", txt) or "arxiv:" in txt.lower():
        return False
    alpha = re.sub(r"[^A-Za-z]", "", txt)
    if len(alpha) < 28:
        return False
    long_alpha_words = re.findall(r"[A-Za-z]{3,}", txt)
    if len(long_alpha_words) < 3 and not re.search(r"[a-z]{14,}", txt):
        return False
    return True


def _detect_figure_boxes(page: pdfplumber.page.Page) -> list[dict[str, Any]]:
    pw, ph = float(page.width), float(page.height)
    lines = _group_word_lines(page)
    captions = []
    for idx, ln in enumerate(lines):
        m = CAPTION_RE.match(ln["text"])
        if not m:
            continue
        fig_num = int(m.group(1))
        if fig_num > 12:
            continue
        cap_top = ln["top"]
        cap_bot = ln["bottom"]
        cap_x0 = ln["x0"]
        cap_x1 = ln["x1"]
        cap_text = ln["text"]
        for nxt in lines[idx + 1 : idx + 6]:
            if nxt["top"] - cap_bot > 5.0:
                break
            if abs(nxt["x0"] - cap_x0) < 48 and not CAPTION_RE.match(nxt["text"]):
                cap_bot = nxt["bottom"]
                cap_x1 = max(cap_x1, nxt["x1"])
                cap_text += " " + nxt["text"]
            else:
                break
        captions.append(
            {
                "fig_num": fig_num,
                "caption": cap_text[:240],
                "cap_top": cap_top,
                "cap_bot": cap_bot,
                "cap_x0": cap_x0,
                "cap_x1": cap_x1,
            }
        )

    if not captions:
        return []

    primitives = []
    shaded_prose_boxes = []
    for col_list in (page.images, page.rects, page.curves, page.lines):
        for o in col_list:
            ow = float(o["x1"]) - float(o["x0"])
            oh = float(o["bottom"]) - float(o["top"])
            if ow < 1.0 and oh < 1.0:
                continue
            if ow > 0.96 * pw and oh > 0.90 * ph:
                continue
            # Filter out shaded Abstract / Overview prose boxes (>=3 prose lines inside rect)
            if oh > 70 and ow > 0.48 * pw:
                inside_prose = sum(
                    1
                    for ln in lines
                    if float(o["x0"]) - 4 <= ln["x0"]
                    and ln["x1"] <= float(o["x1"]) + 4
                    and float(o["top"]) - 4 <= ln["top"]
                    and ln["bottom"] <= float(o["bottom"]) + 4
                    and _is_prose_line(ln, ow)
                )
                if inside_prose >= 3:
                    shaded_prose_boxes.append((float(o["x0"]), float(o["top"]), float(o["x1"]), float(o["bottom"])))
                    continue
            primitives.append((float(o["x0"]), float(o["top"]), float(o["x1"]), float(o["bottom"])))

    is_two_col = (
        sum(1 for l in lines if l["x1"] < 0.51 * pw and (l["x1"] - l["x0"]) > 0.20 * pw) >= 4
        and sum(1 for l in lines if l["x0"] > 0.48 * pw and (l["x1"] - l["x0"]) > 0.20 * pw) >= 4
    )

    results = []
    for cap in captions:
        cx0, ctop, cx1 = cap["cap_x0"], cap["cap_top"], cap["cap_x1"]
        band_y0 = max(34.0, ctop - 180.0)
        if is_two_col and cx0 < 0.44 * pw and cx1 < 0.52 * pw:
            opp_prose = sum(
                1
                for ln in lines
                if band_y0 <= ln["top"] < ctop - 8.0 and ln["x0"] >= 0.48 * pw and _is_prose_line(ln, 0.45 * pw)
            )
            col_x0, col_x1 = (42.0, 0.51 * pw) if opp_prose >= 2 else (42.0, pw - 24.0)
        elif is_two_col and cx0 > 0.48 * pw:
            opp_prose = sum(
                1
                for ln in lines
                if band_y0 <= ln["top"] < ctop - 8.0 and ln["x1"] <= 0.52 * pw and _is_prose_line(ln, 0.45 * pw)
            )
            col_x0, col_x1 = (0.49 * pw, pw - 24.0) if opp_prose >= 2 else (42.0, pw - 24.0)
        else:
            col_x0, col_x1 = 42.0, pw - 24.0
        col_w = col_x1 - col_x0

        upper_y = 34.0
        if col_w < 0.65 * pw:
            for ln in lines:
                if ln["bottom"] < ctop - 10.0 and ln["x0"] < 0.42 * pw and ln["x1"] > 0.58 * pw:
                    upper_y = max(upper_y, ln["bottom"] + 8.0)
            for pr in primitives:
                if pr[3] < ctop - 10.0 and (pr[3] - pr[1]) <= 3.0 and pr[0] < 0.42 * pw and pr[2] > 0.58 * pw:
                    upper_y = max(upper_y, pr[3] + 8.0)
        for sb in shaded_prose_boxes:
            if sb[3] < ctop - 8:
                if not (sb[2] < col_x0 + 20 or sb[0] > col_x1 - 20):
                    upper_y = max(upper_y, sb[3] + 8.0)
        for other in captions:
            if other["cap_bot"] < ctop - 10:
                if not (other["cap_x1"] < col_x0 + 20 or other["cap_x0"] > col_x1 - 20):
                    upper_y = max(upper_y, other["cap_bot"] + 8.0)

        # Also stop below any Table caption or wide horizontal table rule above the figure legend
        has_table_above = False
        for ln in lines:
            if upper_y < ln["top"] < ctop - 12 and re.match(r"^Table\s*\d+[:.\s]", ln["text"], re.I):
                if not (ln["x1"] < col_x0 + 20 or ln["x0"] > col_x1 - 20):
                    upper_y = max(upper_y, ln["bottom"] + 8.0)
                    has_table_above = True

        in_col_lines = [
            ln
            for ln in lines
            if upper_y < ln["top"] < ctop - 4
            and ln["x0"] >= col_x0 - 12
            and ln["x1"] <= col_x1 + 12
        ]

        # Stop below any wide horizontal rule that is a Table bottomrule (exclude internal plot gridlines inside a frame)
        if has_table_above:
            enclosing_frames = [
                pr
                for pr in primitives
                if (pr[2] - pr[0]) >= 0.55 * col_w and (pr[3] - pr[1]) >= 45.0
            ]
            wide_hrules = sorted(
                [
                    pr
                    for pr in primitives
                    if upper_y < pr[1] < ctop - 25
                    and (pr[3] - pr[1]) <= 2.5
                    and (pr[2] - pr[0]) >= 0.72 * col_w
                    and not any(
                        fr[0] <= pr[0] + 6 and pr[2] <= fr[2] + 6 and fr[1] < pr[1] - 6 and fr[3] > pr[3] + 6
                        for fr in enclosing_frames
                    )
                ],
                key=lambda p: p[3],
                reverse=True,
            )
            for hr in wide_hrules:
                above_rows = [
                    ln
                    for ln in in_col_lines
                    if hr[1] - 28 <= ln["top"] < hr[1]
                    and len(re.findall(r"\d+\.\d+", ln["text"])) >= 3
                ]
                if above_rows:
                    upper_y = max(upper_y, hr[3] + 8.0)
                    break

        in_col_lines = [
            ln
            for ln in lines
            if upper_y < ln["top"] < ctop - 4
            and ln["x0"] >= col_x0 - 12
            and ln["x1"] <= col_x1 + 12
        ]
        cand_prims = [
            pr
            for pr in primitives
            if pr[3] <= ctop - 1.5
            and pr[1] >= upper_y
            and pr[2] > col_x0
            and pr[0] < col_x1
        ]

        in_col_desc = sorted(in_col_lines, key=lambda l: l["bottom"], reverse=True)
        prose_streak = 0
        last_prose_top = None
        for ln in in_col_desc:
            lw = ln["x1"] - ln["x0"]
            if _is_prose_line(ln, col_w):
                if last_prose_top is not None and last_prose_top - ln["bottom"] > 18.0:
                    prose_streak = 0
                prose_streak += 1
                last_prose_top = ln["top"]
                if prose_streak >= 2:
                    # Include bottom of the lowest prose line (plus any subscript hanging 3pt below it)
                    upper_y = max(upper_y, first_prose_bottom + 6.0)
                    break
                if prose_streak == 1:
                    first_prose_bottom = ln["bottom"]
            elif lw >= 0.30 * col_w:
                prose_streak = 0
                last_prose_top = None

        fig_prims = [
            pr for pr in cand_prims if pr[1] >= upper_y - 2 and pr[3] <= ctop - 1.0
        ]
        fig_words = [
            ln
            for ln in in_col_lines
            if ln["top"] >= upper_y and ln["bottom"] <= ctop - 1.0
        ]

        boxes = list(fig_prims) + [(ln["x0"], ln["top"], ln["x1"], ln["bottom"]) for ln in fig_words]
        if not boxes:
            continue
        bx0 = max(col_x0, min(b[0] for b in boxes) - 10.0)
        by0 = max(upper_y, min(b[1] for b in boxes) - 8.0)
        bx1 = min(col_x1, max(b[2] for b in boxes) + 10.0)
        by1 = min(ctop - 1.5, max(b[3] for b in boxes) + 6.0)
        if by1 - by0 < 38 or bx1 - bx0 < 90:
            continue

        results.append(
            {
                "fig_num": cap["fig_num"],
                "caption": cap["caption"],
                "bbox": (bx0, by0, bx1, by1),
            }
        )
    return results


def extract_episode_figures(
    ep_id: str,
    pdf_path: str,
    max_figs: int = 4,
    max_pages: int = 16,
    dpi: int = 220,
    force: bool = False,
) -> list[dict[str, Any]]:
    out_dir = CACHE_ROOT / ep_id
    manifest_path = out_dir / "manifest.json"
    if not force and manifest_path.exists():
        try:
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            if all((out_dir / f["file"]).exists() for f in cached):
                return cached
        except Exception:
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[dict[str, Any]] = []
    seen_nums: set[int] = set()

    with pdfplumber.open(pdf_path) as pdf, tempfile.TemporaryDirectory(prefix=f"pdffig_{ep_id}_") as tmp_s:
        tmp_dir = Path(tmp_s)
        n_pages = min(len(pdf.pages), max_pages)
        for pno in range(1, n_pages + 1):
            if len(extracted) >= max_figs:
                break
            page = pdf.pages[pno - 1]
            cands = _detect_figure_boxes(page)
            cands = [c for c in cands if c["fig_num"] not in seen_nums]
            if not cands:
                continue

            prefix = tmp_dir / f"p{pno}"
            subprocess.run(
                ["pdftoppm", "-png", "-r", str(dpi), "-f", str(pno), "-l", str(pno), pdf_path, str(prefix)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            png_files = list(tmp_dir.glob(f"p{pno}-*.png"))
            if not png_files:
                continue
            page_img = Image.open(png_files[0]).convert("RGB")
            scale = dpi / 72.0

            for cand in cands:
                if len(extracted) >= max_figs:
                    break
                bx0, by0, bx1, by1 = cand["bbox"]
                px0 = max(0, int(bx0 * scale))
                py0 = max(0, int(by0 * scale))
                px1 = min(page_img.width, int(bx1 * scale))
                py1 = min(page_img.height, int(by1 * scale))
                if px1 - px0 < 120 or py1 - py0 < 60:
                    continue
                crop = _trim_white_border(page_img.crop((px0, py0, px1, py1)), pad=18)
                if not _is_valid_figure(crop):
                    continue
                fn = f"fig{cand['fig_num']}_p{pno}.png"
                crop.save(out_dir / fn, format="PNG", optimize=True)
                seen_nums.add(cand["fig_num"])
                extracted.append(
                    {
                        "fig_num": cand["fig_num"],
                        "page": pno,
                        "caption": cand["caption"],
                        "file": fn,
                        "w": crop.width,
                        "h": crop.height,
                    }
                )

    extracted.sort(key=lambda x: x["fig_num"])
    manifest_path.write_text(json.dumps(extracted, ensure_ascii=False, indent=2), encoding="utf-8")
    return extracted


def _extract_worker(task: tuple[str, str, str, bool]) -> str:
    ep_id, arxiv_id, pdf_path, force = task
    try:
        figs = extract_episode_figures(ep_id, pdf_path, force=force)
        summary = [f"{f['file']} ({f['w']}x{f['h']})" for f in figs]
        return f"{ep_id} ({arxiv_id}): extracted {len(figs)} figures -> {summary}"
    except Exception as exc:
        return f"{ep_id} ({arxiv_id}): ERROR extracting ({exc})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract figures from Zotero PDFs for LoopModel videos.")
    parser.add_argument("--eps", help="Comma-separated episode IDs, e.g. ep15,ep04")
    parser.add_argument("--all", action="store_true", help="Extract for all episodes with Zotero PDFs")
    parser.add_argument("--force", action="store_true", help="Re-extract even if cached")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent worker processes (default: 8)")
    args = parser.parse_args()

    ep_map = build_ep_pdf_map()
    if args.eps:
        targets = [x.strip() for x in args.eps.split(",") if x.strip()]
    elif args.all:
        targets = sorted(ep_map.keys())
    else:
        targets = ["ep15"]

    tasks = []
    for ep_id in targets:
        info = ep_map.get(ep_id)
        if not info:
            print(f"{ep_id}: no local Zotero PDF", flush=True)
            continue
        tasks.append((ep_id, info["arxiv_id"], info["pdf_path"], args.force))

    if args.workers <= 1 or len(tasks) <= 1:
        for t in tasks:
            print(_extract_worker(t), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            for line in pool.map(_extract_worker, tasks):
                print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
