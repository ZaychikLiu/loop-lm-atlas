#!/usr/bin/env python3
"""
LoopModel Video Standard v2 Engine (EP.01 - EP.82).

Design Language (Vox / AI Paper Slop editorial paper-cut + RUNTIME. minimalist schematic):
- 1920x1080 @ 24fps, dark textured charcoal desk (#111214) with radial vignette
- Single-focus beats (~10-16s per beat, 16-22 beats per episode), >= 40% negative space
- 6 visual beat templates:
  1. paper_quote       (tilted warm cream clip + vermilion bar + animated highlighter sweep)
  2. pdf_figure        (real Zotero PDF figure cropped via pdf_figure_extractor + subtle Ken Burns)
  3. progressive_steps (teal banner + cream active step vs dark recessed inactive steps)
  4. arch_schematic    (RUNTIME. dark-forest horizontal architecture blocks + #C8F550 highlights)
  5. metric_bars       (RUNTIME. animated quantitative bars / minimalist editorial table)
  6. takeaway_clip     (warm cream summary / limitations slip with progressive reveal)
- Frameless bottom karaoke-highlighted subtitles (word/token amber sweep over white text)
- Zero clipping: uses token/CJK-kinsoku wrapping + dynamic font scaling; reuses existing -16 LUFS audio.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SCRIPTS_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPTS_DIR.parent
MEDIA_DIR = BASE_DIR / "media"
CACHE_FIGS_DIR = SCRIPTS_DIR / "_pdf_figs_cache"

W, H = 1920, 1080
FPS = 24
AUDIO_SR = 24000
PAUSE_BETWEEN_SCENES = 0.45

# Editorial Palette (Vox / AI Paper Slop + RUNTIME.)
C_DESK = (17, 18, 20)          # #111214
C_CREAM = (244, 239, 226)      # #F4EFE2
C_MATTE = (250, 247, 240)      # #FAF7F0
C_INK_DARK = (22, 22, 24)      # #161618
C_INK_MUTED_DARK = (92, 88, 80)
C_INK_LIGHT = (244, 242, 236)  # #F4F2EC
C_INK_DIM = (128, 130, 138)
C_CARD_DARK = (26, 28, 33)     # #1A1C21
C_CARD_BORDER = (46, 49, 58)
C_TAPE = (234, 179, 8)         # #EAB308
C_AMBER = (245, 184, 46)       # #F5B82E
C_VERMILION = (217, 70, 47)    # #D9462F
C_HIGHLIGHT = (246, 198, 172)  # warm coral-peach marker highlight behind dark ink
C_HIGHLIGHT_GOLD = (248, 222, 132)
C_TEAL = (14, 106, 120)        # #0E6A78
C_FOREST = (11, 28, 24)        # #0B1C18
C_FOREST_CARD = (18, 42, 36)   # #122A24
C_FOREST_BORDER = (34, 72, 62)
C_LIME = (200, 245, 80)        # #C8F550

HEITI_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"
HIRAGINO_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"
SONGTI_PATH = "/System/Library/Fonts/Supplemental/Songti.ttc"
MENLO_PATH = "/System/Library/Fonts/Menlo.ttc"
DIN_COND_PATH = "/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf"

# Worker globals
_BG_DESK: Image.Image | None = None
_FONTS: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
_TEXT_SIZE_CACHE: dict[tuple[str, int], tuple[int, int]] = {}
_WRAP_CACHE: dict[tuple[str, int, int], list[str]] = {}
_PDF_IMG_CACHE: dict[str, Image.Image] = {}
_TAPE_CACHE: dict[str, Image.Image] = {}

_NO_START_CHARS = set("。，、；：！？）》」』】.,;:!?)%］｝")
_NO_END_CHARS = set("（《「『【([［｛")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[./:\-+^'×][A-Za-z0-9_]+)*%?|\s+|.")
HAS_CJK_RE = re.compile(r"[\u2e80-\u9fff\uf900-\ufaff\ufe30-\ufe4f\uff00-\uffef\u3000-\u303f]")


def san(text: str) -> str:
    rep = {
        "⊊": " < ",
        "⊆": " <= ",
        "⊂": " < ",
        "⊃": " > ",
        "∀": "forall ",
        "∃": "exists ",
        "↔": "<->",
        "−": "-",
        "✓": "[OK]",
        "✔": "[OK]",
        "✗": "[X]",
        "✘": "[X]",
        "†": "*",
        "‡": "**",
        "⋆": "*",
        "ℓ": "l",
    }
    out = str(text or "")
    for k, v in rep.items():
        if k in out:
            out = out.replace(k, v)
    return out


def get_font(family: str, size: int, text: str = "") -> ImageFont.FreeTypeFont:
    # Menlo / DIN Condensed lack CJK glyphs; route CJK/fullwidth strings to Heiti cleanly.
    if family in ("mono", "din") and text and HAS_CJK_RE.search(text):
        family = "heiti"
    key = (family, size)
    f = _FONTS.get(key)
    if f is not None:
        return f
    specs = {
        "heiti": (HEITI_PATH, 1),
        "reg": (HIRAGINO_PATH, 0),
        "song": (SONGTI_PATH, 1),
        "mono": (MENLO_PATH, 1),
        "din": (DIN_COND_PATH, 0),
    }
    path, idx = specs.get(family, (HEITI_PATH, 1))
    try:
        f = ImageFont.truetype(path, size=size, index=idx)
    except Exception:
        f = ImageFont.truetype(HEITI_PATH, size=size, index=0) if os.path.exists(HEITI_PATH) else ImageFont.load_default()
    _FONTS[key] = f
    return f


def ease_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def text_size(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    text = san(text)
    key = (text, id(font))
    res = _TEXT_SIZE_CACHE.get(key)
    if res is None:
        bb = draw.textbbox((0, 0), text, font=font)
        res = (bb[2] - bb[0], bb[3] - bb[1])
        if len(_TEXT_SIZE_CACHE) >= 8192:
            _TEXT_SIZE_CACHE.clear()
        _TEXT_SIZE_CACHE[key] = res
    return res


def select_fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: int,
    family: str,
    pref_size: int,
    min_size: int = 14,
) -> ImageFont.FreeTypeFont:
    text = san(text)
    sz = pref_size
    while sz >= min_size:
        f = get_font(family, sz, text)
        w, _ = text_size(draw, text, f)
        if w <= max_w:
            return f
        sz -= 2
    return get_font(family, min_size, text)


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, max_w: int) -> list[str]:
    text = san(text).strip()
    if not text:
        return []
    ckey = (text, id(font), max_w)
    cached = _WRAP_CACHE.get(ckey)
    if cached is not None:
        return list(cached)

    tokens = _TOKEN_RE.findall(text)
    lines: list[str] = []
    cur = ""
    for tok in tokens:
        if not cur and tok.isspace():
            continue
        cand = cur + tok
        w, _ = text_size(draw, cand, font)
        if w <= max_w or not cur:
            cur = cand
        else:
            if len(tok) == 1 and tok in _NO_START_CHARS:
                cur = cand
                continue
            if cur and cur[-1] in _NO_END_CHARS and len(cur) > 1:
                lines.append(cur[:-1].rstrip())
                cur = cur[-1] + tok.lstrip()
            else:
                lines.append(cur.rstrip())
                cur = tok.lstrip()
    if cur.strip():
        lines.append(cur.strip())

    if len(_WRAP_CACHE) >= 4096:
        _WRAP_CACHE.clear()
    _WRAP_CACHE[ckey] = list(lines)
    return lines


def fit_wrapped_block(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_w: int,
    max_lines: int,
    family: str,
    pref_size: int,
    min_size: int = 18,
) -> tuple[ImageFont.FreeTypeFont, list[str]]:
    text = san(text)
    first_fit: tuple[ImageFont.FreeTypeFont, list[str]] | None = None
    for sz in range(pref_size, min_size - 1, -2):
        f = get_font(family, sz, text)
        lines = wrap_text(draw, text, f, max_w)
        if len(lines) <= max_lines:
            if first_fit is None:
                first_fit = (f, lines)
            last_clean = lines[-1].strip("。！？!?.,:：；; ") if lines else ""
            if len(lines) == 1 or len(last_clean) >= 4:
                return f, lines
            # Try a few slightly smaller sizes to avoid 1-3 char orphan final lines
            if sz <= pref_size - 6:
                return first_fit
    if first_fit is not None:
        return first_fit
    f = get_font(family, min_size, text)
    lines = wrap_text(draw, text, f, max_w)[:max_lines]
    if lines:
        last = lines[-1]
        while len(last) > 4 and text_size(draw, last + "…", f)[0] > max_w:
            last = last[:-1]
        if len(wrap_text(draw, text, f, max_w)) > max_lines:
            lines[-1] = last.rstrip() + "…"
    return f, lines


def _init_worker():
    global _BG_DESK
    if _BG_DESK is not None:
        return
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[0:H, 0:W]
    dx = (xx - W * 0.5) / (W * 0.55)
    dy = (yy - H * 0.45) / (H * 0.60)
    dist2 = dx * dx + dy * dy
    vignette = np.clip(1.0 - 0.38 * dist2, 0.48, 1.0)
    grain = rng.normal(0.0, 0.9, size=(H, W)).astype(np.float32)

    base = np.zeros((H, W, 3), dtype=np.float32)
    for c_i, ch in enumerate(C_DESK):
        base[:, :, c_i] = ch * vignette + grain
    # Subtle soft bottom scrim for frameless subtitles (y >= 880)
    scrim_y = np.clip((yy - 860.0) / 220.0, 0.0, 1.0)
    base *= (1.0 - 0.36 * scrim_y[:, :, None])
    arr = np.clip(base, 0, 255).astype(np.uint8)
    _BG_DESK = Image.fromarray(arr, mode="RGB")


def _load_pdf_fig(path: str) -> Image.Image:
    im = _PDF_IMG_CACHE.get(path)
    if im is None:
        im = Image.open(path).convert("RGB")
        _PDF_IMG_CACHE[path] = im
    return im


def _paste_tilted_card(
    canvas: Image.Image,
    card: Image.Image,
    cx: int,
    cy: int,
    angle: float = -0.6,
    shadow_alpha: int = 125,
) -> None:
    cw, ch = card.size
    pad = 44
    rgba = Image.new("RGBA", (cw + pad * 2, ch + pad * 2), (0, 0, 0, 0))
    # Soft drop shadow
    sh = Image.new("RGBA", (cw + pad * 2, ch + pad * 2), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(sh)
    sdraw.rounded_rectangle((pad + 4, pad + 14, pad + cw + 4, pad + ch + 14), radius=10, fill=(0, 0, 0, shadow_alpha))
    sh = sh.filter(ImageFilter.GaussianBlur(14))

    rgba = Image.alpha_composite(rgba, sh)
    card_rgba = card.convert("RGBA")
    rgba.paste(card_rgba, (pad, pad), card_rgba)
    if abs(angle) > 0.01:
        rgba = rgba.rotate(angle, resample=Image.BICUBIC, expand=True)
    px = int(cx - rgba.width / 2)
    py = int(cy - rgba.height / 2)
    canvas.paste(rgba, (px, py), rgba)


def _get_tape_badge(tape_txt: str) -> Image.Image:
    key = san(tape_txt).upper()
    cached = _TAPE_CACHE.get(key)
    if cached is not None:
        return cached
    tmp_draw = ImageDraw.Draw(Image.new("RGB", (4, 4)))
    tf = select_fit_font(tmp_draw, key, 540, "heiti", 22, 15)
    tw, th = text_size(tmp_draw, key, tf)
    tape_w, tape_h = tw + 34, th + 18
    tape_img = Image.new("RGBA", (tape_w + 16, tape_h + 16), (0, 0, 0, 0))
    td = ImageDraw.Draw(tape_img)
    td.rectangle((8, 8, 8 + tape_w, 8 + tape_h), fill=C_TAPE + (255,))
    td.text((8 + 17, 8 + (tape_h - th) // 2 - 2), key, font=tf, fill=C_INK_DARK)
    tape_rot = tape_img.rotate(1.4, resample=Image.BICUBIC, expand=True)
    if len(_TAPE_CACHE) >= 256:
        _TAPE_CACHE.clear()
    _TAPE_CACHE[key] = tape_rot
    return tape_rot


def _compute_subtitle_state(
    draw: ImageDraw.ImageDraw,
    local_t: float,
    ch_lines: list[dict[str, Any]],
) -> tuple[int, str, ImageFont.FreeTypeFont, list[str], int]:
    if not ch_lines:
        return -1, "", get_font("heiti", 32), [], 0
    cue_idx = len(ch_lines) - 1
    active_cue = ch_lines[-1]
    for ci, ln in enumerate(ch_lines):
        if local_t <= ln["end"] + 1e-4:
            cue_idx = ci
            active_cue = ln
            break
    sub_txt = san(active_cue.get("text", "")).strip()
    if not sub_txt:
        return cue_idx, "", get_font("heiti", 32), [], 0
    c_dur = max(0.25, float(active_cue["end"]) - float(active_cue["start"]))
    q_t = int(local_t * 8.0) / 8.0
    frac = max(0.0, min(1.0, (q_t - float(active_cue["start"])) / c_dur))

    sub_font = get_font("heiti", 32)
    lines = wrap_text(draw, sub_txt, sub_font, 1420)
    if len(lines) > 2:
        sub_font = get_font("heiti", 27)
        lines = wrap_text(draw, sub_txt, sub_font, 1520)[:2]

    total_chars = max(1, sum(len(l) for l in lines))
    lit_chars = int(round(frac * total_chars * 1.08))
    return cue_idx, sub_txt, sub_font, lines, lit_chars


def _draw_chrome_and_subtitle(
    img: Image.Image,
    draw: ImageDraw.ImageDraw,
    ep_badge: str,
    beat: dict[str, Any],
    prog_px: int,
    sub_state: tuple[int, str, ImageFont.FreeTypeFont, list[str], int],
    beat_idx: int,
    total_beats: int,
) -> None:
    # 1. Top hairline progress bar (4px quantized)
    draw.rectangle((0, 0, W, 4), fill=(36, 38, 44))
    if prog_px > 0:
        draw.rectangle((0, 0, prog_px, 4), fill=C_TAPE)

    # 2. Top-left cached rotated yellow tape chapter label
    tape_rot = _get_tape_badge(beat.get("tape", "CORE INSIGHT"))
    img.paste(tape_rot, (78, 36), tape_rot)

    # 3. Top-right episode mono tag
    ep_s = san(ep_badge)
    ef = get_font("mono", 17, ep_s)
    ew, _ = text_size(draw, ep_s, ef)
    draw.text((W - 86 - ew, 48), ep_s, font=ef, fill=C_INK_DIM)

    # 4. Bottom-right source / beat index tag
    src_txt = san(beat.get("source_tag", f"BEAT {beat_idx + 1:02d} / {total_beats:02d}"))
    sf = get_font("mono", 16, src_txt)
    sw, _ = text_size(draw, src_txt, sf)
    draw.text((W - 86 - sw, H - 155), src_txt, font=sf, fill=(116, 118, 126))

    # 5. Frameless karaoke-highlighted bottom subtitle
    _, sub_txt, sub_font, lines, lit_chars = sub_state
    if not sub_txt:
        return

    lh = 44
    start_y = 950 if len(lines) == 2 else 974
    char_cursor = 0
    for li, line in enumerate(lines):
        lw, _ = text_size(draw, line, sub_font)
        x = (W - lw) / 2.0
        y = start_y + li * lh
        # Clean soft drop shadow for entire line
        draw.text((x + 2, y + 3), line, font=sub_font, fill=(0, 0, 0))
        draw.text((x, y + 2), line, font=sub_font, fill=(8, 9, 11))

        # Segment into highlighted prefix vs unlit suffix cleanly at word/char boundary
        n_here = max(0, min(len(line), lit_chars - char_cursor))
        if n_here >= len(line):
            draw.text((x, y), line, font=sub_font, fill=C_AMBER)
        elif n_here <= 0:
            draw.text((x, y), line, font=sub_font, fill=C_INK_LIGHT)
        else:
            # Snap split away from middle of ASCII word
            if line[n_here - 1].isascii() and line[n_here - 1].isalnum() and n_here < len(line) and line[n_here].isalnum():
                while n_here < len(line) and line[n_here].isalnum():
                    n_here += 1
            prefix = line[:n_here]
            suffix = line[n_here:]
            draw.text((x, y), prefix, font=sub_font, fill=C_AMBER)
            pw = draw.textlength(prefix, font=sub_font)
            draw.text((x + pw, y), suffix, font=sub_font, fill=C_INK_LIGHT)
        char_cursor += len(line)


# ---------------------------------------------------------------------------
# 6 Visual Beat Renderers
# ---------------------------------------------------------------------------

def _render_paper_quote(canvas: Image.Image, beat: dict[str, Any], beat_p: float) -> None:
    cw, ch = 1240, 440
    card = Image.new("RGB", (cw, ch), C_CREAM)
    cd = ImageDraw.Draw(card)
    # Left vermilion editorial stripe
    cd.rectangle((0, 0, 12, ch), fill=C_VERMILION)

    kicker = san(beat.get("kicker", "KEY INSIGHT"))
    kf = select_fit_font(cd, kicker, cw - 120, "heiti", 23, 16)
    cd.text((58, 46), kicker, font=kf, fill=C_INK_MUTED_DARK)

    quote = san(beat.get("quote", ""))
    qf, lines = fit_wrapped_block(cd, quote, cw - 130, 3, "song", 42, 26)
    _, line_h_px = text_size(cd, "中Ag", qf)
    lh = int(line_h_px * 1.42)
    block_h = len(lines) * lh
    qy = max(112, (ch - 50 - block_h) // 2 + 22)

    # Decide which line gets the highlighter sweep (default: last or longest key line)
    hl_idx = min(len(lines) - 1, beat.get("highlight_line", len(lines) - 1))
    sweep = ease_out(min(1.0, max(0.0, (beat_p - 0.12) / 0.42)))

    for i, ln in enumerate(lines):
        ly = qy + i * lh
        if i == hl_idx and sweep > 0.02:
            lw, lbh = text_size(cd, ln, qf)
            hx1 = 58 + int((lw + 10) * sweep)
            cd.rectangle((54, ly + 4, hx1, ly + lbh + 12), fill=C_HIGHLIGHT)
        cd.text((58, ly), ln, font=qf, fill=C_INK_DARK)

    _paste_tilted_card(canvas, card, W // 2, 485, angle=-0.55)

    foot = san(beat.get("footnote", "")).strip()
    if foot:
        d = ImageDraw.Draw(canvas)
        ff = select_fit_font(d, foot, 1240, "heiti", 22, 16)
        fw, _ = text_size(d, foot, ff)
        d.text(((W - fw) / 2, 758), foot, font=ff, fill=C_INK_DIM)


def _render_pdf_figure(canvas: Image.Image, beat: dict[str, Any], beat_p: float) -> None:
    fig_img = _load_pdf_fig(beat["fig_path"])
    fw, fh = fig_img.size

    max_frame_w, max_frame_h = 1360, 560
    scale0 = min(max_frame_w / fw, max_frame_h / fh)
    # Subtle Ken Burns zoom (1.00 -> 1.018)
    zoom = 1.0 + 0.018 * ease_out(beat_p)
    disp_w = max(100, int(fw * scale0))
    disp_h = max(80, int(fh * scale0))

    pad_x, pad_top, pad_bot = 34, 28, 72
    card_w = max(920, disp_w + pad_x * 2)
    card_h = disp_h + pad_top + pad_bot
    card = Image.new("RGB", (card_w, card_h), C_MATTE)

    if zoom > 1.001:
        zw = int(disp_w * zoom)
        zh = int(disp_h * zoom)
        resized = fig_img.resize((zw, zh), Image.Resampling.LANCZOS)
        ox = (zw - disp_w) // 2
        oy = (zh - disp_h) // 2
        cropped = resized.crop((ox, oy, ox + disp_w, oy + disp_h))
    else:
        cropped = fig_img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)

    fx = (card_w - disp_w) // 2
    card.paste(cropped, (fx, pad_top))

    cd = ImageDraw.Draw(card)
    cd.rectangle((0, 0, card_w - 1, card_h - 1), outline=(224, 218, 204), width=2)
    cd.line((pad_x, pad_top + disp_h + 14, card_w - pad_x, pad_top + disp_h + 14), fill=(224, 218, 204), width=2)

    cap = san(beat.get("caption", ""))
    cf = select_fit_font(cd, cap, card_w - pad_x * 2, "heiti", 22, 15)
    cd.text((pad_x, pad_top + disp_h + 26), cap, font=cf, fill=C_INK_DARK)

    _paste_tilted_card(canvas, card, W // 2, 488, angle=0.0)


def _render_progressive_steps(canvas: Image.Image, beat: dict[str, Any], beat_p: float) -> None:
    steps = beat.get("steps", [])[:4]
    if not steps:
        return
    n = len(steps)
    active_idx = min(n - 1, int(beat_p * n))

    bw = 1260
    left_x = (W - bw) // 2
    row_h = 112 if n <= 3 else 94
    gap = 18
    total_h = 74 + 22 + n * row_h + (n - 1) * gap
    top_y = max(145, (860 - total_h) // 2 + 45)

    d = ImageDraw.Draw(canvas)
    # Teal top banner
    d.rounded_rectangle((left_x, top_y, left_x + bw, top_y + 72), radius=8, fill=C_TEAL)
    hdr = san(beat.get("heading", ""))
    hf = select_fit_font(d, hdr, bw - 60, "heiti", 29, 19)
    _, hh = text_size(d, hdr, hf)
    d.text((left_x + 30, top_y + (72 - hh) // 2 - 2), hdr, font=hf, fill=(255, 255, 255))

    ry = top_y + 72 + 22
    for i, st in enumerate(steps):
        is_act = (i == active_idx)
        bg = C_CREAM if is_act else C_CARD_DARK
        fg = C_INK_DARK if is_act else C_INK_DIM
        sub_fg = C_INK_MUTED_DARK if is_act else (96, 98, 106)
        border = None if is_act else C_CARD_BORDER

        d.rounded_rectangle((left_x, ry, left_x + bw, ry + row_h), radius=8, fill=bg, outline=border, width=1)
        # Numbered badge
        badge_bg = C_VERMILION if is_act else (42, 44, 52)
        badge_fg = (255, 255, 255) if is_act else (112, 114, 122)
        d.rounded_rectangle((left_x + 22, ry + 18, left_x + 74, ry + row_h - 18), radius=6, fill=badge_bg)
        nf = get_font("din", 28)
        ns = f"{i + 1:02d}"
        nw, nh = text_size(d, ns, nf)
        d.text((left_x + 22 + (52 - nw) // 2, ry + (row_h - nh) // 2 - 2), ns, font=nf, fill=badge_fg)

        if isinstance(st, (tuple, list)):
            title_t, body_t = san(st[0]), san(st[1])
        else:
            title_t, body_t = san(st), ""

        if body_t:
            tf = select_fit_font(d, title_t, bw - 125, "heiti", 24, 17)
            bf = select_fit_font(d, body_t, bw - 125, "reg", 20, 14)
            d.text((left_x + 98, ry + 14), title_t, font=tf, fill=fg)
            d.text((left_x + 98, ry + 50), body_t, font=bf, fill=sub_fg)
        else:
            tf, tlines = fit_wrapped_block(d, title_t, bw - 125, 2, "heiti", 24, 16)
            _, th = text_size(d, "中A", tf)
            lh = int(th * 1.28)
            ty = ry + (row_h - len(tlines) * lh) // 2
            for li, ln in enumerate(tlines):
                d.text((left_x + 98, ty + li * lh), ln, font=tf, fill=fg)

        ry += row_h + gap


def _render_arch_schematic(canvas: Image.Image, beat: dict[str, Any], beat_p: float) -> None:
    cw, ch = 1360, 540
    left_x, top_y = (W - cw) // 2, 200
    d = ImageDraw.Draw(canvas)

    d.rounded_rectangle((left_x, top_y, left_x + cw, top_y + ch), radius=14, fill=C_FOREST, outline=C_FOREST_BORDER, width=2)
    kf = get_font("mono", 16)
    d.text((left_x + 42, top_y + 30), "RUNTIME / ARCHITECTURE SCHEMATIC", font=kf, fill=C_LIME)

    title = san(beat.get("heading", ""))
    tf = select_fit_font(d, title, cw - 84, "heiti", 30, 20)
    d.text((left_x + 42, top_y + 62), title, font=tf, fill=C_INK_LIGHT)
    d.line((left_x + 42, top_y + 114, left_x + cw - 42, top_y + 114), fill=C_FOREST_BORDER, width=2)

    nodes = beat.get("nodes", [])[:6]
    n = len(nodes)
    if n > 0:
        inner_w = cw - 96
        gap = 34
        box_w = min(220, (inner_w - (n - 1) * gap) // n)
        total_nw = n * box_w + (n - 1) * gap
        nx = left_x + (cw - total_nw) // 2
        ny = top_y + 178
        box_h = 160
        active_sweep = int(beat_p * n) % n

        for i, node in enumerate(nodes):
            label, sub, highlight = node["label"], node.get("sub", ""), node.get("highlight", False)
            is_focus = highlight or (i == active_sweep)
            outline_c = C_LIME if is_focus else C_FOREST_BORDER
            outline_w = 3 if highlight else (2 if is_focus else 1)
            fill_c = (21, 52, 44) if is_focus else C_FOREST_CARD
            d.rounded_rectangle((nx, ny, nx + box_w, ny + box_h), radius=12, fill=fill_c, outline=outline_c, width=outline_w)

            lf, llines = fit_wrapped_block(d, label, box_w - 22, 2, "heiti", 22, 14)
            _, lh_px = text_size(d, "中A", lf)
            ly0 = ny + 26 if sub else ny + (box_h - len(llines) * int(lh_px * 1.25)) // 2
            for li, ln in enumerate(llines):
                lw, _ = text_size(d, ln, lf)
                d.text((nx + (box_w - lw) / 2, ly0 + li * int(lh_px * 1.25)), ln, font=lf, fill=C_LIME if highlight else C_INK_LIGHT)

            if sub:
                sf = select_fit_font(d, sub, box_w - 20, "mono", 16, 11)
                sw, _ = text_size(d, sub, sf)
                d.text((nx + (box_w - sw) / 2, ny + box_h - 42), san(sub), font=sf, fill=C_INK_DIM if not is_focus else (196, 212, 206))

            if i < n - 1:
                ax0 = nx + box_w + 4
                ax1 = nx + box_w + gap - 4
                ay = ny + box_h // 2
                d.line((ax0, ay, ax1 - 6, ay), fill=C_LIME if is_focus else (70, 108, 96), width=3)
                d.polygon([(ax1, ay), (ax1 - 9, ay - 6), (ax1 - 9, ay + 6)], fill=C_LIME if is_focus else (70, 108, 96))
            nx += box_w + gap

    # Bottom takeaway strip
    foot = san(beat.get("footnote", ""))
    if foot:
        d.rounded_rectangle((left_x + 42, top_y + ch - 84, left_x + cw - 42, top_y + ch - 28), radius=8, fill=(16, 36, 31))
        ff = select_fit_font(d, foot, cw - 120, "mono", 19, 14)
        fw, _ = text_size(d, foot, ff)
        d.text((left_x + (cw - fw) / 2, top_y + ch - 68), foot, font=ff, fill=C_LIME)


def _render_metric_bars(canvas: Image.Image, beat: dict[str, Any], beat_p: float) -> None:
    bars = beat.get("bars")
    d = ImageDraw.Draw(canvas)
    cw = 1360
    left_x = (W - cw) // 2

    if bars:
        # RUNTIME-style animated horizontal comparison bars
        nb = len(bars[:4])
        slot_h = 98
        ch = 176 + nb * slot_h + 28
        top_y = max(175, (860 - ch) // 2 + 45)
        d.rounded_rectangle((left_x, top_y, left_x + cw, top_y + ch), radius=14, fill=C_FOREST, outline=C_FOREST_BORDER, width=2)
        kicker_txt = san(beat.get("kicker", "MEASURED BENCHMARK"))
        kf = select_fit_font(d, kicker_txt, cw - 88, "mono", 17, 13)
        d.text((left_x + 44, top_y + 30), kicker_txt, font=kf, fill=C_LIME)
        hf = select_fit_font(d, beat.get("heading", ""), cw - 88, "heiti", 30, 20)
        d.text((left_x + 44, top_y + 62), san(beat.get("heading", "")), font=hf, fill=C_INK_LIGHT)
        d.line((left_x + 44, top_y + 114, left_x + cw - 44, top_y + 114), fill=C_FOREST_BORDER, width=2)

        # Compact legend row
        lgf = get_font("mono", 15, "BaselineProposed")
        bx = left_x + 400
        d.rectangle((bx, top_y + 131, bx + 20, top_y + 143), fill=(116, 128, 124))
        d.text((bx + 28, top_y + 127), "Baseline", font=lgf, fill=C_INK_DIM)
        d.rectangle((bx + 150, top_y + 131, bx + 170, top_y + 143), fill=C_LIME)
        d.text((bx + 178, top_y + 127), "Proposed", font=lgf, fill=C_LIME)

        grow = ease_out(min(1.0, beat_p / 0.45))
        ry = top_y + 168
        max_bar_w = 560
        for item in bars[:4]:
            lbl = san(item["label"])
            b_val = float(item["base_ratio"])
            n_val = float(item["new_ratio"])
            val_txt = san(item["value_label"])
            lf = select_fit_font(d, lbl, 330, "heiti", 22, 16)
            d.text((left_x + 44, ry + 16), lbl, font=lf, fill=C_INK_LIGHT)

            bx = left_x + 400
            # Baseline bar (dim slate)
            d.rectangle((bx, ry + 8, bx + max_bar_w, ry + 26), fill=(36, 56, 50))
            d.rectangle((bx, ry + 8, bx + max(12, int(max_bar_w * b_val * grow)), ry + 26), fill=(116, 128, 124))
            # Proposed bar (electric lime)
            d.rectangle((bx, ry + 34, bx + max_bar_w, ry + 56), fill=(26, 48, 42))
            d.rectangle((bx, ry + 34, bx + max(12, int(max_bar_w * n_val * grow)), ry + 56), fill=C_LIME)

            vf = select_fit_font(d, val_txt, 320, "mono", 21, 15)
            d.text((bx + max_bar_w + 26, ry + 24), val_txt, font=vf, fill=C_LIME)
            ry += slot_h
    else:
        # Clean Vox / editorial spacious comparison rows (only winning column highlighted!)
        rows = beat.get("rows", [])[:4]
        n = max(1, len(rows))
        row_h = 92
        gap = 14
        ch = 110 + n * (row_h + gap)
        top_y = max(165, (860 - ch) // 2 + 45)
        d.rounded_rectangle((left_x, top_y, left_x + cw, top_y + ch), radius=12, fill=C_CARD_DARK, outline=C_CARD_BORDER, width=1)
        hf = select_fit_font(d, beat.get("heading", ""), cw - 80, "heiti", 26, 18)
        d.text((left_x + 40, top_y + 26), san(beat.get("heading", "")), font=hf, fill=C_INK_LIGHT)

        active_row = min(n - 1, int(beat_p * n))
        ry = top_y + 82
        for i, r in enumerate(rows):
            is_act = (i == active_row)
            rbg = (32, 36, 44) if is_act else (23, 25, 30)
            ob = C_AMBER if is_act else None
            d.rounded_rectangle((left_x + 28, ry, left_x + cw - 28, ry + row_h), radius=8, fill=rbg, outline=ob, width=2 if is_act else 0)
            c0 = san(r[0]) if len(r) > 0 else ""
            c1 = san(r[1]) if len(r) > 1 else ""
            c2 = san(r[2]) if len(r) > 2 else ""

            f0 = select_fit_font(d, c0, 270, "heiti", 21, 15)
            d.text((left_x + 50, ry + 32), c0, font=f0, fill=C_AMBER if is_act else C_INK_DIM)
            f1 = select_fit_font(d, c1, 410, "reg", 19, 14)
            d.text((left_x + 340, ry + 33), c1, font=f1, fill=C_INK_DIM)
            f2, lines2 = fit_wrapped_block(d, c2, 510, 2, "heiti", 21, 15)
            for li, ln in enumerate(lines2):
                d.text((left_x + 780, ry + 18 + li * 30), ln, font=f2, fill=C_LIME if is_act else C_INK_LIGHT)
            ry += row_h + gap


def _render_takeaway_clip(canvas: Image.Image, beat: dict[str, Any], beat_p: float) -> None:
    cw, ch = 1240, 480
    card = Image.new("RGB", (cw, ch), C_CREAM)
    cd = ImageDraw.Draw(card)
    tone = C_VERMILION if beat.get("warn") else C_TEAL
    cd.rectangle((0, 0, cw, 10), fill=tone)

    kicker_txt = san(beat.get("kicker", "KEY TAKEAWAYS"))
    kf = select_fit_font(cd, kicker_txt, cw - 108, "mono", 17, 13)
    cd.text((54, 34), kicker_txt, font=kf, fill=tone)
    hf = select_fit_font(cd, beat.get("heading", ""), cw - 108, "heiti", 29, 20)
    cd.text((54, 62), san(beat.get("heading", "")), font=hf, fill=C_INK_DARK)
    cd.line((54, 110, cw - 54, 110), fill=(218, 212, 198), width=2)

    bullets = beat.get("bullets", [])[:3]
    nb = max(1, len(bullets))
    shown = min(nb, 1 + int(beat_p * nb * 1.15))
    by = 138
    for i, b in enumerate(bullets):
        vis = (i < shown)
        txt_col = C_INK_DARK if vis else (210, 204, 190)
        dot_col = tone if vis else (210, 204, 190)
        cd.ellipse((58, by + 10, 72, by + 24), fill=dot_col)
        bf, blines = fit_wrapped_block(cd, san(b), cw - 145, 2, "heiti", 23, 16)
        for li, ln in enumerate(blines):
            cd.text((92, by + li * 34), ln, font=bf, fill=txt_col)
        by += 108

    _paste_tilted_card(canvas, card, W // 2, 488, angle=0.35)


BEAT_RENDERERS = {
    "paper_quote": _render_paper_quote,
    "pdf_figure": _render_pdf_figure,
    "progressive_steps": _render_progressive_steps,
    "arch_schematic": _render_arch_schematic,
    "metric_bars": _render_metric_bars,
    "takeaway_clip": _render_takeaway_clip,
}


# ---------------------------------------------------------------------------
# Quantitative Bar Extractor & Automated 16-22 Beat Planner
# ---------------------------------------------------------------------------

_UNIT_NUM_RE = re.compile(r"(?<![A-Za-z\-_=])(\d+(?:\.\d+)?)\s*(ms|s|%)(?![A-Za-z])")
_PLAIN_NUM_RE = re.compile(r"(?<![A-Za-z\-_=])(\d+(?:\.\d+)?)(?![A-Za-z0-9\-_=x×%])")


def _extract_metric_bars(rows: list[tuple[str, ...]]) -> list[dict[str, Any]] | None:
    """Try to turn table rows into clean normalized horizontal comparison bars."""
    bars = []
    for row in rows[:4]:
        if len(row) < 3:
            continue
        lbl = row[0].split("(")[0].strip()
        base_s, new_s = row[1], row[2]
        full_row = " ".join(row)
        m_mult = re.search(r"(\d+(?:\.\d+)?)\s*[x×]", full_row)

        # Case 1: Inline "before -> ... after" inside new_s (common in Ch 3 inf_card_line1/2)
        arrow_pair: tuple[float, float, str] | None = None
        if "->" in new_s or "→" in new_s:
            lhs, rhs = re.split(r"->|→", new_s, maxsplit=1)
            lu = _UNIT_NUM_RE.findall(lhs)
            ru = _UNIT_NUM_RE.findall(rhs)
            if lu and ru and (lu[-1][1] == ru[0][1] or (lu[-1][1] in ("ms", "s") and ru[0][1] in ("ms", "s"))):
                arrow_pair = (float(lu[-1][0]), float(ru[0][0]), ru[0][1])
            elif any(k in new_s for k in ("ms", "耗时", "Prefill")):
                lp = _PLAIN_NUM_RE.findall(lhs)
                rp = _PLAIN_NUM_RE.findall(rhs)
                if lp and rp:
                    arrow_pair = (float(lp[-1]), float(rp[0]), "ms" if "ms" in new_s else "")

        m_num_b = _UNIT_NUM_RE.findall(base_s)
        m_num_n = _UNIT_NUM_RE.findall(new_s)
        m_pct = re.findall(r"(\d+(?:\.\d+)?)\s*%", f"{base_s} | {new_s}")

        if arrow_pair is not None:
            bv, nv, unit = arrow_pair
            mx = max(bv, nv, 1e-6)
            mult = (bv / max(nv, 1e-6)) if bv > nv else (nv / max(bv, 1e-6))
            tag = f" ({m_mult.group(1)}×)" if m_mult else (f" ({mult:.2f}×)" if mult >= 1.1 else "")
            bars.append({
                "label": lbl,
                "base_ratio": bv / mx,
                "new_ratio": nv / mx,
                "value_label": f"{nv:g}{unit} vs {bv:g}{unit}{tag}",
            })
        elif m_num_b and m_num_n and any(u in base_s and u in new_s for u in ("ms", "s")):
            bv, unit = float(m_num_b[0][0]), m_num_b[0][1]
            nv = float(m_num_n[0][0])
            mx = max(bv, nv, 1e-6)
            mult = bv / max(nv, 1e-6)
            bars.append({
                "label": lbl,
                "base_ratio": bv / mx,
                "new_ratio": nv / mx,
                "value_label": f"{nv:g}{unit} vs {bv:g}{unit} ({mult:.2f}×)",
            })
        elif m_mult and ("省" in full_row or "小" in full_row or "KV" in lbl):
            mult = float(m_mult.group(1))
            bars.append({
                "label": lbl,
                "base_ratio": 1.0,
                "new_ratio": max(0.18, min(0.9, 1.0 / max(mult, 1.1))),
                "value_label": f"{mult:g}× smaller",
            })
        elif len(m_pct) >= 2:
            bv, nv = float(m_pct[0]), float(m_pct[-1])
            mx = max(bv, nv, 100.0)
            bars.append({
                "label": lbl,
                "base_ratio": bv / mx,
                "new_ratio": nv / mx,
                "value_label": f"{nv:.1f}% vs {bv:.1f}%",
            })
    return bars if len(bars) >= 2 else None


def _subdivide_chapter(ch: dict[str, Any], specs_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign consecutive line spans in a chapter cleanly across N beats without mid-sentence cuts."""
    n_beats = len(specs_list)
    ch_start = float(ch["start"])
    ch_dur = float(ch["duration"])
    lines = ch.get("lines") or []
    if n_beats <= 1 or len(lines) < n_beats:
        step = ch_dur / max(1, n_beats)
        out = []
        for i, b in enumerate(specs_list):
            bc = dict(b)
            bc["start"] = ch_start + i * step
            bc["end"] = ch_start + (ch_dur if i == n_beats - 1 else (i + 1) * step)
            bc["chapter_id"] = ch["id"]
            out.append(bc)
        return out

    # Partition lines evenly by count while honoring actual cue boundaries
    nl = len(lines)
    cuts = [0]
    for i in range(1, n_beats):
        cuts.append(min(nl - (n_beats - i), max(cuts[-1] + 1, round(i * nl / n_beats))))
    cuts.append(nl)

    out = []
    for i, b in enumerate(specs_list):
        bc = dict(b)
        li0, li1 = cuts[i], cuts[i + 1]
        st = 0.0 if i == 0 else float(lines[li0]["start"])
        en = ch_dur if i == n_beats - 1 else float(lines[li1 - 1]["end"])
        bc["start"] = ch_start + st
        bc["end"] = ch_start + max(st + 0.5, en)
        bc["chapter_id"] = ch["id"]
        out.append(bc)
    return out


def plan_episode_beats(
    spec: dict[str, Any],
    chapters: list[dict[str, Any]],
    pdf_figs: list[dict[str, Any]],
    arxiv_id: str | None = None,
) -> list[dict[str, Any]]:
    ep_id = spec["id"]
    fig_dir = CACHE_FIGS_DIR / ep_id
    figs = [f for f in pdf_figs if (fig_dir / f["file"]).exists()]
    fig_by_idx = {i: f for i, f in enumerate(figs)}

    def make_fig_beat(fig_meta: dict[str, Any], tape: str, cn_caption: str) -> dict[str, Any]:
        return {
            "kind": "pdf_figure",
            "tape": tape,
            "fig_path": str(fig_dir / fig_meta["file"]),
            "caption": cn_caption,
            "source_tag": f"FIG. {fig_meta['fig_num']} · P. {fig_meta['page']}",
        }

    # Legacy EP.01-EP.04 fallback (chapters-only spec without s1..s5)
    if "s1" not in spec:
        all_beats: list[dict[str, Any]] = []
        for idx, ch in enumerate(chapters):
            raw_lines = [c["text"] for c in ch.get("lines", [])]
            ch_beats = [
                {
                    "kind": "paper_quote",
                    "tape": ch.get("short", ch["title"][:12]),
                    "kicker": f"PART 0{idx + 1} · {ep_id.upper()}",
                    "quote": ch["title"],
                    "source_tag": f"arXiv:{arxiv_id}" if arxiv_id else ep_id.upper(),
                }
            ]
            if idx in fig_by_idx:
                f = fig_by_idx[idx]
                ch_beats.append(make_fig_beat(f, ch.get("short", "PAPER FIGURE"), f"原论文 Figure {f['fig_num']} 机制图解"))
            if raw_lines:
                ch_beats.append({
                    "kind": "takeaway_clip",
                    "tape": "核心要点",
                    "kicker": f"PART 0{idx + 1} · {ch.get('short', ep_id.upper())}",
                    "heading": ch["title"],
                    "bullets": raw_lines[:3],
                    "source_tag": f"CH. 0{idx + 1}",
                })
            all_beats.extend(_subdivide_chapter(ch, ch_beats))
        return all_beats

    s1, s2, s3, s4, s5 = spec["s1"], spec["s2"], spec["s3"], spec["s4"], spec["s5"]
    beats: list[dict[str, Any]] = []

    # --- Chapter 1: Problem & Overview (3-4 beats) ---
    b1: list[dict[str, Any]] = [
        {
            "kind": "paper_quote",
            "tape": "CORE INSIGHT",
            "kicker": s1.get("right_tag", "第一性原理"),
            "quote": s1.get("right_title", s1.get("left_title", "")),
            "footnote": s1["nodes"][1][1] if len(s1.get("nodes", [])) > 1 else "",
            "source_tag": f"arXiv:{arxiv_id} · OVERVIEW" if arxiv_id else "OVERVIEW",
        }
    ]
    if 0 in fig_by_idx:
        f = fig_by_idx[0]
        b1.append(make_fig_beat(f, "PAPER OVERVIEW", s1.get("left_title", f"Figure {f['fig_num']}")))
    else:
        b1.append({
            "kind": "progressive_steps",
            "tape": "演进脉络",
            "heading": s1.get("left_title", "核心逻辑链"),
            "steps": [(n[0], n[1]) for n in s1.get("nodes", [])[:4]],
            "source_tag": "ROADMAP",
        })
    b1.append({
        "kind": "progressive_steps",
        "tape": "问题与破局",
        "heading": s1.get("new_title", "核心升级要点"),
        "steps": [(pt, "") for pt in s1.get("new_points", [])[:3]],
        "source_tag": s1.get("old_title", "UPGRADE"),
    })
    beats.extend(_subdivide_chapter(chapters[0], b1))

    # --- Chapter 2: Architecture & Mechanism (4 beats) ---
    b2: list[dict[str, Any]] = [
        {
            "kind": "arch_schematic",
            "tape": "ARCHITECTURE",
            "heading": s2.get("left_title", "核心架构流"),
            "nodes": [
                {"label": s2.get("input_title", "Prelude"), "sub": "Input"},
                {"label": s2.get("inject_title", "Injection"), "sub": "Inject", "highlight": True},
                {"label": s2.get("core_title", "Recurrent Core"), "sub": s2.get("loop_badge", "×R"), "highlight": True},
                {"label": s2.get("output_title", "Coda"), "sub": "Output"},
            ],
            "footnote": s2.get("bottom_formula", ""),
            "source_tag": "TOPOLOGY",
        }
    ]
    if 1 in fig_by_idx:
        f = fig_by_idx[1]
        b2.append(make_fig_beat(f, "MECHANISM EVIDENCE", s2.get("right_title", f"Figure {f['fig_num']}")))
    b2.append({
        "kind": "progressive_steps",
        "tape": "核心拆解",
        "heading": s2.get("right_title", "关键机制"),
        "steps": [(c[0], c[2]) for c in s2.get("cards", [])[:3]],
        "source_tag": s2.get("right_tag", "MECHANISM")[:36],
    })
    if s2.get("bottom_formula"):
        b2.append({
            "kind": "paper_quote",
            "tape": "KEY FORMULA",
            "kicker": "核心数学直觉",
            "quote": s2["bottom_formula"],
            "source_tag": "EQUATION",
        })
    beats.extend(_subdivide_chapter(chapters[1], b2))

    # --- Chapter 3: Training / Inference / Systems (3-4 beats) ---
    b3: list[dict[str, Any]] = []
    if 2 in fig_by_idx:
        f = fig_by_idx[2]
        b3.append(make_fig_beat(f, "TRAJECTORY & ENDPOINT", s3.get("right_title", f"Figure {f['fig_num']}")))
    b3.append({
        "kind": "progressive_steps",
        "tape": "训练与推理实证",
        "heading": s3.get("left_title", "关键实验结论"),
        "steps": [(st[0], st[1]) for st in s3.get("train_steps", [])[:3]],
        "source_tag": s3.get("left_tag", "EXPERIMENTS")[:36],
    })
    pit = [ln.lstrip("- ").strip() for ln in s3.get("pitfall_lines", []) if ln.strip()]
    if pit:
        b3.append({
            "kind": "takeaway_clip",
            "tape": "DIAGNOSIS",
            "kicker": "DEEP ANALYSIS",
            "heading": s3.get("pitfall_title", "机理剖析"),
            "bullets": pit[:3],
            "source_tag": "DIAGNOSTICS",
        })
    inf_rows = []
    if s3.get("inf_card_line1"):
        inf_rows.append(("Prefill / 延迟", s3.get("no_sub", "Baseline"), s3["inf_card_line1"]))
    if s3.get("inf_card_line2"):
        inf_rows.append(("RL / 系统效率", s3.get("diamond_cond", "Full BPTT"), s3["inf_card_line2"]))
    if inf_rows:
        bars = _extract_metric_bars(inf_rows)
        b3.append({
            "kind": "metric_bars",
            "tape": "EFFICIENCY GAINS",
            "kicker": s3.get("inf_card_title", "SYSTEMS BENCHMARK"),
            "heading": s3.get("right_title", "推理与训练加速实测"),
            "bars": bars,
            "rows": inf_rows,
            "source_tag": s3.get("right_tag", "SYSTEMS")[:36],
        })
    beats.extend(_subdivide_chapter(chapters[2], b3))

    # --- Chapter 4: Benchmarks & Honest Limitations (3-4 beats) ---
    b4: list[dict[str, Any]] = []
    if 3 in fig_by_idx:
        f = fig_by_idx[3]
        b4.append(make_fig_beat(f, "EMPIRICAL RESULTS", s4.get("left_title", f"Figure {f['fig_num']}")))
    bars4 = _extract_metric_bars(s4.get("rows", []))
    b4.append({
        "kind": "metric_bars",
        "tape": "BENCHMARK",
        "kicker": s4.get("left_tag", "COMPARISON TABLE")[:40],
        "heading": s4.get("left_title", "核心实验对照"),
        "bars": bars4,
        "rows": s4.get("rows", [])[:4],
        "source_tag": s4.get("left_tag", "TABLE")[:36],
    })
    if s4.get("ablations"):
        b4.append({
            "kind": "progressive_steps",
            "tape": "ABLATIONS",
            "heading": s4.get("right_title", "关键消融发现"),
            "steps": [(a[0], a[1]) for a in s4["ablations"][:3]],
            "source_tag": "ABLATION STUDY",
        })
    if s4.get("lim_lines"):
        b4.append({
            "kind": "takeaway_clip",
            "tape": "LIMITATIONS",
            "kicker": "HONEST BOUNDARIES",
            "heading": s4.get("lim_title", "客观边界与现存局限"),
            "bullets": s4["lim_lines"][:3],
            "warn": True,
            "source_tag": "LIMITATIONS",
        })
    beats.extend(_subdivide_chapter(chapters[3], b4))

    # --- Chapter 5: Synthesis & Takeaway (2 beats) ---
    b5: list[dict[str, Any]] = [
        {
            "kind": "metric_bars",
            "tape": "TAKEAWAY MATRIX",
            "kicker": "SUMMARY",
            "heading": s5.get("banner_title", "全景收束"),
            "bars": None,
            "rows": [(r[0], r[1], r[3] if len(r) > 3 else r[-1]) for r in s5.get("rows", [])[:4]],
            "source_tag": s5.get("banner_sub", "SUMMARY")[:36],
        },
        {
            "kind": "paper_quote",
            "tape": "FINAL TAKEAWAY",
            "kicker": s5.get("footer_title", "本集核心总结"),
            "quote": s5.get("banner_title", ""),
            "footnote": s5.get("footer_sub", ""),
            "source_tag": f"END · {ep_id.upper()}",
        },
    ]
    beats.extend(_subdivide_chapter(chapters[4], b5))
    return beats


# ---------------------------------------------------------------------------
# Parallel Frame Renderer + FFmpeg Pipeline
# ---------------------------------------------------------------------------

def _render_single_frame(
    f_idx: int,
    beats: list[dict[str, Any]],
    chapters: list[dict[str, Any]],
    total_dur: float,
    ep_badge: str,
    base_cache: OrderedDict[Any, Image.Image],
    last_frame: list[Any],
    cache_limit: int = 16,
) -> bytes:
    assert _BG_DESK is not None
    n_beats = len(beats)
    gt = min(total_dur - 1e-4, f_idx / FPS)

    ch = chapters[-1]
    for cand in chapters:
        if gt >= cand["start"] - 1e-6:
            ch = cand
    local_t = max(0.0, gt - ch["start"])

    b_idx = n_beats - 1
    for i, b in enumerate(beats):
        if gt < b["end"] - 1e-6 or i == n_beats - 1:
            b_idx = i
            break
    beat = beats[b_idx]
    b_dur = max(0.2, beat["end"] - beat["start"])
    beat_p = max(0.0, min(1.0, (gt - beat["start"]) / b_dur))

    # Quantize motion ONLY where needed so cache hit rate stays ~90%+
    kind = beat["kind"]
    if kind == "paper_quote":
        q_p = 1.0 if beat_p >= 0.56 else round(beat_p * 18) / 18.0
    elif kind == "pdf_figure":
        q_p = round(beat_p * 12) / 12.0
    elif kind == "metric_bars" and beat.get("bars"):
        q_p = 1.0 if beat_p >= 0.46 else round(beat_p * 18) / 18.0
    elif kind == "progressive_steps":
        q_p = (min(len(beat.get("steps", [])) - 1, int(beat_p * max(1, len(beat.get("steps", []))))) + 0.1) / max(1, len(beat.get("steps", [])))
    elif kind == "takeaway_clip":
        nb = max(1, len(beat.get("bullets", [])))
        q_p = round(beat_p * nb * 1.15, 2)
    elif kind == "arch_schematic":
        nn = max(1, len(beat.get("nodes", [])))
        q_p = (int(beat_p * nn) % nn + 0.1) / nn
    else:
        nb = max(1, len(beat.get("rows", [])))
        q_p = (min(nb - 1, int(beat_p * nb)) + 0.1) / nb

    bt = gt - beat["start"]
    fade_step = int(bt / 0.044) if (b_idx > 0 and bt < 0.22) else -1
    prog = max(0.0, min(1.0, gt / max(0.1, total_dur)))
    prog_px = (int(W * prog) // 8) * 8

    tmp_draw = ImageDraw.Draw(_BG_DESK)
    sub_state = _compute_subtitle_state(tmp_draw, local_t, ch["lines"])
    cue_idx, _, _, _, lit_chars = sub_state

    frame_key = (ch["id"], b_idx, q_p, fade_step, prog_px, cue_idx, lit_chars)
    if last_frame[0] == frame_key and last_frame[1] is not None:
        return last_frame[1]

    ckey = (b_idx, q_p)
    scene_img = base_cache.get(ckey)
    if scene_img is None:
        scene_img = _BG_DESK.copy()
        BEAT_RENDERERS[kind](scene_img, beat, q_p)
        if len(base_cache) >= cache_limit:
            base_cache.popitem(last=False)
        base_cache[ckey] = scene_img
    else:
        base_cache.move_to_end(ckey)

    img = scene_img.copy()
    if fade_step >= 0:
        img = Image.blend(_BG_DESK, img, ease_out(min(1.0, (fade_step + 0.5) * 0.044 / 0.22)))

    draw = ImageDraw.Draw(img)
    _draw_chrome_and_subtitle(img, draw, ep_badge, beat, prog_px, sub_state, b_idx, n_beats)
    raw = img.tobytes()
    last_frame[0] = frame_key
    last_frame[1] = raw
    return raw


def _render_batch_v2(args):
    frame_indices, beats, chapters, total_dur, ep_badge, qc_targets = args
    base_cache: OrderedDict[Any, Image.Image] = OrderedDict()
    last_frame: list[Any] = [None, None]
    results: list[bytes] = []
    qc_outputs: list[tuple[int, bytes]] = []

    for f_idx in frame_indices:
        raw = _render_single_frame(f_idx, beats, chapters, total_dur, ep_badge, base_cache, last_frame, cache_limit=8)
        results.append(raw)
        if f_idx in qc_targets:
            qc_outputs.append((qc_targets[f_idx], raw))
    return results, qc_outputs


def rebuild_master_from_existing(chapters_json_path: Path):
    data = json.loads(chapters_json_path.read_text(encoding="utf-8"))
    chapters = data["chapters"]
    tmp_dir = Path(tempfile.mkdtemp(prefix="loop_v2_audio_"))
    try:
        silence_wav = tmp_dir / "silence_gap.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={AUDIO_SR}:cl=mono", "-t", str(PAUSE_BETWEEN_SCENES), str(silence_wav)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        full_inputs = []
        for idx, ch in enumerate(chapters):
            mp3_path = BASE_DIR / ch["audioFile"].lstrip("./")
            wav_path = tmp_dir / f"seg_{ch['id']}.wav"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", str(AUDIO_SR), "-ac", "1", str(wav_path)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            full_inputs.append(wav_path)
            if idx < len(chapters) - 1:
                full_inputs.append(silence_wav)
        concat_txt = tmp_dir / "full_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in full_inputs) + "\n")
        master_wav = tmp_dir / "master_audio.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "pcm_s16le", str(master_wav)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        total_dur = float(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(master_wav)],
                text=True,
            ).strip()
        )
        return chapters, master_wav, total_dur, tmp_dir
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def build_episode_v2(
    spec: dict[str, Any],
    chapters_filename: str,
    mp4_filename: str,
    arxiv_id: str | None = None,
    workers: int = 8,
    qc_dir: Path | None = None,
) -> dict[str, Any]:
    ep_id = spec["id"]
    chapters_path = MEDIA_DIR / chapters_filename
    chapters, master_wav, total_dur, tmp_dir = rebuild_master_from_existing(chapters_path)

    manifest_p = CACHE_FIGS_DIR / ep_id / "manifest.json"
    pdf_figs = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else []
    beats = plan_episode_beats(spec, chapters, pdf_figs, arxiv_id=arxiv_id)

    ep_badge = f"{ep_id.upper()} · arXiv:{arxiv_id}" if arxiv_id else ep_id.upper()
    out_mp4 = MEDIA_DIR / mp4_filename
    tmp_mp4 = out_mp4.with_suffix(".v2tmp.mp4")

    # Pick 6 distinct representative frames if qc_dir is requested
    qc_targets: dict[int, int] = {}
    if qc_dir is not None:
        qc_dir.mkdir(parents=True, exist_ok=True)
        seen_kinds: set[str] = set()
        for bi, b in enumerate(beats):
            k = b["kind"]
            if k not in seen_kinds:
                seen_kinds.add(k)
                t_sample = b["start"] + 0.58 * (b["end"] - b["start"])
                qc_targets[min(int(total_dur * FPS) - 1, int(t_sample * FPS))] = len(seen_kinds)

    try:
        ff_threads = ["-threads", "2"] if workers <= 1 else []
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(master_wav),
            "-c:v", "libx264", "-preset", "fast", "-tune", "stillimage", "-crf", "27", "-maxrate", "380k", "-bufsize", "760k", *ff_threads, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", str(AUDIO_SR), "-ac", "1", "-b:a", "64k", "-movflags", "+faststart", "-shortest", str(tmp_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        total_frames = int(math.ceil(total_dur * FPS))
        if workers <= 1:
            # Zero-IPC in-process fast path (ideal when running N episodes concurrently)
            _init_worker()
            base_cache: OrderedDict[Any, Image.Image] = OrderedDict()
            last_frame: list[Any] = [None, None]
            for f_idx in range(total_frames):
                raw = _render_single_frame(f_idx, beats, chapters, total_dur, ep_badge, base_cache, last_frame, cache_limit=16)
                proc.stdin.write(raw)
                if qc_dir is not None and f_idx in qc_targets:
                    Image.frombytes("RGB", (W, H), raw).save(qc_dir / f"{ep_id}_v2_qc_{qc_targets[f_idx]:02d}.png")
        else:
            batch_size = 120
            batches = [
                (list(range(start, min(total_frames, start + batch_size))), beats, chapters, total_dur, ep_badge, qc_targets)
                for start in range(0, total_frames, batch_size)
            ]
            workers = max(1, min(workers, os.cpu_count() or 8))
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
                for frames_raw, qc_list in pool.map(_render_batch_v2, batches):
                    for raw in frames_raw:
                        proc.stdin.write(raw)
                    if qc_dir is not None:
                        for q_num, qc_raw in qc_list:
                            Image.frombytes("RGB", (W, H), qc_raw).save(qc_dir / f"{ep_id}_v2_qc_{q_num:02d}.png")

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
        ret = proc.wait()
        if ret != 0:
            tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_out}")
        tmp_mp4.replace(out_mp4)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "ep": ep_id,
        "mp4": str(out_mp4),
        "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        "duration": round(total_dur, 2),
        "beats": len(beats),
        "pdf_figs_used": len([b for b in beats if b["kind"] == "pdf_figure"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render one LoopModel episode under Video Standard v2.")
    parser.add_argument("ep", nargs="?", default="ep15", help="Episode ID, e.g. ep15")
    parser.add_argument("--workers", type=int, default=8, help="Frame worker count (1 = zero-IPC fast path)")
    parser.add_argument("--qc-dir", default=None, help="Optional directory to save sample QC keyframes")
    args = parser.parse_args()

    target = args.ep
    sys.path.insert(0, str(SCRIPTS_DIR))
    import sync_course_to_html as sch

    spec_map: dict[str, dict[str, Any]] = {}
    for lst in sch.ALL_SPEC_LISTS:
        for sp in lst:
            spec_map[sp["id"]] = sp

    res = sch._make_catalog()
    cat = res[0] if isinstance(res, tuple) else res
    row = next(r for r in cat if r[0] == target)
    _, _, _, _, ch_fn, mp4_fn, desc = row
    m = re.search(r"(\d{4}\.\d{4,5})", desc)
    aid = m.group(1) if m else None
    sp = spec_map.get(target, {"id": target})
    qc = Path(args.qc_dir) if args.qc_dir else None
    summary = build_episode_v2(sp, ch_fn, mp4_fn, arxiv_id=aid, workers=args.workers, qc_dir=qc)
    print(json.dumps(summary, ensure_ascii=False))
