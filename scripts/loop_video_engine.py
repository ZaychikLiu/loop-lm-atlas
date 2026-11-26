#!/usr/bin/env python3
"""
Unified 1080p Paper-Walkthrough Explainer Video Engine for Loop Model Atlas (EP.05 - EP.82).

Features:
- Night Mode design matching LoopModel/index.html
- Native Unicode glyph preservation where supported by macOS STHeiti / Hiragino; fallback only for missing glyphs
- Token-aware + CJK kinsoku text wrapping and adaptive fit/wrap helpers (no mid-word splits, zero border clipping)
- Dynamic S4 ablation card heights (no dead void), expanded S3 diamond, smooth ease_out micro-animations & crossfades
- edge-tts WordBoundary clause-level subtitles + TTS spoken-text normalizer + silence trimming + 2-pass -16 LUFS loudnorm
- Compact 24kHz 64k MP3 / AAC + libx264 stillimage crf 22 MP4 with +faststart
- Zero silent say-fallback (fails loudly with exponential retries unless explicitly allowed) & full tmp_dir cleanup
"""

from array import array
import asyncio
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
MEDIA_DIR = BASE_DIR / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
FPS = 24
AUDIO_SR = 24000
PAUSE_BETWEEN_SCENES = 0.45
INTRA_LINE_GAP = 0.14

# Night Mode palette
C_BG = (14, 16, 21)          # #0E1015
C_SURFACE = (22, 25, 34)     # #161922
C_MUTED_BG = (31, 36, 48)    # #1F2430
C_BORDER = (40, 46, 61)      # #282E3D
C_INK = (241, 239, 234)      # #F1EFEA
C_INK_SEC = (184, 180, 172)  # #B8B4AC
C_INK_MUTED = (132, 128, 122)
C_ACCENT = (240, 123, 86)    # #F07B56
C_ACCENT_SOFT = (66, 39, 34)
C_BLUE = (99, 179, 237)      # #63B3ED
C_BLUE_SOFT = (28, 49, 68)
C_GREEN = (72, 187, 120)     # #48BB78
C_GREEN_SOFT = (24, 52, 41)
C_WARN = (246, 173, 85)      # #F6AD55
C_RED = (245, 101, 101)      # #F56565
C_RED_SOFT = (62, 29, 34)

COLOR_MAP = {
    "accent": (C_ACCENT, C_ACCENT_SOFT),
    "blue": (C_BLUE, C_BLUE_SOFT),
    "green": (C_GREEN, C_GREEN_SOFT),
    "warn": (C_WARN, C_MUTED_BG),
    "red": (C_RED, C_RED_SOFT),
    "muted": (C_INK_SEC, C_MUTED_BG),
}

BOLD_FONT_PATH = "/System/Library/Fonts/STHeiti Medium.ttc"
REG_FONT_PATH = "/System/Library/Fonts/Hiragino Sans GB.ttc"

# Worker-local fonts
FONT_TITLE = None
FONT_H2 = None
FONT_H3 = None
FONT_BODY = None
FONT_SMALL = None
FONT_TINY = None
FONT_MONO = None
FONT_SUB = None
_BOLD_FONT_IDS = set()


def san(text: str) -> str:
    """Replace ONLY glyphs missing from macOS STHeiti Medium / Hiragino Sans GB."""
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
    }
    out = text
    for k, v in rep.items():
        if k in out:
            out = out.replace(k, v)
    return out


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            BOLD_FONT_PATH,
            REG_FONT_PATH,
            "/Library/Fonts/Arial Unicode.ttf",
        ]
        if bold
        else [
            REG_FONT_PATH,
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size, index=0)
            except Exception:
                pass
    return ImageFont.load_default()


def _init_worker():
    global FONT_TITLE, FONT_H2, FONT_H3, FONT_BODY, FONT_SMALL, FONT_TINY, FONT_MONO, FONT_SUB, _BOLD_FONT_IDS
    FONT_TITLE = _load_font(33, bold=True)
    FONT_H2 = _load_font(26, bold=True)
    FONT_H3 = _load_font(21, bold=True)
    FONT_BODY = _load_font(19, bold=False)
    FONT_SMALL = _load_font(17, bold=False)
    FONT_TINY = _load_font(15, bold=False)
    FONT_MONO = _load_font(17, bold=True)
    FONT_SUB = _load_font(27, bold=False)
    _BOLD_FONT_IDS = {id(FONT_TITLE), id(FONT_H2), id(FONT_H3), id(FONT_MONO)}


def _ensure_fonts():
    if FONT_TITLE is None:
        _init_worker()


def ease_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


_TEXT_SIZE_CACHE = {}
_WRAP_CACHE = {}
_FIT_FONT_SELECT_CACHE = {}
_FIT_CACHE = {}

_NO_START_CHARS = set("。，、；：！？）》」』】.,;:!?)%］｝")
_NO_END_CHARS = set("（《「『【([［｛")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[./:\-+^'][A-Za-z0-9_]+)*%?|\s+|.")


def text_size(draw: ImageDraw.ImageDraw, text: str, font):
    _ensure_fonts()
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


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font, fill):
    text = san(text)
    w, h = text_size(draw, text, font)
    draw.text((cx - w / 2, cy - h / 2 - 2), text, font=font, fill=fill)


def _get_fit_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    f = _FIT_CACHE.get(key)
    if f is None:
        f = _load_font(size, bold=bold)
        _FIT_CACHE[key] = f
    return f


def select_fit_font(draw: ImageDraw.ImageDraw, text: str, max_w: int, pref_font, min_size: int = 10):
    _ensure_fonts()
    text = san(text)
    ckey = (text, id(pref_font), max_w, min_size)
    f = _FIT_FONT_SELECT_CACHE.get(ckey)
    if f is not None:
        return f
    is_bold = id(pref_font) in _BOLD_FONT_IDS
    pref_sz = getattr(pref_font, "size", 21)
    cands = [pref_font]
    for sz in (30, 27, 24, 21, 19, 17, 15, 14, 13, 12, 11, 10):
        if sz < pref_sz and sz >= min_size:
            cands.append(_get_fit_font(sz, bold=(is_bold and sz >= 14)))
    best = cands[-1]
    for cand in cands:
        w, _ = text_size(draw, text, cand)
        best = cand
        if w <= max_w:
            break
    if len(_FIT_FONT_SELECT_CACHE) >= 8192:
        _FIT_FONT_SELECT_CACHE.clear()
    _FIT_FONT_SELECT_CACHE[ckey] = best
    return best


def draw_fit_text(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, max_w: int, pref_font, fill, centered: bool = False, cy: float = None):
    """Draw single-line text, stepping down font size dynamically (preserving bold headings) if wider than max_w."""
    text = san(text)
    f = select_fit_font(draw, text, max_w, pref_font, min_size=10)
    if centered:
        draw_centered_text(draw, x, cy if cy is not None else y, text, f, fill)
    else:
        draw.text((x, y), text, font=f, fill=fill)


def draw_fit_or_wrap(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, max_w: int, max_h: int, pref_font, fill, min_fit_size: int = 13):
    """Try single-line fit down to min_fit_size; if still too wide, wrap into up to 2 centered compact lines."""
    _ensure_fonts()
    text = san(text)
    f = select_fit_font(draw, text, max_w, pref_font, min_size=min_fit_size)
    w, _ = text_size(draw, text, f)
    if w <= max_w:
        draw_centered_text(draw, cx, cy, text, f, fill)
        return
    is_bold = id(pref_font) in _BOLD_FONT_IDS
    for sz in (min_fit_size, 12, 11):
        wf = _get_fit_font(sz, bold=(is_bold and sz >= 14))
        lines = wrap_text_by_width(draw, text, wf, max_w)
        if len(lines) <= 2 or sz == 11:
            lines = lines[:2]
            lh = min(max_h // max(1, len(lines)), sz + 5)
            if len(lines) == 1:
                draw_centered_text(draw, cx, cy, lines[0], wf, fill)
            else:
                top_cy = cy - lh * 0.5
                for li, ln in enumerate(lines):
                    draw_centered_text(draw, cx, top_cy + li * lh, ln, wf, fill)
            return


def _wrap_para_tokens(draw: ImageDraw.ImageDraw, para: str, font, max_w: int) -> list[str]:
    if not para:
        return []
    tokens = _TOKEN_RE.findall(para)
    # Break single overlong tokens (> max_w) into char pieces first
    norm_tokens: list[str] = []
    for tok in tokens:
        tw, _ = text_size(draw, tok, font)
        if tw <= max_w or len(tok) <= 1:
            norm_tokens.append(tok)
        else:
            buf = ""
            for ch in tok:
                bw, _ = text_size(draw, buf + ch, font)
                if bw > max_w and buf:
                    norm_tokens.append(buf)
                    buf = ch
                else:
                    buf += ch
            if buf:
                norm_tokens.append(buf)

    lines: list[str] = []
    cur_tokens: list[str] = []
    cur_str = ""

    for tok in norm_tokens:
        if not cur_tokens and tok.isspace():
            continue
        cand_str = cur_str + tok
        cw, _ = text_size(draw, cand_str, font)
        if cw <= max_w or not cur_tokens:
            cur_tokens.append(tok)
            cur_str = cand_str
            continue

        # Handle line-start kinsoku: pull punctuation onto same line if tiny overhang, or pull prev token down
        is_no_start = len(tok) == 1 and tok in _NO_START_CHARS
        if is_no_start and cw <= max_w + 14:
            cur_tokens.append(tok)
            cur_str = cand_str
            continue

        carried: list[str] = []
        if is_no_start and len(cur_tokens) >= 2:
            # Pull last non-space token onto next line with punctuation
            while cur_tokens and cur_tokens[-1].isspace():
                cur_tokens.pop()
            if len(cur_tokens) >= 1:
                carried.append(cur_tokens.pop())
        else:
            # Handle line-end kinsoku: never dangle opening bracket at line end
            while cur_tokens and cur_tokens[-1] in _NO_END_CHARS and len(cur_tokens) >= 1:
                carried.insert(0, cur_tokens.pop())

        line_out = "".join(cur_tokens).rstrip()
        if line_out:
            lines.append(line_out)

        new_toks = carried + ([tok] if not tok.isspace() else [])
        cur_tokens = [t for t in new_toks if not (not t or (t.isspace() and t == new_toks[0]))]
        cur_str = "".join(cur_tokens)

    tail = "".join(cur_tokens).strip()
    if tail:
        lines.append(tail)
    return lines or [para]


def wrap_text_by_width(draw: ImageDraw.ImageDraw, text: str, font, max_w: int):
    _ensure_fonts()
    text = san(text)
    ckey = (text, id(font), max_w)
    cached = _WRAP_CACHE.get(ckey)
    if cached is not None:
        return list(cached)
    if "\n" in text:
        out: list[str] = []
        for para in text.split("\n"):
            if para.strip():
                out.extend(_wrap_para_tokens(draw, para, font, max_w))
        lines = out or [""]
    else:
        lines = _wrap_para_tokens(draw, text, font, max_w)
    if len(_WRAP_CACHE) >= 8192:
        _WRAP_CACHE.clear()
    _WRAP_CACHE[ckey] = tuple(lines)
    return lines


def draw_wrapped_block(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, font, fill, max_w: int, line_h: int = 28, max_lines: int = 3):
    _ensure_fonts()
    lines = wrap_text_by_width(draw, text, font, max_w)
    if len(lines) > max_lines:
        lines = wrap_text_by_width(draw, text, FONT_TINY, max_w)
        font = FONT_TINY
        line_h = min(line_h, 23)
    if len(lines) > max_lines:
        f13 = _get_fit_font(13, bold=False)
        lines = wrap_text_by_width(draw, text, f13, max_w)
        font = f13
        line_h = min(line_h, 19)
    for idx, ln in enumerate(lines[:max_lines]):
        draw.text((x, y + idx * line_h), ln, font=font, fill=fill)


def draw_auto_pill(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, font, fill, outline, text_col, pad_x: int = 20, h: int = 40, align: str = "left", max_w: int = 900):
    _ensure_fonts()
    text = san(text)
    f = select_fit_font(draw, text, max(60, max_w - pad_x * 2), font, min_size=12)
    tw, _ = text_size(draw, text, f)
    pw = tw + pad_x * 2
    x1 = x - pw if align == "right" else (x - pw / 2 if align == "center" else x)
    x2 = x1 + pw
    draw.rounded_rectangle([x1, y, x2, y + h], radius=min(14, h // 2), fill=fill, outline=outline, width=1)
    draw_centered_text(draw, (x1 + x2) / 2, y + h / 2, text, f, text_col)
    return x1, x2


def draw_arrow(draw: ImageDraw.ImageDraw, x1: float, y1: float, x2: float, y2: float, color, width: int = 3):
    draw.line([(x1, y1), (x2, y2)], fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    head = 12
    p1 = (x2 - head * math.cos(ang - 0.45), y2 - head * math.sin(ang - 0.45))
    p2 = (x2 - head * math.cos(ang + 0.45), y2 - head * math.sin(ang + 0.45))
    draw.polygon([(x2, y2), p1, p2], fill=color)


def fit_subtitle_lines(draw: ImageDraw.ImageDraw, subtitle: str, max_w: int = W - 292):
    """Fit subtitle cleanly into <= 2 lines (or 3 compact lines at 20px), never dropping characters."""
    _ensure_fonts()
    subtitle = san(subtitle)
    for sz, font_cand in ((27, FONT_SUB), (24, _get_fit_font(24, False)), (21, _get_fit_font(21, False))):
        wrapped = wrap_text_by_width(draw, subtitle, font_cand, max_w)
        if len(wrapped) <= 2:
            return font_cand, wrapped
    f20 = _get_fit_font(20, False)
    return f20, wrap_text_by_width(draw, subtitle, f20, max_w)[:3]


def draw_chrome_static(draw: ImageDraw.ImageDraw, ep_badge: str, ch: dict, subtitle: str):
    _ensure_fonts()
    draw.rounded_rectangle([72, 32, 192, 82], radius=25, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 132, 57, ch["badge"], FONT_MONO, C_ACCENT)

    badge_x1, _ = draw_auto_pill(draw, W - 72, 34, ep_badge, FONT_SMALL, C_MUTED_BG, C_BORDER, C_INK_SEC, pad_x=18, h=46, align="right")
    title_max_w = int(badge_x1 - 240)
    draw_fit_text(draw, 216, 40, ch["title"], title_max_w, FONT_TITLE, C_INK)

    # Top progress bar background track
    draw.rounded_rectangle([72, 98, W - 72, 105], radius=4, fill=C_MUTED_BG)

    # Bottom Subtitle Pill
    draw.rounded_rectangle([126, 928, W - 126, 1044], radius=18, fill=C_SURFACE, outline=C_BORDER, width=2)
    if subtitle:
        sub_font, wrapped = fit_subtitle_lines(draw, subtitle, W - 292)
        if len(wrapped) == 1:
            draw_centered_text(draw, W / 2, 986, wrapped[0], sub_font, C_INK)
        elif len(wrapped) == 2:
            draw_centered_text(draw, W / 2, 964, wrapped[0], sub_font, C_INK)
            draw_centered_text(draw, W / 2, 1008, wrapped[1], sub_font, C_INK)
        else:
            for li, ln in enumerate(wrapped[:3]):
                draw_centered_text(draw, W / 2, 950 + li * 35, ln, sub_font, C_INK)


def draw_chrome_progress(draw: ImageDraw.ImageDraw, global_t: float, total_dur: float):
    pw = int((W - 144) * max(0.01, min(1.0, global_t / total_dur)))
    draw.rounded_rectangle([72, 98, 72 + pw, 105], radius=4, fill=C_ACCENT)


def draw_chrome(draw: ImageDraw.ImageDraw, ep_badge: str, ch: dict, global_t: float, total_dur: float, subtitle: str):
    draw_chrome_static(draw, ep_badge, ch, subtitle)
    draw_chrome_progress(draw, global_t, total_dur)


# ========================
# 5 Data-Driven Scene Renderers
# ========================
def render_s1_bridge(draw: ImageDraw.ImageDraw, p: float, spec: dict):
    _ensure_fonts()
    s = spec["s1"]
    draw.rounded_rectangle([96, 138, 956, 888], radius=20, fill=C_SURFACE, outline=C_BORDER, width=2)
    draw_fit_text(draw, 130, 166, s["left_title"], 790, FONT_H2, C_INK)

    nodes = s["nodes"]
    for i, (nt, nd, ckey) in enumerate(nodes):
        col, bg = COLOR_MAP.get(ckey, (C_BLUE, C_BLUE_SOFT))
        y1 = 224 + i * 162
        y2 = y1 + 124
        vis = p >= i * 0.16
        is_last = i == len(nodes) - 1
        draw.rounded_rectangle(
            [130, y1, 922, y2],
            radius=16,
            fill=bg if (vis and is_last) else C_MUTED_BG,
            outline=col if vis else C_BORDER,
            width=3 if (vis and is_last) else 2,
        )
        draw_fit_text(draw, 154, y1 + 18, nt, 740, FONT_H3, col if vis else C_INK_MUTED)
        draw_wrapped_block(draw, 154, y1 + 54, nd, FONT_BODY, C_INK if vis else C_INK_MUTED, 740, line_h=28, max_lines=2)
        if i < len(nodes) - 1:
            draw_arrow(draw, 526, y2 + 4, 526, y2 + 34, col if vis else C_BORDER, width=3)

    draw.rounded_rectangle([986, 138, 1824, 888], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_auto_pill(draw, 1020, 168, s["right_tag"], FONT_H3, C_ACCENT_SOFT, C_ACCENT, C_ACCENT, max_w=770)
    draw_fit_text(draw, 1020, 226, s["right_title"], 770, FONT_H2, C_INK)

    draw.rounded_rectangle([1020, 286, 1790, 504], radius=16, fill=C_RED_SOFT, outline=C_RED, width=2)
    draw_fit_text(draw, 1044, 304, s["old_title"], 720, FONT_H3, C_RED)
    for li, ln in enumerate(s["old_points"][:3]):
        draw_fit_text(draw, 1044, 348 + li * 44, f"- {ln}", 720, FONT_BODY, C_INK)

    draw.rounded_rectangle([1020, 528, 1790, 854], radius=16, fill=C_GREEN_SOFT, outline=C_GREEN, width=3)
    draw_fit_text(draw, 1044, 548, s["new_title"], 720, FONT_H3, C_GREEN)
    for li, ln in enumerate(s["new_points"][:3]):
        draw_fit_text(draw, 1044, 594 + li * 44, f"+ {ln}", 720, FONT_BODY, C_INK)

    pills = s["pills"]
    pw = int((720 - 16 * (len(pills) - 1)) / max(1, len(pills)))
    for pi, (ptxt, pck) in enumerate(pills[:3]):
        pcol, _ = COLOR_MAP.get(pck, (C_BLUE, C_BLUE_SOFT))
        px1 = 1044 + pi * (pw + 16)
        draw.rounded_rectangle([px1, 766, px1 + pw, 826], radius=12, fill=C_SURFACE, outline=pcol, width=2)
        draw_fit_text(draw, px1 + pw / 2, 796, ptxt, pw - 16, FONT_MONO, pcol, centered=True, cy=796)


def render_s2_base(draw: ImageDraw.ImageDraw, act_i: int, spec: dict):
    _ensure_fonts()
    s = spec["s2"]
    draw.rounded_rectangle([96, 138, 1146, 888], radius=22, fill=C_SURFACE, outline=C_BORDER, width=2)
    draw_fit_text(draw, 130, 162, s["left_title"], 980, FONT_H2, C_INK)

    # Left Input Box & Inject Box
    draw.rounded_rectangle([128, 690, 410, 792], radius=14, fill=C_BLUE_SOFT, outline=C_BLUE, width=2)
    draw_fit_text(draw, 269, 716, s["input_title"], 256, FONT_H3, C_BLUE, centered=True, cy=716)
    draw_fit_or_wrap(draw, 269, 758, s["input_sub"], 256, 44, FONT_SMALL, C_INK, min_fit_size=13)

    draw.rounded_rectangle([128, 456, 410, 586], radius=14, fill=C_MUTED_BG, outline=C_WARN, width=2)
    draw_fit_text(draw, 269, 492, s["inject_title"], 256, FONT_H3, C_WARN, centered=True, cy=492)
    draw_fit_or_wrap(draw, 269, 540, s["inject_sub"], 256, 48, FONT_SMALL, C_INK_SEC, min_fit_size=13)

    draw.line([(269, 690), (269, 588)], fill=C_BLUE, width=3)
    draw_arrow(draw, 412, 521, 466, 521, C_WARN, width=3)

    # Center Recurrent Core Container
    draw.rounded_rectangle([468, 224, 1004, 720], radius=18, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=3)
    draw_fit_text(draw, 736, 252, s["core_title"], 500, FONT_H3, C_ACCENT, centered=True, cy=252)

    blocks = s["core_blocks"]
    n_b = len(blocks)
    top_y = 286
    bh = int((700 - top_y - (n_b - 1) * 18) / n_b)
    for bi, (bt, bd, bck) in enumerate(blocks):
        bcol, bbg = COLOR_MAP.get(bck, (C_BLUE, C_BLUE_SOFT))
        by1 = top_y + bi * (bh + 18)
        by2 = by1 + bh
        is_act = bi == act_i
        draw.rounded_rectangle(
            [496, by1, 976, by2],
            radius=12,
            fill=bbg if is_act else C_SURFACE,
            outline=bcol,
            width=3 if is_act else 2,
        )
        draw_fit_text(draw, 736, by1 + bh * 0.32, bt, 448, FONT_H3, bcol, centered=True, cy=by1 + bh * 0.32)
        draw_fit_or_wrap(draw, 736, by1 + bh * 0.69, bd, 448, int(bh * 0.44), FONT_SMALL, C_INK, min_fit_size=13)
        if bi < n_b - 1:
            draw_arrow(draw, 736, by2, 736, by2 + 18, C_INK_SEC, width=2)

    # Right Loopback Channel
    y_bot = top_y + (n_b - 1) * (bh + 18) + bh // 2
    y_top = top_y + bh // 2
    draw.line([(976, y_bot), (1088, y_bot), (1088, y_top)], fill=C_ACCENT, width=4)
    draw_arrow(draw, 1088, y_top, 980, y_top, C_ACCENT, width=4)

    # Output Head below core
    draw_arrow(draw, 736, 720, 736, 756, C_GREEN, width=3)
    draw.rounded_rectangle([496, 758, 976, 852], radius=14, fill=C_GREEN_SOFT, outline=C_GREEN, width=2)
    draw_fit_text(draw, 736, 788, s["output_title"], 450, FONT_H3, C_GREEN, centered=True, cy=788)
    draw_fit_or_wrap(draw, 736, 824, s["output_sub"], 450, 38, FONT_SMALL, C_INK, min_fit_size=13)

    # Right Panel: Architecture Takeaways & Key Specs
    draw.rounded_rectangle([1174, 138, 1824, 888], radius=22, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw_auto_pill(draw, 1206, 168, s["right_tag"], FONT_H3, C_BLUE_SOFT, C_BLUE, C_BLUE, max_w=590)
    draw_fit_text(draw, 1206, 224, s["right_title"], 590, FONT_H2, C_INK)

    cards = s["cards"][:3]
    for ci, (ct, cbadge, cdesc, cck) in enumerate(cards):
        ccol, cbg = COLOR_MAP.get(cck, (C_BLUE, C_BLUE_SOFT))
        cy1 = 282 + ci * 174
        draw.rounded_rectangle([1206, cy1, 1792, cy1 + 154], radius=15, fill=C_MUTED_BG, outline=ccol, width=2)
        bx1, _ = draw_auto_pill(draw, 1776, cy1 + 12, cbadge, FONT_SMALL, C_SURFACE, ccol, C_INK, pad_x=14, h=32, align="right", max_w=240)
        draw_fit_text(draw, 1226, cy1 + 16, ct, int(bx1 - 1240), FONT_H3, ccol)
        draw_wrapped_block(draw, 1226, cy1 + 60, cdesc, FONT_BODY, C_INK_SEC, 544, line_h=30, max_lines=3)

    draw.rounded_rectangle([1206, 804, 1792, 874], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    bf_text = san(s["bottom_formula"])
    bf_w, _ = text_size(draw, bf_text, FONT_MONO)
    if bf_w <= 564:
        draw_centered_text(draw, 1499, 839, bf_text, FONT_MONO, C_WARN)
    else:
        bf_font = FONT_TINY
        bf_lines = wrap_text_by_width(draw, bf_text, bf_font, 564)
        if len(bf_lines) > 2:
            bf_font = _get_fit_font(13, bold=False)
            bf_lines = wrap_text_by_width(draw, bf_text, bf_font, 564)[:2]
        if len(bf_lines) == 1:
            draw_centered_text(draw, 1499, 839, bf_lines[0], bf_font, C_WARN)
        else:
            draw_centered_text(draw, 1499, 824, bf_lines[0], bf_font, C_WARN)
            draw_centered_text(draw, 1499, 854, bf_lines[1], bf_font, C_WARN)


def render_s2_dot_overlay(draw: ImageDraw.ImageDraw, p: float, spec: dict):
    _ensure_fonts()
    s = spec["s2"]
    n_b = len(s["core_blocks"])
    top_y = 286
    bh = int((700 - top_y - (n_b - 1) * 18) / n_b)
    y_bot = top_y + (n_b - 1) * (bh + 18) + bh // 2
    y_top = top_y + bh // 2
    lp = (p * 3.6) % 1.0
    if lp < 0.2:
        lx, ly = 976 + 112 * (lp / 0.2), y_bot
    elif lp < 0.8:
        lx, ly = 1088, y_bot - (y_bot - y_top) * ((lp - 0.2) / 0.6)
    else:
        lx, ly = 1088 - 108 * ((lp - 0.8) / 0.2), y_top
    draw.ellipse([lx - 10, ly - 10, lx + 10, ly + 10], fill=C_WARN, outline=C_INK, width=2)

    draw.rounded_rectangle([1018, 444, 1134, 552], radius=12, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_fit_text(draw, 1076, 474, "Loop", 100, FONT_MONO, C_ACCENT, centered=True, cy=474)
    draw_fit_or_wrap(draw, 1076, 518, s["loop_badge"], 104, 40, FONT_SMALL, C_INK, min_fit_size=12)


def render_s2_arch(draw: ImageDraw.ImageDraw, p: float, spec: dict):
    n_b = len(spec["s2"]["core_blocks"])
    act_i = int((p * (n_b * 3.0)) % n_b)
    render_s2_base(draw, act_i, spec)
    render_s2_dot_overlay(draw, p, spec)


def render_s3_flowcharts(draw: ImageDraw.ImageDraw, p: float, spec: dict):
    _ensure_fonts()
    s = spec["s3"]
    # Left Card: Training / Theory / Design Flowchart
    draw.rounded_rectangle([96, 138, 938, 888], radius=22, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw_auto_pill(draw, 130, 168, s["left_tag"], FONT_H3, C_BLUE_SOFT, C_BLUE, C_BLUE, max_w=776)
    draw_fit_text(draw, 130, 224, s["left_title"], 776, FONT_H2, C_INK)

    steps = s["train_steps"][:3]
    tr_act = int((p * 3.8) % len(steps))
    for ti, (tt, td, tck) in enumerate(steps):
        tcol, tbg = COLOR_MAP.get(tck, (C_BLUE, C_BLUE_SOFT))
        ty1 = 286 + ti * 120
        ty2 = ty1 + 90
        act = ti == tr_act
        draw.rounded_rectangle([134, ty1, 900, ty2], radius=14, fill=tbg if act else C_MUTED_BG, outline=tcol if act else C_BORDER, width=3 if act else 2)
        draw_fit_text(draw, 517, ty1 + 28, tt, 730, FONT_H3, tcol if act else C_INK, centered=True, cy=ty1 + 28)
        draw_fit_text(draw, 517, ty1 + 62, td, 730, FONT_BODY, C_INK_SEC, centered=True, cy=ty1 + 62)
        if ti < len(steps) - 1:
            draw_arrow(draw, 517, ty2 + 2, 517, ty2 + 28, C_BLUE, width=3)

    pcol, pbg = COLOR_MAP.get(s["pitfall_color"], (C_ACCENT, C_ACCENT_SOFT))
    draw.rounded_rectangle([134, 636, 900, 862], radius=16, fill=pbg, outline=pcol, width=2)
    draw_fit_text(draw, 158, 654, s["pitfall_title"], 720, FONT_H3, pcol)
    for li, ln in enumerate(s["pitfall_lines"][:4]):
        draw_fit_text(draw, 158, 696 + li * 39, ln, 720, FONT_BODY, C_INK)

    # Right Card: Runtime / Inference Flowchart with Expanded Decision Diamond
    draw.rounded_rectangle([982, 138, 1824, 888], radius=22, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_auto_pill(draw, 1016, 168, s["right_tag"], FONT_H3, C_ACCENT_SOFT, C_ACCENT, C_ACCENT, max_w=776)
    draw_fit_text(draw, 1016, 224, s["right_title"], 776, FONT_H2, C_INK)

    halted = p >= 0.60
    draw.rounded_rectangle([1026, 286, 1590, 350], radius=12, fill=C_MUTED_BG, outline=C_BLUE, width=2)
    draw_fit_text(draw, 1308, 318, s["inf_step1"], 530, FONT_H3, C_INK, centered=True, cy=318)
    draw_arrow(draw, 1308, 350, 1308, 378, C_INK, width=3)

    draw.rounded_rectangle([1026, 380, 1590, 458], radius=14, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=3)
    draw_fit_text(draw, 1308, 406, s["inf_step2_title"], 530, FONT_H3, C_ACCENT, centered=True, cy=406)
    draw_fit_text(draw, 1308, 438, s["inf_step2_sub"], 530, FONT_MONO, C_INK, centered=True, cy=438)
    draw_arrow(draw, 1308, 458, 1308, 488, C_INK, width=3)

    dcx, dcy = 1308, 554
    diamond = [(dcx, dcy - 66), (dcx + 198, dcy), (dcx, dcy + 66), (dcx - 198, dcy)]
    draw.polygon(diamond, fill=C_GREEN_SOFT if halted else C_MUTED_BG, outline=C_GREEN if halted else C_WARN, width=3)
    draw_fit_text(draw, dcx, dcy - 13, s["diamond_title"], 204, FONT_H3, C_GREEN if halted else C_WARN, centered=True, cy=dcy - 13)
    draw_fit_or_wrap(draw, dcx, dcy + 16, s["diamond_cond"], 192, 34, FONT_MONO, C_INK, min_fit_size=12)

    draw.line([(dcx + 198, dcy), (1718, dcy), (1718, 419)], fill=C_ACCENT, width=4)
    draw_arrow(draw, 1718, 419, 1594, 419, C_ACCENT, width=4)
    draw.rounded_rectangle([1618, 464, 1808, 536], radius=12, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_fit_text(draw, 1713, 484, s["no_label"], 172, FONT_H3, C_ACCENT, centered=True, cy=484)
    draw_fit_or_wrap(draw, 1713, 514, s["no_sub"], 172, 34, FONT_SMALL, C_INK, min_fit_size=12)

    draw_arrow(draw, dcx, dcy + 66, dcx, 646, C_GREEN if halted else C_INK_MUTED, width=4)
    draw.rounded_rectangle([1026, 648, 1590, 712], radius=12, fill=C_GREEN_SOFT if halted else C_MUTED_BG, outline=C_GREEN if halted else C_BORDER, width=2)
    draw_fit_or_wrap(draw, 1308, 680, s["yes_label"], 536, 56, FONT_H3, C_GREEN if halted else C_INK_MUTED, min_fit_size=13)

    draw.rounded_rectangle([1026, 734, 1790, 862], radius=14, fill=C_MUTED_BG, outline=C_GREEN, width=2)
    draw_fit_text(draw, 1048, 748, s["inf_card_title"], 720, FONT_H3, C_GREEN)
    draw_fit_text(draw, 1048, 786, s["inf_card_line1"], 720, FONT_SMALL, C_INK_SEC)
    draw_fit_text(draw, 1048, 820, s["inf_card_line2"], 720, FONT_BODY, C_WARN)


def render_s3_dot_overlay(draw: ImageDraw.ImageDraw, p: float, spec: dict):
    dcx, dcy = 1308, 554
    if p < 0.60:
        lp = ((p / 0.60) * 2.4) % 1.0
        # Traverse (dcx+198, dcy) -> (1718, dcy) -> (1718, 419) -> (1594, 419)
        if lp < 0.38:
            t = lp / 0.38
            px, py = (dcx + 198) + (1718 - (dcx + 198)) * t, dcy
        elif lp < 0.72:
            t = (lp - 0.38) / 0.34
            px, py = 1718, dcy + (419 - dcy) * t
        else:
            t = (lp - 0.72) / 0.28
            px, py = 1718 + (1594 - 1718) * t, 419
        draw.ellipse([px - 8, py - 8, px + 8, py + 8], fill=C_WARN, outline=C_INK, width=2)
    else:
        t = ((p - 0.60) / 0.40 * 1.5) % 1.0
        py = (dcy + 66) + (642 - (dcy + 66)) * ease_out(t)
        draw.ellipse([dcx - 8, py - 8, dcx + 8, py + 8], fill=C_GREEN, outline=C_INK, width=2)


def render_s4_metrics(draw: ImageDraw.ImageDraw, p: float, spec: dict):
    _ensure_fonts()
    s = spec["s4"]
    draw.rounded_rectangle([96, 138, 1040, 888], radius=20, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw_auto_pill(draw, 130, 168, s["left_tag"], FONT_H3, C_BLUE_SOFT, C_BLUE, C_BLUE, max_w=880)
    draw_fit_text(draw, 130, 224, s["left_title"], 880, FONT_H2, C_INK)

    h0, h1, h2 = s["headers"]
    draw.rounded_rectangle([130, 280, 1006, 326], radius=10, fill=C_MUTED_BG)
    draw_fit_text(draw, 144, 293, h0, 310, FONT_SMALL, C_INK_SEC)
    draw_fit_text(draw, 468, 293, h1, 246, FONT_SMALL, C_WARN)
    draw_fit_text(draw, 728, 293, h2, 258, FONT_SMALL, C_GREEN)

    rows = s["rows"][:5]
    avail_h = 860 - 338
    row_step = int(avail_h / max(1, len(rows)))
    box_h = row_step - 12
    for ri, (rname, rbase, rours, rnote) in enumerate(rows):
        ry1 = 338 + ri * row_step
        vis = p >= ri * 0.14
        draw.rounded_rectangle([130, ry1, 1006, ry1 + box_h], radius=12, fill=C_MUTED_BG, outline=C_GREEN if vis else C_BORDER, width=2)
        draw_fit_text(draw, 144, ry1 + 14, rname, 310, FONT_H3, C_INK if vis else C_INK_MUTED)
        draw_fit_text(draw, 144, ry1 + box_h - 32, rnote, 310, FONT_SMALL, C_INK_SEC if vis else C_INK_MUTED)
        for col_x, col_w, val_txt, val_col in ((468, 244, rbase, C_WARN), (728, 260, rours, C_GREEN)):
            c_col = val_col if vis else C_INK_MUTED
            v_w, _ = text_size(draw, val_txt, FONT_TINY)
            if v_w <= col_w:
                draw_fit_text(draw, col_x, ry1 + box_h * 0.36, val_txt, col_w, FONT_MONO, c_col)
            else:
                v_font = FONT_TINY
                v_lines = wrap_text_by_width(draw, val_txt, v_font, col_w)
                if len(v_lines) > 2:
                    v_font = _get_fit_font(13, bold=False)
                draw_wrapped_block(draw, col_x, ry1 + box_h * 0.24, val_txt, v_font, c_col, col_w, line_h=22, max_lines=2)

    # Right Panel: Dynamic Ablation Cards (zero dead void!) + Honest Limitations
    draw.rounded_rectangle([1070, 138, 1824, 888], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_auto_pill(draw, 1102, 168, s["right_tag"], FONT_H3, C_ACCENT_SOFT, C_ACCENT, C_ACCENT, max_w=690)
    draw_fit_text(draw, 1102, 224, s["right_title"], 690, FONT_H2, C_INK)

    abs_list = s["ablations"][:3]
    n_abs = max(1, len(abs_list))
    gap = 16
    card_h = (392 - gap * (n_abs - 1)) // n_abs
    body_font = FONT_BODY if n_abs <= 2 else FONT_SMALL
    body_lh = 30 if n_abs <= 2 else 28
    max_ab_lines = 4 if n_abs <= 2 else 2

    for ai, (at, ad, ack) in enumerate(abs_list):
        acol, abg = COLOR_MAP.get(ack, (C_BLUE, C_BLUE_SOFT))
        ay1 = 282 + ai * (card_h + gap)
        draw.rounded_rectangle([1102, ay1, 1790, ay1 + card_h], radius=14, fill=abg, outline=acol, width=2)
        draw_fit_text(draw, 1122, ay1 + 14, at, 646, FONT_H3, acol)
        draw_wrapped_block(draw, 1122, ay1 + 52, ad, body_font, C_INK, 646, line_h=body_lh, max_lines=max_ab_lines)

    draw.rounded_rectangle([1102, 694, 1790, 862], radius=16, fill=C_RED_SOFT, outline=C_RED, width=2)
    draw_fit_text(draw, 1122, 710, s["lim_title"], 646, FONT_H3, C_RED)
    lim_items = [f"- {ln}" for ln in s["lim_lines"][:3]]
    lim_font = FONT_TINY
    total_lim_lines = sum(len(wrap_text_by_width(draw, item, lim_font, 646)) for item in lim_items)
    if total_lim_lines > 5:
        lim_font = _get_fit_font(14, bold=False)
    cur_y = 744
    for item in lim_items:
        wlines = wrap_text_by_width(draw, item, lim_font, 646)
        for wl in wlines:
            if cur_y <= 840:
                draw.text((1122, cur_y), wl, font=lim_font, fill=C_INK)
            cur_y += 20
        cur_y += 4


def render_s4_bar_overlay(draw: ImageDraw.ImageDraw, p: float, spec: dict):
    rows = spec["s4"]["rows"][:5]
    avail_h = 860 - 338
    row_step = int(avail_h / max(1, len(rows)))
    box_h = row_step - 12
    for ri in range(len(rows)):
        ry1 = 338 + ri * row_step
        rp = ease_out((p - ri * 0.14) / 0.14)
        if rp > 0.02:
            bar_w = int(852 * rp)
            draw.rounded_rectangle([142, ry1 + box_h - 6, 142 + bar_w, ry1 + box_h - 2], radius=2, fill=C_GREEN)


def render_s5_matrix(draw: ImageDraw.ImageDraw, p: float, spec: dict):
    _ensure_fonts()
    s = spec["s5"]
    draw.rounded_rectangle([96, 138, 1824, 272], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=3)
    draw_fit_text(draw, 960, 174, s["banner_sub"], 1660, FONT_H3, C_ACCENT, centered=True, cy=174)
    draw_fit_text(draw, 960, 226, s["banner_title"], 1660, FONT_TITLE, C_INK, centered=True, cy=226)

    tx1, ty1, tx2, ty2 = 96, 294, 1824, 756
    draw.rounded_rectangle([tx1, ty1, tx2, ty2], radius=18, fill=C_SURFACE, outline=C_BORDER, width=2)

    rows = s["rows"][:4]
    n_cols = len(rows[0]) if rows else len(s["cols"])
    headers = list(s["cols"])
    if n_cols == 5:
        if len(headers) == 4:
            headers.append("核心亮点与定位")
        bounds = [(96, 286), (286, 650), (650, 1020), (1020, 1410), (1410, 1824)]
        hdr_styles = [(C_MUTED_BG, C_INK_SEC), (C_MUTED_BG, C_WARN), (C_BLUE_SOFT, C_BLUE), (C_ACCENT_SOFT, C_ACCENT), (C_ACCENT_SOFT, C_ACCENT)]
        feat_x1, feat_x2 = 1020, 1824
    else:
        headers = headers[:4]
        bounds = [(96, 326), (326, 810), (810, 1294), (1294, 1824)]
        hdr_styles = [(C_MUTED_BG, C_INK_SEC), (C_MUTED_BG, C_WARN), (C_BLUE_SOFT, C_BLUE), (C_ACCENT_SOFT, C_ACCENT)]
        feat_x1, feat_x2 = 1294, 1824

    hy1, hy2 = 294, 364
    for (cx1, cx2), title, (bg, col) in zip(bounds, headers, hdr_styles):
        draw.rectangle([cx1 + 1, hy1 + 1, cx2 - 1, hy2], fill=bg)
        draw_fit_text(draw, (cx1 + cx2) / 2, (hy1 + hy2) / 2, title, (cx2 - cx1) - 18, FONT_H3, col, centered=True, cy=(hy1 + hy2) / 2)
    draw.line([(tx1, hy2), (tx2, hy2)], fill=C_BORDER, width=2)

    row_h = (ty2 - hy2) / max(1, len(rows))
    for ri, row in enumerate(rows):
        ry1 = int(hy2 + ri * row_h)
        ry2 = int(hy2 + (ri + 1) * row_h)
        if ri > 0:
            draw.line([(tx1, ry1), (tx2, ry1)], fill=C_BORDER, width=1)
        vis = p >= ri * 0.16
        draw.rectangle([feat_x1 + 1, ry1 + 1, feat_x2 - 2, ry2 - 1], fill=(34, 29, 32) if vis else C_SURFACE)
        for ci, ((cx1, cx2), cell_txt) in enumerate(zip(bounds, row)):
            cell_txt = san(cell_txt)
            is_last = ci == (n_cols - 1)
            col = C_INK if (ci == 0 and vis) else (C_GREEN if (is_last and vis and ri >= 2) else (C_INK if ((ci >= 2 or is_last) and vis) else (C_INK_SEC if vis else C_INK_MUTED)))
            font_use = FONT_H3 if ci == 0 else FONT_SMALL
            w_avail = (cx2 - cx1) - 24
            lines = wrap_text_by_width(draw, cell_txt, font_use, w_avail)[:2]
            cy_mid = (ry1 + ry2) / 2
            start_y = cy_mid if len(lines) == 1 else cy_mid - 14
            for li, ln in enumerate(lines):
                draw_fit_text(draw, (cx1 + cx2) / 2, start_y + li * 28, ln, w_avail, font_use, col, centered=True, cy=start_y + li * 28)

    for cx1, _ in bounds[1:]:
        draw.line([(cx1, ty1), (cx1, ty2)], fill=C_BORDER, width=2)
    draw.rounded_rectangle([feat_x1, ty1, feat_x2, ty2], radius=12, fill=None, outline=C_ACCENT, width=3)

    draw.rounded_rectangle([96, 778, 1824, 872], radius=14, fill=C_MUTED_BG, outline=C_GREEN, width=2)
    draw_fit_text(draw, 960, 810, s["footer_title"], 1660, FONT_H3, C_GREEN, centered=True, cy=810)
    draw_fit_text(draw, 960, 846, s["footer_sub"], 1660, FONT_SMALL, C_INK_SEC, centered=True, cy=846)


RENDER_DISPATCH = {
    1: render_s1_bridge,
    2: render_s2_arch,
    3: render_s3_flowcharts,
    4: render_s4_metrics,
    5: render_s5_matrix,
}


# ========================
# Spoken Text & Clause Sync Helpers
# ========================
_SPOKEN_EXACT = {
    "μP": "miu P",
    "LoRA": "LoRA",
    "MoE": "MoE",
    "FLOPs": "FLOPs",
    "Pre-LN": "Pre LN",
    "Post-LN": "Post LN",
    "PreNorm": "PreNorm",
    "PostNorm": "PostNorm",
    "Full-Stack": "全栈",
    "Middle-Stack": "中间栈",
    "Per-Layer": "逐层",
    "->": "到",
    ">=": "大于等于",
    "<=": "小于等于",
    "==": "等于",
    "!=": "不等于",
    "⊊": "严格真包含于",
    "⊆": "包含于",
    "×": "乘",
}


def normalize_for_tts(text: str) -> str:
    """Convert raw mathematical/code syntax into natural Mandarin/English speech for zh-CN-YunxiNeural."""
    out = text
    for k, v in _SPOKEN_EXACT.items():
        if k in out:
            out = out.replace(k, v)

    # Multipliers like 3X, 2.48x -> 3倍, 2.48倍 (do not catch words ending in x like 'softmax', 'prefix', 'matrix')
    out = re.sub(r"(\d+(?:\.\d+)?)\s*[xX](?![A-Za-z0-9_])", r"\1倍", out)

    # Scientific notation: 7.5e-4 -> 7.5乘以10的负4次方, 1e21 -> 10的21次方
    def _sci_rep(m):
        coef, sign, exp = m.group(1), m.group(2), m.group(3)
        sign_txt = "负" if sign == "-" else ""
        if coef == "1":
            return f"10的{sign_txt}{exp}次方"
        return f"{coef}乘以10的{sign_txt}{exp}次方"

    out = re.sub(r"\b(\d+(?:\.\d+)?)[eE]([-+]?)(\d+)\b", _sci_rep, out)

    # Big-O notation: O(T), O(1), O(log n)
    out = re.sub(r"\bO\(([^)]{1,24})\)", r"大O \1", out)

    # Memory slot mem[a] -> 内存 a
    out = re.sub(r"\bmem\[([^\]]+)\]", r"内存 \1", out)

    # Power notation N^(-3/2), TC^0, R^2 -> readable phrasing
    out = re.sub(r"\^\(([^)]+)\)", r"的\1次方", out)
    out = re.sub(r"([A-Za-z0-9]+)\^([A-Za-z0-9\-]+)", r"\1的\2次方", out)

    # Underscore variables like h_0, N_act, l_r -> space-separated
    out = re.sub(r"\b([A-Za-z]+)_([A-Za-z0-9]+)\b", r"\1 \2", out)

    # Fractional ratios like 1/4, 3/2 (outside dates/sections)
    out = re.sub(r"\b(\d+)/(\d+)\b", r"\2分之\1", out)

    return out


_CLAUSE_DELIM_RE = re.compile(r"([。！？；]|——|(?<!\d)[，、：](?!\d))")


def split_display_clauses(line_text: str, max_chars: int = 54) -> list[str]:
    """Split a long narration line into readable <= 2-line display clauses without breaking book titles."""
    s = line_text.strip()
    if not s:
        return []
    if len(s) <= max_chars:
        return [s]

    parts = _CLAUSE_DELIM_RE.split(s)
    units: list[str] = []
    i = 0
    while i < len(parts):
        seg = parts[i]
        sep = parts[i + 1] if i + 1 < len(parts) else ""
        combined = (seg + sep).strip()
        if combined:
            units.append(combined)
        i += 2

    if not units:
        return [s]

    merged: list[str] = []
    cur = ""
    for u in units:
        if not cur:
            cur = u
        elif len(cur) + len(u) <= max_chars:
            cur += u
        elif len(cur) < 12:
            cur += u
        else:
            merged.append(cur)
            cur = u
    if cur:
        if merged and len(cur) < 10 and len(merged[-1]) + len(cur) <= max_chars + 12:
            merged[-1] += cur
        else:
            merged.append(cur)

    # Second pass: only split > max_chars + 24 at CJK punctuation outside 《...》 quotes (never split English words/titles)
    final_clauses: list[str] = []
    for cl in merged:
        if len(cl) <= max_chars + 24:
            final_clauses.append(cl)
        else:
            mid = len(cl) // 2
            split_at = -1
            for off in range(0, 20):
                for idx in (mid + off, mid - off):
                    if 12 <= idx < len(cl) - 10 and cl[idx] in "，、；。！？：":
                        # Ensure we are not inside 《...》
                        before = cl[:idx]
                        if before.count("《") == before.count("》"):
                            split_at = idx + 1
                            break
                if split_at != -1:
                    break
            if split_at != -1:
                final_clauses.append(cl[:split_at].strip())
                final_clauses.append(cl[split_at:].strip())
            else:
                final_clauses.append(cl)
    return [c for c in final_clauses if c]


# ========================
# Audio & Video Pipeline
# ========================
def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        text=True,
    ).strip()
    return float(out)


async def _edge_tts_stream(text: str, out_mp3: Path) -> list[dict]:
    import edge_tts

    comm = edge_tts.Communicate(text, voice="zh-CN-YunxiNeural", rate="+4%", boundary="WordBoundary")
    wbs: list[dict] = []
    with open(out_mp3, "wb") as fp:
        async for chunk in comm.stream():
            ctype = chunk["type"]
            if ctype == "audio":
                fp.write(chunk["data"])
            elif ctype in ("WordBoundary", "SentenceBoundary"):
                wbs.append(
                    {
                        "start": chunk["offset"] / 1e7,
                        "end": (chunk["offset"] + chunk["duration"]) / 1e7,
                        "text": chunk.get("text", ""),
                    }
                )
    return wbs


def _trim_wav_silence(wav_path: Path, thresh: int = 220, pad_lead_s: float = 0.04, pad_tail_s: float = 0.06) -> tuple[float, float]:
    """Trim leading/trailing digital silence in-place; return (lead_trimmed_s, final_dur_s)."""
    with wave.open(str(wav_path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if nch != 1 or sw != 2 or not raw:
        return 0.0, len(raw) / max(1, sr * nch * sw)

    samples = array("h")
    samples.frombytes(raw)
    n = len(samples)
    first_idx = next((i for i, v in enumerate(samples) if abs(v) > thresh), None)
    if first_idx is None:
        return 0.0, n / sr
    last_idx = next((i for i in range(n - 1, -1, -1) if abs(samples[i]) > thresh), first_idx)

    lead_pad = int(pad_lead_s * sr)
    tail_pad = int(pad_tail_s * sr)
    start_idx = max(0, first_idx - lead_pad)
    end_idx = min(n, last_idx + tail_pad)
    trimmed = samples[start_idx:end_idx]

    # Guard: verify active RMS is genuine speech (not silent)
    if trimmed:
        sq = sum(v * v for v in trimmed) / len(trimmed)
        rms_dbfs = 20.0 * math.log10(max(1.0, math.sqrt(sq)) / 32768.0)
        if rms_dbfs < -45.0:
            raise RuntimeError(f"TTS audio RMS too quiet ({rms_dbfs:.1f} dBFS)")

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(trimmed.tobytes())

    return start_idx / sr, len(trimmed) / sr


def _map_clauses_to_word_boundaries(
    clauses: list[str],
    spoken_clauses: list[str],
    spoken_full: str,
    wbs: list[dict],
    lead_trim_s: float,
    total_dur_s: float,
) -> list[dict]:
    """Align display clauses against WordBoundary timestamps shifted by -lead_trim_s."""
    if len(clauses) <= 1 or not wbs:
        # Proportional fallback only if single clause or no boundary metadata returned
        if len(clauses) <= 1:
            return [{"text": clauses[0], "start": 0.0, "end": round(total_dur_s, 3)}] if clauses else []
        weights = [max(1, len(re.sub(r"\s+", "", c))) for c in clauses]
        wsum = sum(weights)
        cur = 0.0
        out = []
        for idx, (cl, wt) in enumerate(zip(clauses, weights)):
            cdur = total_dur_s * (wt / wsum)
            nxt = total_dur_s if idx == len(clauses) - 1 else round(cur + cdur, 3)
            out.append({"text": cl, "start": round(cur, 3), "end": nxt})
            cur = nxt
        return out

    # Compute character end offsets for each spoken clause in spoken_full
    clause_bounds: list[tuple[int, int]] = []
    pos = 0
    for sc in spoken_clauses:
        clause_bounds.append((pos, pos + len(sc)))
        pos += len(sc)

    full_lower = spoken_full.lower()
    cursor = 0
    wb_clause_idxs: list[int] = []
    for wb in wbs:
        wtxt = re.sub(r"\s+", "", wb["text"]).lower()
        match_pos = -1
        if wtxt:
            # Try contiguous match, else prefix match
            match_pos = full_lower.find(wtxt, cursor)
            if match_pos == -1 and len(wtxt) >= 2:
                match_pos = full_lower.find(wtxt[:2], cursor)
        if match_pos != -1:
            cursor = match_pos + max(1, len(wtxt))
            mid_char = match_pos + len(wtxt) // 2
        else:
            mid_char = cursor

        c_idx = len(clauses) - 1
        for ci, (cs, ce) in enumerate(clause_bounds):
            if mid_char < ce:
                c_idx = ci
                break
        wb_clause_idxs.append(c_idx)

    # Determine end times for each clause from WordBoundary boundaries
    clause_last_wb_end = [None] * len(clauses)
    clause_first_wb_start = [None] * len(clauses)
    for wb, ci in zip(wbs, wb_clause_idxs):
        st = max(0.0, wb["start"] - lead_trim_s)
        en = max(st, min(total_dur_s, wb["end"] - lead_trim_s))
        if clause_first_wb_start[ci] is None:
            clause_first_wb_start[ci] = st
        clause_last_wb_end[ci] = en

    cues: list[dict] = []
    cur_t = 0.0
    for ci, cl in enumerate(clauses):
        if ci == len(clauses) - 1:
            end_t = total_dur_s
        else:
            # Midpoint between last word of ci and first word of >= ci+1
            last_end = clause_last_wb_end[ci]
            nxt_start = None
            for cj in range(ci + 1, len(clauses)):
                if clause_first_wb_start[cj] is not None:
                    nxt_start = clause_first_wb_start[cj]
                    break
            if last_end is not None and nxt_start is not None:
                cand = 0.5 * (last_end + nxt_start)
            elif last_end is not None:
                cand = last_end + 0.05
            else:
                rem_w = sum(len(c) for c in clauses[ci:])
                cand = cur_t + (total_dur_s - cur_t) * (len(cl) / max(1, rem_w))
            end_t = max(cur_t + 0.35, min(total_dur_s - 0.2 * (len(clauses) - 1 - ci), cand))
        cues.append({"text": cl, "start": round(cur_t, 3), "end": round(end_t, 3)})
        cur_t = round(end_t, 3)

    if cues:
        cues[-1]["end"] = round(total_dur_s, 3)
    return cues


def synth_line_audio(line_text: str, out_wav: Path, allow_say_fallback: bool = False) -> list[dict]:
    """Synthesize a narration line via edge-tts WordBoundary + trim silence; return clause timing list."""
    clauses = split_display_clauses(line_text, max_chars=54)
    spoken_clauses = [normalize_for_tts(c) for c in clauses]
    spoken_full = "".join(spoken_clauses)
    tmp_mp3 = out_mp3 = out_wav.with_suffix(".mp3")

    backoffs = (1.2, 2.5, 5.0, 9.0, 14.0)
    last_exc = None
    for attempt in range(5):
        try:
            wbs = asyncio.run(_edge_tts_stream(spoken_full, out_mp3))
            if not out_mp3.exists() or out_mp3.stat().st_size < 1000:
                raise RuntimeError("Empty MP3 returned by edge-tts")
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(out_mp3), "-ar", str(AUDIO_SR), "-ac", "1", str(out_wav)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
            )
            tmp_mp3.unlink(missing_ok=True)
            lead_trim_s, final_dur = _trim_wav_silence(out_wav)
            if final_dur < 0.35:
                raise RuntimeError(f"Trimmed audio too short ({final_dur:.2f}s)")
            cues = _map_clauses_to_word_boundaries(clauses, spoken_clauses, spoken_full, wbs, lead_trim_s, final_dur)
            time.sleep(0.12)
            return cues
        except Exception as exc:
            last_exc = exc
            tmp_mp3.unlink(missing_ok=True)
            out_wav.unlink(missing_ok=True)
            if attempt < 4:
                time.sleep(backoffs[attempt] + random.uniform(0.0, 0.8))

    if allow_say_fallback:
        synth_line_say(spoken_full, out_wav)
        dur = ffprobe_duration(out_wav)
        return _map_clauses_to_word_boundaries(clauses, spoken_clauses, spoken_full, [], 0.0, dur)

    raise RuntimeError(f"edge-tts failed after 5 attempts (refusing silent say fallback): {last_exc}")


def synth_line_say(text: str, out_wav: Path):
    tmp_aiff = out_wav.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Eddy (中文（中国大陆）)", "-r", "195", "-o", str(tmp_aiff), text], check=True)
    subprocess.run(["ffmpeg", "-y", "-i", str(tmp_aiff), "-ar", str(AUDIO_SR), "-ac", "1", str(out_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tmp_aiff.unlink(missing_ok=True)


def two_pass_loudnorm(in_wav: Path, out_wav: Path, target_i: float = -16.0, target_tp: float = -2.5, target_lra: float = 7.0):
    """Exact 2-pass linear EBU R128 loudness normalization to -16 LUFS."""
    p1 = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(in_wav),
            "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True, text=True, check=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, flags=re.DOTALL)
    if not m:
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(in_wav), "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}", "-ar", str(AUDIO_SR), "-ac", "1", str(out_wav)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return
    stats = json.loads(m.group(0))
    flt = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:linear=true:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(in_wav), "-af", flt, "-ar", str(AUDIO_SR), "-ac", "1", str(out_wav)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def build_episode_audio(spec: dict, allow_say_fallback: bool = False):
    ep_id = spec["id"]
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"ut_{ep_id}_tts_"))
    try:
        chapters_meta = []
        full_inputs = []
        t_cursor = 0.0

        silence_wav = tmp_dir / "silence_gap.wav"
        subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={AUDIO_SR}:cl=mono", "-t", str(PAUSE_BETWEEN_SCENES), str(silence_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        line_gap_wav = tmp_dir / "line_gap.wav"
        subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={AUDIO_SR}:cl=mono", "-t", str(INTRA_LINE_GAP), str(line_gap_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        for idx, scene in enumerate(spec["scenes"]):
            seg_parts = []
            clause_timings = []
            seg_t = 0.0
            for l_idx, line_text in enumerate(scene["lines"]):
                w_path = tmp_dir / f"s{scene['id']}_l{l_idx}.wav"
                cues = synth_line_audio(line_text, w_path, allow_say_fallback=allow_say_fallback)
                dur = ffprobe_duration(w_path)
                gap = INTRA_LINE_GAP if l_idx < len(scene["lines"]) - 1 else 0.0
                for ci, cue in enumerate(cues):
                    c_end = cue["end"] + (gap if ci == len(cues) - 1 else 0.0)
                    clause_timings.append(
                        {
                            "text": cue["text"],
                            "start": round(seg_t + cue["start"], 3),
                            "end": round(seg_t + c_end, 3),
                        }
                    )
                seg_parts.append(w_path)
                seg_t += dur
                if gap > 0:
                    seg_parts.append(line_gap_wav)
                    seg_t += gap

            concat_txt = tmp_dir / f"concat_s{scene['id']}.txt"
            concat_txt.write_text("\n".join(f"file '{p}'" for p in seg_parts) + "\n")
            seg_raw_wav = tmp_dir / f"{ep_id}_seg_0{scene['id']}_raw.wav"
            seg_norm_wav = tmp_dir / f"{ep_id}_seg_0{scene['id']}.wav"
            subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "pcm_s16le", str(seg_raw_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            two_pass_loudnorm(seg_raw_wav, seg_norm_wav)

            seg_mp3 = MEDIA_DIR / f"{ep_id}_seg_0{scene['id']}.mp3"
            subprocess.run(["ffmpeg", "-y", "-i", str(seg_norm_wav), "-ar", str(AUDIO_SR), "-ac", "1", "-c:a", "libmp3lame", "-b:a", "64k", str(seg_mp3)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            exact_dur = ffprobe_duration(seg_norm_wav)
            if clause_timings:
                clause_timings[-1]["end"] = round(exact_dur, 3)

            chapters_meta.append(
                {
                    "id": scene["id"],
                    "badge": scene["badge"],
                    "short": scene.get("short", scene["title"][:12]),
                    "title": scene["title"],
                    "audioFile": f"./media/{ep_id}_seg_0{scene['id']}.mp3",
                    "start": round(t_cursor, 3),
                    "duration": round(exact_dur, 3),
                    "lines": clause_timings,
                    "fullScript": "".join(scene["lines"]),
                }
            )
            full_inputs.append(seg_norm_wav)
            t_cursor += exact_dur
            if idx < len(spec["scenes"]) - 1:
                full_inputs.append(silence_wav)
                t_cursor += PAUSE_BETWEEN_SCENES

        full_concat = tmp_dir / "full_concat.txt"
        full_concat.write_text("\n".join(f"file '{p}'" for p in full_inputs) + "\n")
        master_wav = tmp_dir / f"{ep_id}_master_audio.wav"
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(full_concat), "-c:a", "pcm_s16le", str(master_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        total_dur = ffprobe_duration(master_wav)
        return chapters_meta, master_wav, total_dur, tmp_dir
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def rebuild_master_from_existing(spec: dict):
    ep_id = spec["id"]
    chapters_json = MEDIA_DIR / f"{ep_id}_chapters.json"
    data = json.loads(chapters_json.read_text(encoding="utf-8"))
    chapters = data["chapters"]
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"ut_{ep_id}_rebuild_"))
    try:
        silence_wav = tmp_dir / "silence_gap.wav"
        subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r={AUDIO_SR}:cl=mono", "-t", str(PAUSE_BETWEEN_SCENES), str(silence_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        full_inputs = []
        for idx, ch in enumerate(chapters):
            mp3_path = BASE_DIR / ch["audioFile"].lstrip("./")
            wav_path = tmp_dir / f"seg_{ch['id']}.wav"
            subprocess.run(["ffmpeg", "-y", "-i", str(mp3_path), "-ar", str(AUDIO_SR), "-ac", "1", str(wav_path)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            full_inputs.append(wav_path)
            if idx < len(chapters) - 1:
                full_inputs.append(silence_wav)
        concat_txt = tmp_dir / "full_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p}'" for p in full_inputs) + "\n")
        master_wav = tmp_dir / f"{ep_id}_master_audio.wav"
        subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "pcm_s16le", str(master_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        total_dur = ffprobe_duration(master_wav)
        return chapters, master_wav, total_dur, tmp_dir
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _scene_state_key(cid: int, p: float, spec: dict):
    if cid == 1:
        return tuple(p >= i * 0.16 for i in range(len(spec["s1"]["nodes"])))
    if cid == 2:
        n_b = len(spec["s2"]["core_blocks"])
        return int((p * (n_b * 3.0)) % n_b)
    if cid == 3:
        n_s = len(spec["s3"]["train_steps"][:3])
        return (int((p * 3.8) % n_s), p >= 0.60)
    if cid == 4:
        return tuple(p >= ri * 0.14 for ri in range(len(spec["s4"]["rows"][:5])))
    return tuple(p >= ri * 0.16 for ri in range(len(spec["s5"]["rows"][:4])))


def _render_batch(args):
    frame_indices, chapters, total_dur, qc_targets, spec = args
    results = []
    qc_outputs = []
    base_cache = OrderedDict()
    bg_img = Image.new("RGB", (W, H), C_BG)

    for f_idx in frame_indices:
        gt = min(total_dur - 1e-4, f_idx / FPS)
        ch = chapters[-1]
        for cand in chapters:
            if gt >= cand["start"] - 1e-6:
                ch = cand
        local_t = max(0.0, gt - ch["start"])
        p = max(0.0, min(1.0, local_t / max(0.01, ch["duration"])))

        subtitle = ch["lines"][-1]["text"]
        for ln in ch["lines"]:
            if local_t <= ln["end"]:
                subtitle = ln["text"]
                break

        cid = ch["id"]
        st_key = _scene_state_key(cid, p, spec)
        ckey = (spec["id"], cid, st_key, subtitle)
        base_img = base_cache.get(ckey)
        if base_img is None:
            base_img = Image.new("RGB", (W, H), C_BG)
            bdraw = ImageDraw.Draw(base_img)
            if cid == 2:
                render_s2_base(bdraw, st_key, spec)
            else:
                RENDER_DISPATCH[cid](bdraw, p, spec)
            draw_chrome_static(bdraw, spec["chrome_badge"], ch, subtitle)
            if len(base_cache) >= 4:
                base_cache.popitem(last=False)
            base_cache[ckey] = base_img
        else:
            base_cache.move_to_end(ckey)

        img = base_img.copy()
        draw = ImageDraw.Draw(img)
        if cid == 2:
            render_s2_dot_overlay(draw, p, spec)
        elif cid == 3:
            render_s3_dot_overlay(draw, p, spec)
        elif cid == 4:
            render_s4_bar_overlay(draw, p, spec)
        draw_chrome_progress(draw, gt, total_dur)

        # Smooth 0.25s scene entry crossfade for scenes 2..5
        if cid > 1 and local_t < 0.25:
            alpha = ease_out(local_t / 0.25)
            img = Image.blend(bg_img, img, alpha)

        raw = img.tobytes()
        results.append(raw)
        for q_cid, target_f in qc_targets.items():
            if f_idx == target_f:
                qc_outputs.append((q_cid, raw))
    return results, qc_outputs


def build_episode(spec: dict, reuse_audio: bool = False, workers: int = 4, allow_say_fallback: bool = False):
    ep_id = spec["id"]
    chapters_json = MEDIA_DIR / f"{ep_id}_chapters.json"
    if reuse_audio and chapters_json.exists() and all((MEDIA_DIR / f"{ep_id}_seg_0{s['id']}.mp3").exists() for s in spec["scenes"]):
        chapters, master_wav, total_dur, tmp_dir = rebuild_master_from_existing(spec)
    else:
        chapters, master_wav, total_dur, tmp_dir = build_episode_audio(spec, allow_say_fallback=allow_say_fallback)
        chapters_json.write_text(
            json.dumps({"totalDuration": round(total_dur, 3), "chapters": chapters}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    out_mp4 = MEDIA_DIR / spec["mp4_name"]
    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
    try:
        cmd = [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", str(master_wav),
            "-c:v", "libx264", "-preset", "medium", "-tune", "stillimage", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", str(AUDIO_SR), "-ac", "1", "-b:a", "64k", "-movflags", "+faststart", "-shortest", str(tmp_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        total_frames = int(math.ceil(total_dur * FPS))
        qc_targets = {c["id"]: min(total_frames - 1, int((c["start"] + c["duration"] * 0.72) * FPS)) for c in chapters}

        batch_size = 120
        batches = [
            (list(range(start, min(total_frames, start + batch_size))), chapters, total_dur, qc_targets, spec)
            for start in range(0, total_frames, batch_size)
        ]
        workers = max(1, min(workers, os.cpu_count() or 4))
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            for frames_raw, qc_list in pool.map(_render_batch, batches):
                for raw in frames_raw:
                    proc.stdin.write(raw)
                for cid, qc_raw in qc_list:
                    Image.frombytes("RGB", (W, H), qc_raw).save(f"/tmp/{ep_id}_qc_scene{cid}.png")

        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
        ret = proc.wait()
        if ret != 0:
            tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_out}")
        tmp_mp4.replace(out_mp4)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    summary = {
        "ep": ep_id,
        "mp4": str(out_mp4),
        "totalDuration": round(total_dur, 2),
        "chapters": [{"id": c["id"], "start": c["start"], "duration": c["duration"]} for c in chapters],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return summary
