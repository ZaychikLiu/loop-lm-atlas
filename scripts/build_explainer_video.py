#!/usr/bin/env python3
"""
EP.01: Universal Transformers (Dehghani et al., 2018 / ICLR 2019)
Generates Chinese narration audio (seg_01..seg_05.mp3), chapters.json,
and 1080p MP4 explainer video using parallel Pillow frame rendering + ffmpeg.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent.parent
MEDIA_DIR = BASE_DIR / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
FPS = 24
PAUSE_BETWEEN_SCENES = 0.45

# Palette matching Night Mode of LoopModel/index.html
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

SCENES = [
    {
        "id": 1,
        "badge": "01 / 05",
        "title": "痛点引入：RNN 与标准 Transformer 的两难",
        "lines": [
            "欢迎来到 Loop 架构系列第一集，今天我们专门拆解 2018 年的奠基之作：Universal Transformers。",
            "早期 RNN 像逐字读书，虽然能靠循环反复推导，却必须排队串行、训练极慢；",
            "后来的标准 Transformer 让整句话并行计算，速度起飞，",
            "但层数被死死固定，在字符串复制、多步逻辑和长度外推等算法任务上，反而败给了 RNN。",
        ],
    },
    {
        "id": 2,
        "badge": "02 / 05",
        "title": "核心一：横向并行 × 纵向循环（权重共享）",
        "lines": [
            "Google Brain 提出的 Universal Transformer 把两者的优点合二为一：",
            "横向依然让所有词同时做自注意力保持并行，纵向不再堆叠几十个独立层，",
            "而是把同一个共享参数的 Transformer 模块反复循环执行 T 轮，每轮同时精炼所有词的表示。",
            "进入每一轮前，都会叠加位置编码和步数编码，让模型既知道词在哪，也知道正在第几轮思考。",
        ],
    },
    {
        "id": 3,
        "badge": "03 / 05",
        "title": "核心二：ACT 动态早退，难词多想几轮",
        "lines": [
            "如果所有词都死板地循环同样多轮，还是太浪费算力，所以论文引入了自适应计算时间 ACT。",
            "看这句经典例子：I arrived at the bank after crossing the river。",
            "像 I 和 the 这种简单词，循环一轮置信度就达标，立刻早退停机；",
            "但歧义词 bank 会继续循环，通过注意力反复关联后面的 river 和 crossing，直到锁定河岸语义才停下来。",
        ],
    },
    {
        "id": 4,
        "badge": "04 / 05",
        "title": "论文真实指标与消融：WMT14 / bAbI / LAMBADA / 外推",
        "lines": [
            "理论说完看实打实的论文成绩单：在 WMT14 英德翻译上，同等参数量下 Universal Transformer 拿了 28.9 的 BLEU，稳赢标准版 28.0。",
            "更惊人的是多步逻辑 bAbI 问答：标准 Transformer 错误率高达 22.1%，挂掉一半以上任务；而 UT 加上 ACT 后错误率暴降到 0.29%，二十项全通关！",
            "在长程语境 LAMBADA 上，标准版困惑度飙到 7321 直接崩溃，UT 压低到 142 刷新 SOTA；而且消融对比显示，动态早退 ACT 比固定循环 6 步的 319 还要低一半多。",
            "最后在训练长度 40、直接测试 400 的十倍长度外推题里，反转字符串准确率从标准版的 13% 飙升到 96%，证明循环结构真的学到了通用规则。",
        ],
    },
    {
        "id": 5,
        "badge": "05 / 05",
        "title": "EP.01 小结：记住这三个关键词",
        "lines": [
            "用三个关键词总结本集 Universal Transformers：横向并行、纵向循环、动态早退。",
            "它用共享权重打开了沿深度反复思考的大门，也是整个 Loop Model 思想的起点。",
            "你可以切到旁边的互动课件亲手点词体验 ACT，下一集我们再看现代架构如何把它规模化。",
        ],
    },
]

# Worker-local fonts (populated lazily in _init_worker)
FONT_TITLE = None
FONT_H2 = None
FONT_H3 = None
FONT_BODY = None
FONT_SMALL = None
FONT_MONO = None
FONT_SUB = None


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/Library/Fonts/Arial Unicode.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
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
    global FONT_TITLE, FONT_H2, FONT_H3, FONT_BODY, FONT_SMALL, FONT_MONO, FONT_SUB
    FONT_TITLE = _load_font(34, bold=True)
    FONT_H2 = _load_font(27, bold=True)
    FONT_H3 = _load_font(22, bold=True)
    FONT_BODY = _load_font(20, bold=False)
    FONT_SMALL = _load_font(17, bold=False)
    FONT_MONO = _load_font(18, bold=True)
    FONT_SUB = _load_font(27, bold=False)


def ffprobe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def synth_line_audio(text: str, out_wav: Path, use_edge: bool) -> bool:
    if not use_edge:
        return False
    tmp_mp3 = out_wav.with_suffix(".mp3")
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "edge_tts",
                "--voice",
                "zh-CN-YunxiNeural",
                "--rate=+4%",
                "--text",
                text,
                "--write-media",
                str(tmp_mp3),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=45,
        )
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(tmp_mp3), "-ar", "44100", "-ac", "1", str(out_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        tmp_mp3.unlink(missing_ok=True)
        return True
    except Exception:
        tmp_mp3.unlink(missing_ok=True)
        return False


def synth_line_say(text: str, out_wav: Path):
    tmp_aiff = out_wav.with_suffix(".aiff")
    subprocess.run(
        ["say", "-v", "Eddy (中文（中国大陆）)", "-r", "195", "-o", str(tmp_aiff), text],
        check=True,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(tmp_aiff), "-ar", "44100", "-ac", "1", str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    tmp_aiff.unlink(missing_ok=True)


def build_audio():
    tmp_dir = Path(tempfile.mkdtemp(prefix="ut_ep01_tts_"))
    use_edge = True
    chapters_meta = []
    full_inputs = []
    t_cursor = 0.0

    silence_wav = tmp_dir / "silence_gap.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", str(PAUSE_BETWEEN_SCENES), str(silence_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    line_gap_wav = tmp_dir / "line_gap.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0.14", str(line_gap_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    for idx, scene in enumerate(SCENES):
        seg_parts = []
        line_timings = []
        seg_t = 0.0
        for l_idx, line_text in enumerate(scene["lines"]):
            w_path = tmp_dir / f"s{scene['id']}_l{l_idx}.wav"
            ok = synth_line_audio(line_text, w_path, use_edge)
            if not ok:
                use_edge = False
                print(f"[TTS] edge-tts unavailable, fallback to say for s{scene['id']}_l{l_idx}")
                synth_line_say(line_text, w_path)
            dur = ffprobe_duration(w_path)
            gap = 0.14 if l_idx < len(scene["lines"]) - 1 else 0.0
            line_timings.append({"text": line_text, "start": round(seg_t, 3), "end": round(seg_t + dur + gap, 3)})
            seg_parts.append(w_path)
            seg_t += dur
            if gap > 0:
                seg_parts.append(line_gap_wav)
                seg_t += gap

        concat_txt = tmp_dir / f"concat_s{scene['id']}.txt"
        with open(concat_txt, "w") as f:
            for p in seg_parts:
                f.write(f"file '{p}'\n")
        seg_wav = tmp_dir / f"seg_0{scene['id']}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "pcm_s16le", str(seg_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        seg_mp3 = MEDIA_DIR / f"seg_0{scene['id']}.mp3"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(seg_wav), "-c:a", "libmp3lame", "-b:a", "128k", str(seg_mp3)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        exact_dur = ffprobe_duration(seg_wav)
        if line_timings:
            line_timings[-1]["end"] = round(exact_dur, 3)

        chapters_meta.append(
            {
                "id": scene["id"],
                "badge": scene["badge"],
                "title": scene["title"],
                "audioFile": f"./media/seg_0{scene['id']}.mp3",
                "start": round(t_cursor, 3),
                "duration": round(exact_dur, 3),
                "lines": line_timings,
                "fullScript": "".join(scene["lines"]),
            }
        )
        full_inputs.append(seg_wav)
        t_cursor += exact_dur
        if idx < len(SCENES) - 1:
            full_inputs.append(silence_wav)
            t_cursor += PAUSE_BETWEEN_SCENES

    full_concat = tmp_dir / "full_concat.txt"
    with open(full_concat, "w") as f:
        for p in full_inputs:
            f.write(f"file '{p}'\n")
    master_wav = tmp_dir / "master_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(full_concat), "-c:a", "pcm_s16le", str(master_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    total_dur = ffprobe_duration(master_wav)
    return chapters_meta, master_wav, total_dur


def rebuild_master_from_existing():
    chapters_json = MEDIA_DIR / "chapters.json"
    with open(chapters_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    chapters = meta["chapters"]
    tmp_dir = Path(tempfile.mkdtemp(prefix="ut_ep01_reuse_"))
    silence_wav = tmp_dir / "silence_gap.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", str(PAUSE_BETWEEN_SCENES), str(silence_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    parts = []
    for idx, ch in enumerate(chapters):
        w = tmp_dir / f"seg_{ch['id']}.wav"
        mp3 = MEDIA_DIR / f"seg_0{ch['id']}.mp3"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3), "-ar", "44100", "-ac", "1", str(w)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        parts.append(w)
        if idx < len(chapters) - 1:
            parts.append(silence_wav)
    concat_txt = tmp_dir / "full_concat.txt"
    with open(concat_txt, "w") as f:
        for p in parts:
            f.write(f"file '{p}'\n")
    master_wav = tmp_dir / "master_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "pcm_s16le", str(master_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    total_dur = ffprobe_duration(master_wav)
    return chapters, master_wav, total_dur


# ========================
# Drawing Helpers
# ========================
def ease_out(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def text_size(draw: ImageDraw.ImageDraw, text: str, font):
    bb = draw.textbbox((0, 0), text, font=font)
    return bb[2] - bb[0], bb[3] - bb[1]


def draw_centered_text(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font, fill):
    w, h = text_size(draw, text, font)
    draw.text((cx - w / 2, cy - h / 2 - 2), text, font=font, fill=fill)


def wrap_text_by_width(draw: ImageDraw.ImageDraw, text: str, font, max_w: int):
    lines = []
    cur = ""
    for ch in text:
        cand = cur + ch
        w, _ = text_size(draw, cand, font)
        if w > max_w and cur:
            lines.append(cur)
            cur = ch
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def draw_arrow(draw: ImageDraw.ImageDraw, x1: float, y1: float, x2: float, y2: float, color, width: int = 3):
    draw.line([(x1, y1), (x2, y2)], fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    head = 12
    p1 = (x2 - head * math.cos(ang - 0.45), y2 - head * math.sin(ang - 0.45))
    p2 = (x2 - head * math.cos(ang + 0.45), y2 - head * math.sin(ang + 0.45))
    draw.polygon([(x2, y2), p1, p2], fill=color)


def draw_chrome(draw: ImageDraw.ImageDraw, ch: dict, global_t: float, total_dur: float, subtitle: str):
    # Top Header
    draw.rounded_rectangle([72, 32, 192, 82], radius=25, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 132, 57, ch["badge"], FONT_MONO, C_ACCENT)
    draw.text((216, 38), ch["title"], font=FONT_TITLE, fill=C_INK)

    # EP.01 badge on top right
    draw.rounded_rectangle([W - 390, 34, W - 72, 80], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(draw, W - 231, 57, "EP.01 · Universal Transformers", FONT_SMALL, C_INK_SEC)

    # Top progress bar
    draw.rounded_rectangle([72, 98, W - 72, 105], radius=4, fill=C_MUTED_BG)
    pw = int((W - 144) * max(0.01, min(1.0, global_t / total_dur)))
    draw.rounded_rectangle([72, 98, 72 + pw, 105], radius=4, fill=C_ACCENT)

    # Bottom Subtitle Pill
    draw.rounded_rectangle([140, 928, W - 140, 1044], radius=18, fill=C_SURFACE, outline=C_BORDER, width=2)
    if subtitle:
        wrapped = wrap_text_by_width(draw, subtitle, FONT_SUB, W - 360)
        if len(wrapped) == 1:
            draw_centered_text(draw, W / 2, 986, wrapped[0], FONT_SUB, C_INK)
        else:
            draw_centered_text(draw, W / 2, 964, wrapped[0], FONT_SUB, C_INK)
            draw_centered_text(draw, W / 2, 1008, wrapped[1], FONT_SUB, C_INK)


def render_scene_1(draw: ImageDraw.ImageDraw, p: float):
    # Left Card: RNN
    draw.rounded_rectangle([96, 150, 932, 875], radius=20, fill=C_SURFACE, outline=C_BORDER, width=2)
    draw.rounded_rectangle([128, 178, 330, 218], radius=12, fill=C_BLUE_SOFT, outline=C_BLUE, width=1)
    draw_centered_text(draw, 229, 198, "传统 RNN 路线", FONT_H3, C_BLUE)
    draw.text((128, 240), "纵向会循环推导，但横向必须逐字排队", font=FONT_H2, fill=C_INK)

    tokens = ["I", "arrived", "at", "the", "bank"]
    active_idx = int((p * 7.5) % len(tokens))
    for i, tok in enumerate(tokens):
        bx = 136 + i * 154
        by = 410
        is_act = i == active_idx
        fill = C_BLUE_SOFT if is_act else C_MUTED_BG
        border = C_BLUE if is_act else C_BORDER
        draw.rounded_rectangle([bx, by, bx + 124, by + 92], radius=12, fill=fill, outline=border, width=2)
        draw_centered_text(draw, bx + 62, by + 34, tok, FONT_H3, C_INK)
        draw_centered_text(draw, bx + 62, by + 68, f"step t={i+1}", FONT_SMALL, C_BLUE if is_act else C_INK_MUTED)
        if i < len(tokens) - 1:
            draw_arrow(draw, bx + 126, by + 46, bx + 152, by + 46, C_BLUE if is_act else C_INK_MUTED, width=3)

    ax = 136 + active_idx * 154 + 62
    draw.arc([ax - 35, 320, ax + 35, 405], start=180, end=360, fill=C_BLUE, width=3)
    draw_centered_text(draw, 514, 595, "串行依赖：必须算完第 t-1 个词，才能算第 t 个词", FONT_BODY, C_INK_SEC)
    draw.rounded_rectangle([148, 665, 880, 815], radius=14, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(draw, 514, 712, "优势：循环状态可做任意步递归推导与外推", FONT_H3, C_GREEN)
    draw_centered_text(draw, 514, 765, "痛点：无法利用 GPU 并行，长文本训练极慢", FONT_H3, C_RED)

    # Right Card: Standard Transformer
    draw.rounded_rectangle([988, 150, 1824, 875], radius=20, fill=C_SURFACE, outline=C_BORDER, width=2)
    draw.rounded_rectangle([1020, 178, 1290, 218], radius=12, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=1)
    draw_centered_text(draw, 1155, 198, "标准 Transformer 路线", FONT_H3, C_ACCENT)
    draw.text((1020, 240), "全句整排并行，但物理层数被死死锁住", font=FONT_H2, fill=C_INK)

    layer_y = [540, 440, 340]
    for li, ly in enumerate(layer_y):
        lbl = f"Layer {li+1}（独立权重 W_{li+1}）"
        draw.rounded_rectangle([1040, ly, 1772, ly + 68], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=2)
        draw_centered_text(draw, 1406, ly + 34, lbl, FONT_BODY, C_INK)
        if li < 2:
            for ti in range(5):
                tx = 1100 + ti * 152
                draw_arrow(draw, tx, ly, tx, ly - 30, C_ACCENT, width=2)

    if ease_out(min(1.0, p * 2.2)) > 0.1:
        draw.line([(1030, 308), (1782, 308)], fill=C_RED, width=5)
        draw.rounded_rectangle([1200, 282, 1612, 324], radius=10, fill=C_RED_SOFT, outline=C_RED, width=2)
        draw_centered_text(draw, 1406, 303, "固定深度上限（无法动态多想几轮）", FONT_SMALL, C_RED)

    draw.rounded_rectangle([1040, 665, 1772, 815], radius=14, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(draw, 1406, 712, "优势：所有词一步并行，GPU 吞吐起飞", FONT_H3, C_GREEN)
    draw_centered_text(draw, 1406, 765, "痛点：字符串复制、多步逻辑与外推反而败给 RNN", FONT_H3, C_RED)


def render_scene_2(draw: ImageDraw.ImageDraw, p: float):
    draw.rounded_rectangle([96, 140, 1824, 882], radius=22, fill=C_SURFACE, outline=C_BORDER, width=2)

    step = min(4, 1 + int(p * 4.0))
    sub_phase = int((p * 12.0) % 4)
    draw.text((132, 166), "Universal Transformer 内部网络与循环流程图 (Shared Block × T)", font=FONT_H2, fill=C_INK)

    # Left Column: Input Tokens + 2D Embedding Injection + State Summary
    draw.rounded_rectangle([128, 224, 636, 514], radius=16, fill=C_MUTED_BG, outline=C_BORDER, width=2)
    draw.text((156, 246), "参数复用与深度状态", font=FONT_H3, fill=C_ACCENT)
    stats = [
        ("物理权重规模", "恒定 1× Shared Block", C_GREEN),
        ("当前循环轮次", f"Loop Step t = {step} / 4", C_ACCENT),
        ("等效计算深度", f"{step} × (MHSA + FFN)", C_BLUE),
        ("二维步数信号", "PE(pos) 位置 + TE(t) 轮次", C_WARN),
    ]
    for si, (k, v, col) in enumerate(stats):
        sy = 294 + si * 52
        draw.rounded_rectangle([154, sy, 610, sy + 42], radius=10, fill=C_SURFACE, outline=C_BORDER, width=1)
        draw.text((170, sy + 10), k, font=FONT_SMALL, fill=C_INK_SEC)
        draw.text((346, sy + 9), v, font=FONT_MONO, fill=col)

    draw.rounded_rectangle([128, 550, 636, 636], radius=14, fill=C_BLUE_SOFT, outline=C_BLUE, width=2)
    draw_centered_text(draw, 382, 581, f"二维信号注入：PE(pos) + TE(t={step})", FONT_H3, C_BLUE)
    draw_centered_text(draw, 382, 613, "同时告知「词在何处」与「第几轮思考」", FONT_SMALL, C_INK_SEC)

    tokens = ["I", "arrived", "at", "bank", "river"]
    for i, tok in enumerate(tokens):
        tx = 132 + i * 102
        draw.rounded_rectangle([tx, 712, tx + 90, 788], radius=10, fill=C_MUTED_BG, outline=C_BORDER, width=2)
        draw_centered_text(draw, tx + 45, 750, tok, FONT_H3, C_INK)
        draw_arrow(draw, tx + 45, 710, tx + 45, 640, C_BLUE, width=2)
    draw_centered_text(draw, 382, 822, "横向整排并行输入（无 RNN 串行排队）", FONT_SMALL, C_INK_SEC)

    # Arrow from 2D Embedding to Layer Input H_in
    draw.line([(636, 593), (666, 593), (666, 257)], fill=C_BLUE, width=3)
    draw_arrow(draw, 666, 257, 738, 257, C_BLUE, width=3)

    # Center Flowchart: Layer-by-Layer Shared Block + ACT Decision
    draw.rounded_rectangle([740, 224, 1460, 288], radius=14, fill=C_BLUE_SOFT, outline=C_BLUE, width=2)
    draw_centered_text(draw, 1100, 256, f"输入状态 H_in = X^({step-1}) + PE(pos) + TE(t={step})", FONT_H3, C_INK)

    draw_arrow(draw, 1100, 288, 1100, 318, C_INK, width=3)

    # Shared Block container
    draw.rounded_rectangle([720, 318, 1480, 670], radius=18, fill=C_MUTED_BG, outline=C_ACCENT, width=3)
    draw.text((744, 330), f"Shared Transformer Block (权重共享循环中 t={step})", font=FONT_SMALL, fill=C_ACCENT)

    layers = [
        (362, 424, "Multi-Head Self-Attention (MHSA)", "全句 Token 两两并行交互 · 聚合全局上下文", sub_phase == 0, C_BLUE, C_BLUE_SOFT),
        (444, 492, "Add & LayerNorm (残差连接 + 层归一化)", "H_attn = LayerNorm(H_in + MHSA(H_in))", sub_phase == 1, C_INK_SEC, C_SURFACE),
        (512, 574, "Transition Function: 2-Layer FFN", "逐位置深度非线性变换 · 提炼特征表示", sub_phase == 2, C_ACCENT, C_ACCENT_SOFT),
        (594, 646, f"Add & LayerNorm -> 新状态 X^({step})", "H_out = LayerNorm(H_attn + FFN(H_attn))", sub_phase == 3, C_GREEN, C_GREEN_SOFT),
    ]
    for li, (y1, y2, title, desc, active, col, bg) in enumerate(layers):
        draw.rounded_rectangle(
            [748, y1, 1452, y2],
            radius=12,
            fill=bg if active else C_SURFACE,
            outline=col if active else C_BORDER,
            width=3 if active else 2,
        )
        draw_centered_text(draw, 1100, y1 + 20, title, FONT_H3 if (y2 - y1) >= 58 else FONT_BODY, col if active else C_INK)
        draw_centered_text(draw, 1100, y1 + (44 if (y2 - y1) >= 58 else 36), desc, FONT_SMALL, C_INK_SEC)
        if li < len(layers) - 1:
            draw_arrow(draw, 1100, y2, 1100, layers[li + 1][0], C_INK_SEC, width=2)

    draw_arrow(draw, 1100, 670, 1100, 702, C_INK, width=3)

    # ACT Halting Decision Diamond
    dcx, dcy = 1100, 768
    diamond = [(dcx, dcy - 64), (dcx + 190, dcy), (dcx, dcy + 64), (dcx - 190, dcy)]
    draw.polygon(diamond, fill=C_ACCENT_SOFT, outline=C_WARN, width=3)
    draw_centered_text(draw, dcx, dcy - 14, "ACT 门控决策", FONT_H3, C_WARN)
    draw_centered_text(draw, dcx, dcy + 16, "sum(p_t) >= 1 - eps ?", FONT_MONO, C_INK)

    # YES Branch (Left from diamond to Output Box)
    draw_arrow(draw, dcx - 190, dcy, 878, dcy, C_GREEN, width=3)
    draw.rounded_rectangle([668, 720, 876, 816], radius=14, fill=C_GREEN_SOFT, outline=C_GREEN, width=3)
    draw_centered_text(draw, 772, 752, "Yes: 早退停机", FONT_H3, C_GREEN)
    draw_centered_text(draw, 772, 788, "输出最终表示 Y_i", FONT_SMALL, C_INK)

    # NO Branch (Right loopback back to H_in)
    draw.line([(dcx + 190, dcy), (1648, dcy), (1648, 256)], fill=C_ACCENT, width=4)
    draw_arrow(draw, 1648, 256, 1464, 256, C_ACCENT, width=4)

    # Moving orange dot on loopback path
    loop_prog = (p * 3.5) % 1.0
    if loop_prog < 0.25:
        lx = (dcx + 190) + (1648 - (dcx + 190)) * (loop_prog / 0.25)
        ly = dcy
    elif loop_prog < 0.8:
        lx = 1648
        ly = dcy - (dcy - 256) * ((loop_prog - 0.25) / 0.55)
    else:
        lx = 1648 - (1648 - 1464) * ((loop_prog - 0.8) / 0.2)
        ly = 256
    draw.ellipse([lx - 10, ly - 10, lx + 10, ly + 10], fill=C_WARN, outline=C_INK, width=2)

    # Opaque card centered on vertical loopback line
    draw.rounded_rectangle([1514, 420, 1784, 548], radius=14, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 1649, 452, "No: 未达阈值", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 1649, 488, "t <- t + 1 回环迭代", FONT_MONO, C_INK)
    draw_centered_text(draw, 1649, 520, "仅未停机 Token 继续", FONT_SMALL, C_INK_SEC)


def render_scene_3(draw: ImageDraw.ImageDraw, p: float):
    draw.rounded_rectangle([96, 145, 1824, 878], radius=22, fill=C_SURFACE, outline=C_BORDER, width=2)

    cur_step = min(4, 1 + int(p * 4.2))
    draw.text((140, 176), "ACT 自适应计算时间：简单词早退省算力，歧义词多想几轮", font=FONT_H2, fill=C_INK)
    draw.rounded_rectangle([1440, 172, 1780, 220], radius=14, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 1610, 196, f"当前推理轮次：Step {cur_step} / 4", FONT_MONO, C_ACCENT)

    words = [
        ("I", 1, "简单代词"),
        ("arrived", 2, "常见动词"),
        ("at", 1, "介词"),
        ("the", 1, "冠词"),
        ("bank", 4, "歧义词!"),
        ("after", 1, "连词"),
        ("crossing", 3, "动作线索"),
        ("the", 1, "冠词"),
        ("river", 2, "核心语境"),
    ]

    bank_cx = 135 + 4 * 184 + 80
    cross_cx = 135 + 6 * 184 + 80
    river_cx = 135 + 8 * 184 + 80
    if cur_step >= 2:
        draw.arc([bank_cx, 295, cross_cx, 435], start=185, end=355, fill=C_BLUE, width=4)
        draw.arc([bank_cx, 260, river_cx, 445], start=185, end=355, fill=C_ACCENT, width=5)
        lbl_cx = (bank_cx + river_cx) / 2
        draw.rounded_rectangle([lbl_cx - 210, 224, lbl_cx + 210, 264], radius=12, fill=C_SURFACE, outline=C_ACCENT, width=2)
        draw_centered_text(draw, lbl_cx, 244, "Attention 关联：bank <-> crossing / river", FONT_H3, C_ACCENT)

    for i, (w_txt, target_steps, role) in enumerate(words):
        x = 135 + i * 184
        y = 395
        done = cur_step >= target_steps
        is_bank = w_txt == "bank"
        if is_bank and not done:
            border, bg, badge_c = C_ACCENT, C_ACCENT_SOFT, C_ACCENT
        elif done:
            border, bg, badge_c = C_GREEN, C_GREEN_SOFT, C_GREEN
        else:
            border, bg, badge_c = C_BLUE, C_BLUE_SOFT, C_BLUE

        draw.rounded_rectangle([x, y, x + 160, y + 116], radius=14, fill=bg, outline=border, width=3 if is_bank else 2)
        draw_centered_text(draw, x + 80, y + 36, w_txt, FONT_H2 if is_bank else FONT_H3, C_INK)
        draw_centered_text(draw, x + 80, y + 72, role, FONT_SMALL, C_INK_SEC)
        status_txt = f"已停机 ({target_steps}轮)" if done else f"思考中 t={cur_step}"
        draw_centered_text(draw, x + 80, y + 98, status_txt, FONT_SMALL, badge_c)

        progress_ratio = min(1.0, cur_step / target_steps)
        draw.rounded_rectangle([x + 12, y + 132, x + 148, y + 148], radius=6, fill=C_MUTED_BG)
        bar_w = int(136 * progress_ratio)
        draw.rounded_rectangle([x + 12, y + 132, x + 12 + bar_w, y + 148], radius=6, fill=badge_c)
        draw_centered_text(draw, x + 80, y + 170, f"{int(progress_ratio*100)}%", FONT_MONO, badge_c)

    draw.rounded_rectangle([160, 625, 1760, 825], radius=16, fill=C_MUTED_BG, outline=C_BORDER, width=2)
    if cur_step < 4:
        draw_centered_text(
            draw,
            960,
            692,
            "简单词（I / at / the）在第 1 轮已达停机阈值，提前退出循环不再浪费算力；",
            FONT_H3,
            C_GREEN,
        )
        draw_centered_text(
            draw,
            960,
            756,
            "歧义词 bank 停在循环核里继续迭代，不断向 river 与 crossing 收集线索...",
            FONT_H3,
            C_ACCENT,
        )
    else:
        draw_centered_text(
            draw,
            960,
            692,
            "经过 4 轮深层循环，bank 置信度跨过阈值并停机：bank =「河岸」（而非「银行」）",
            FONT_H2,
            C_GREEN,
        )
        draw_centered_text(
            draw,
            960,
            758,
            "停机条件：累计停机概率 sum(p_t) >= 1 - eps ｜ 按词难度动态分配算力",
            FONT_H3,
            C_INK_SEC,
        )


def render_scene_4(draw: ImageDraw.ImageDraw, p: float):
    # Left Panel: Verbatim Paper Benchmark Scorecard (Tables 1, 3, 4, 7 of arXiv:1807.03819)
    draw.rounded_rectangle([96, 146, 1020, 880], radius=20, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw.rounded_rectangle([130, 176, 480, 218], radius=12, fill=C_BLUE_SOFT, outline=C_BLUE, width=1)
    draw_centered_text(draw, 305, 197, "原论文真实指标对比 (ICLR 2019)", FONT_H3, C_BLUE)
    draw.text((130, 238), "同参比拼：Universal Transformer 全面胜出", font=FONT_H2, fill=C_INK)

    # Table Header
    draw.rounded_rectangle([130, 294, 986, 344], radius=10, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw.text((152, 309), "评测基准 / 任务", font=FONT_H3, fill=C_INK_SEC)
    draw.text((512, 309), "标准 Transformer", font=FONT_H3, fill=C_RED)
    draw.text((748, 309), "UT + ACT (本文)", font=FONT_H3, fill=C_GREEN)

    metrics = [
        ("WMT14 英德翻译 (BLEU ^)", "同参模型对比", "28.0", "28.9 (+0.9)", 0.05),
        ("bAbI 20题联合错误率 (v)", "10K样本 (20任务)", "22.1% (12/20挂)", "0.29% (0/20全过)", 0.22),
        ("LAMBADA 阅读理解准确率", "捕捉远距上下文", "39.88% (PPL 7321)", "56.25% (PPL 142)", 0.40),
        ("10x长度外推 (40 -> 400)", "Copy / Reverse", "53% / 13%", "91% / 96%", 0.58),
    ]
    for mi, (mname, msub, std_v, ut_v, thresh) in enumerate(metrics):
        ry1 = 358 + mi * 124
        ry2 = ry1 + 108
        vis = p >= thresh
        draw.rounded_rectangle([130, ry1, 986, ry2], radius=14, fill=C_MUTED_BG, outline=C_GREEN if vis else C_BORDER, width=2)
        draw.text((152, ry1 + 20), mname, font=FONT_H3, fill=C_INK if vis else C_INK_MUTED)
        draw.text((152, ry1 + 58), msub, font=FONT_SMALL, fill=C_INK_SEC if vis else C_INK_MUTED)
        draw.text((512, ry1 + 38), std_v, font=FONT_MONO, fill=C_RED if vis else C_INK_MUTED)
        draw.text((748, ry1 + 38), ut_v, font=FONT_MONO, fill=C_GREEN if vis else C_INK_MUTED)

    # Right Panel: Ablation Study + Limitations
    draw.rounded_rectangle([1050, 146, 1824, 880], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw.rounded_rectangle([1084, 176, 1430, 218], radius=12, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=1)
    draw_centered_text(draw, 1257, 197, "消融实验与诚实局限性", FONT_H3, C_ACCENT)
    draw.text((1084, 238), "为什么不能只循环固定步数？", font=FONT_H2, fill=C_INK)

    # Top Subcard: LAMBADA PPL Ablation Bars
    draw.rounded_rectangle([1084, 294, 1790, 622], radius=16, fill=C_MUTED_BG, outline=C_BORDER, width=2)
    draw.text((1110, 314), "LAMBADA 语言建模困惑度 PPL (越低越好)", font=FONT_H3, fill=C_INK)
    ab_rows = [
        ("标准 Transformer (不循环)", "7321 (直接崩溃)", 0.96, C_RED),
        ("UT 固定循环 6 步", "319", 0.56, C_WARN),
        ("UT 固定循环 8 步", "202", 0.42, C_BLUE),
        ("UT + ACT 动态早退", "142 (最佳 SOTA!)", 0.30, C_GREEN),
    ]
    anim = ease_out(min(1.0, p * 1.4))
    for ai, (aname, aval, bar_r, acol) in enumerate(ab_rows):
        ay = 360 + ai * 62
        draw.text((1110, ay), aname, font=FONT_SMALL, fill=C_INK)
        draw.rounded_rectangle([1385, ay + 2, 1615, ay + 22], radius=6, fill=C_SURFACE)
        bw = max(10, int(230 * bar_r * anim))
        draw.rounded_rectangle([1385, ay + 2, 1385 + bw, ay + 22], radius=6, fill=acol)
        draw.text((1628, ay), aval, font=FONT_MONO, fill=acol)

    # Bottom Subcard: Theoretical Significance & Honest Limitations
    draw.rounded_rectangle([1084, 646, 1790, 848], radius=16, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=2)
    draw.text((1110, 668), "论文贡献与诚实局限性 (Limitations)", font=FONT_H3, fill=C_ACCENT)
    draw.text((1110, 708), "+ 突破：合理假设下具备图灵完备性，按词动态分配算力", font=FONT_BODY, fill=C_GREEN)
    draw.text((1110, 748), "- 局限 1：循环步数增加会拉长串行耗时，且难并行训练", font=FONT_BODY, fill=C_INK)
    draw.text((1110, 788), "- 局限 2：每个新任务仍需重新训练全部共享权重", font=FONT_BODY, fill=C_WARN)


def render_scene_5(draw: ImageDraw.ImageDraw, p: float):
    # Top Compact Summary Banner
    draw.rounded_rectangle([110, 148, 1810, 316], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=3)
    draw_centered_text(draw, 960, 190, "EP.01 小结 · Universal Transformers (arXiv:1807.03819)", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 960, 240, "横向全句并行  ×  纵向权重循环  ×  ACT 动态早退", FONT_TITLE, C_INK)
    draw_centered_text(
        draw,
        960,
        286,
        "用共享权重打开「沿深度反复思考」的大门 — 下集 (EP.02) 看循环 Transformer 如何直接充当可编程计算机",
        FONT_BODY,
        C_BLUE,
    )

    # 3-Way Baseline Comparison Table
    tx1, ty1, tx2, ty2 = 110, 344, 1810, 782
    draw.rounded_rectangle([tx1, ty1, tx2, ty2], radius=18, fill=C_SURFACE, outline=C_BORDER, width=2)

    cols = [
        (110, 370, "对比维度", C_MUTED_BG, C_INK_SEC),
        (370, 820, "传统 RNN", C_MUTED_BG, C_BLUE),
        (820, 1290, "标准 Transformer (2017)", C_MUTED_BG, C_WARN),
        (1290, 1810, "Universal Transformer (2018, EP.01)", C_ACCENT_SOFT, C_ACCENT),
    ]
    # Header row
    hy1, hy2 = 344, 416
    for cx1, cx2, title, bg, col in cols:
        draw.rectangle([cx1 + 1, hy1 + 1, cx2 - 1, hy2], fill=bg)
        draw_centered_text(draw, (cx1 + cx2) / 2, (hy1 + hy2) / 2, title, FONT_H3, col)
    draw.line([(tx1, hy2), (tx2, hy2)], fill=C_BORDER, width=2)

    rows = [
        ("横向并行性", "逐字串行 O(N) 排队\n长句训练极慢", "全句并行 O(1) 步\nGPU 吞吐极高", "继承全句并行 Self-Attention\n所有词同轮同步更新", 0.05),
        ("纵向参数与深度", "单步递归权重共享\n可随步长动态展开", "L 层独立权重\n深度与参数量被死锁", "1 份 Shared Block 循环 T 轮\n加 PE(pos)+TE(t) 参数恒定", 0.22),
        ("算力分配与早退", "按序列长度逐步推进\n难以跳跃早退", "无论难易一律跑完 L 层\n无法按词动态停机", "ACT 门控机制 sum(p_t)>=1-eps\nLAMBADA PPL 从 319 降至 142", 0.40),
        ("实测战绩与局限", "图灵完备但串行难扩\nLAMBADA PPL 5174", "bAbI 22.1% 错 / Reverse 13%\n深度固定无法胜任算法题", "bAbI 0.29% / Reverse 96%\n但换新任务仍需重新训练", 0.58),
    ]

    row_h = (ty2 - hy2) / len(rows)
    for ri, (dim, r_rnn, r_tf, r_ut, thresh) in enumerate(rows):
        ry1 = int(hy2 + ri * row_h)
        ry2 = int(hy2 + (ri + 1) * row_h)
        if ri > 0:
            draw.line([(tx1, ry1), (tx2, ry1)], fill=C_BORDER, width=1)
        vis = p >= thresh
        # Highlight UT column softly
        draw.rectangle([1291, ry1 + 1, 1808, ry2 - 1], fill=(34, 29, 32) if vis else C_SURFACE)

        draw_centered_text(draw, (110 + 370) / 2, (ry1 + ry2) / 2, dim, FONT_H3, C_INK if vis else C_INK_MUTED)
        cells = [
            (370, 820, r_rnn, C_INK_SEC if vis else C_INK_MUTED),
            (820, 1290, r_tf, C_INK_SEC if vis else C_INK_MUTED),
            (1290, 1810, r_ut, C_GREEN if (vis and ri >= 2) else (C_INK if vis else C_INK_MUTED)),
        ]
        for cx1, cx2, txt, col in cells:
            lines = txt.split("\n")
            cy_mid = (ry1 + ry2) / 2
            for li, ln in enumerate(lines):
                draw_centered_text(draw, (cx1 + cx2) / 2, cy_mid - 15 + li * 30, ln, FONT_BODY, col)

    # Vertical column dividers + Highlight border around UT col
    for cx1, cx2, _, _, _ in cols[1:]:
        draw.line([(cx1, ty1), (cx1, ty2)], fill=C_BORDER, width=2)
    draw.rounded_rectangle([1290, ty1, 1810, ty2], radius=12, fill=None, outline=C_ACCENT, width=3)

    draw.rounded_rectangle([110, 804, 1810, 872], radius=14, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(
        draw,
        960,
        838,
        "局限与衔接：EP.01 换新任务仍需重新训练 -> 下集 (EP.02) 看 9-13 层冻结权重如何充当可编程计算机！",
        FONT_BODY,
        C_INK_SEC,
    )


SCENE_RENDERERS = {
    1: render_scene_1,
    2: render_scene_2,
    3: render_scene_3,
    4: render_scene_4,
    5: render_scene_5,
}


def _render_batch(args):
    batch_indices, chapters, total_dur, qc_targets = args
    results = []
    qc_outputs = []
    for f_idx in batch_indices:
        gt = f_idx / FPS
        ch = chapters[-1]
        for c in chapters:
            if gt < c["start"] + c["duration"] + PAUSE_BETWEEN_SCENES:
                ch = c
                break
        local_t = max(0.0, gt - ch["start"])
        p = min(1.0, local_t / max(0.1, ch["duration"]))

        subtitle = ch["lines"][-1]["text"]
        for ln in ch["lines"]:
            if local_t <= ln["end"]:
                subtitle = ln["text"]
                break

        img = Image.new("RGB", (W, H), C_BG)
        draw = ImageDraw.Draw(img)
        SCENE_RENDERERS[ch["id"]](draw, p)
        draw_chrome(draw, ch, gt, total_dur, subtitle)

        raw = img.tobytes()
        results.append(raw)

        # Check if this frame hits a QC target
        for cid, target_f in qc_targets.items():
            if f_idx == target_f:
                qc_outputs.append((cid, raw))
    return results, qc_outputs


def render_video(chapters: list, master_wav: Path, total_dur: float):
    out_mp4 = MEDIA_DIR / "universal_transformer_explainer.mp4"
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(master_wav),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(out_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    total_frames = int(math.ceil(total_dur * FPS))
    qc_targets = {c["id"]: min(total_frames - 1, int((c["start"] + c["duration"] * 0.74) * FPS)) for c in chapters}

    batch_size = 48
    batches = [
        (list(range(start, min(total_frames, start + batch_size))), chapters, total_dur, qc_targets)
        for start in range(0, total_frames, batch_size)
    ]

    workers = min(6, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for frames_raw, qc_list in pool.map(_render_batch, batches):
            for raw in frames_raw:
                proc.stdin.write(raw)
            for cid, qc_raw in qc_list:
                qc_img = Image.frombytes("RGB", (W, H), qc_raw)
                qc_img.save(f"/tmp/ut_qc_scene{cid}.png")

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_out}")
    return out_mp4


def main():
    chapters_json = MEDIA_DIR / "chapters.json"
    if "--reuse-audio" in sys.argv and chapters_json.exists():
        chapters, master_wav, total_dur = rebuild_master_from_existing()
    else:
        chapters, master_wav, total_dur = build_audio()
        with open(chapters_json, "w", encoding="utf-8") as f:
            json.dump({"totalDuration": round(total_dur, 3), "chapters": chapters}, f, ensure_ascii=False, indent=2)
    out_mp4 = render_video(chapters, master_wav, total_dur)
    print(json.dumps({"mp4": str(out_mp4), "totalDuration": round(total_dur, 2), "chapters": [{"id": c["id"], "start": c["start"], "duration": c["duration"]} for c in chapters]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
