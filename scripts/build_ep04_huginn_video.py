#!/usr/bin/env python3
"""
EP.04: Scaling up Test-Time Compute with Latent Reasoning (Huginn-3.5B, Geiping et al., Feb 2025, arXiv:2502.05171)
Generates Chinese narration audio (ep04_seg_01..ep04_seg_05.mp3), media/ep04_chapters.json,
and media/ep04_huginn_latent_reasoning.mp4 using parallel Pillow rendering + ffmpeg.
Explicitly connects EP.01 -> EP.02 -> EP.03 -> EP.04, featuring Prelude-Recurrent-Coda architecture,
LogNormal-Poisson + Truncated BPTT + KL Early-Exit / KV Compression flowcharts, and verbatim benchmarks.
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
        "title": "衔接前三集：Loop 架构终于迈向 3.5B 通用大模型！",
        "lines": [
            "欢迎来到 Loop 架构系列第四集！前三集我们走完了奠基三部曲：2018 年的 Universal Transformer、2023 年的手工可编程机，以及 2025 年初的小规模长度外推。",
            "但大家最关心的问题来了：循环深度能走出算法玩具题，真正预训练成几十亿参数的通用大语言模型吗？",
            "2025 年 2 月，马里兰大学等团队发布了里程碑工作 Huginn-3.5B，在 8000 亿 Token 上从零预训练，彻底把循环思考搬进了大模型！",
            "它不靠在草稿纸上写几千字思维链 CoT，而是像人类打腹稿一样，在连续隐空间里反复思考，用 3.5B 物理参数在推理时等效跑出 50B 级别的计算量！",
        ],
    },
    {
        "id": 2,
        "badge": "02 / 05",
        "title": "核心架构：「前奏 + 循环主歌 + 尾声」8 层展开 132 层！",
        "lines": [
            "Huginn 的网络架构起了一个极具音乐感的名字：前奏 Prelude、循环主歌 Recurrent Core 和尾声 Coda。",
            "全模型其实只有 8 个真实物理层，隐藏维度 5280、55 个注意力头：最前面 2 层前奏把输入文字编码成上下文特征 e；",
            "中间 4 层共享循环核从随机高斯噪声出发，每轮都通过线性 Adapter 把原题特征 e 注入进来防止遗忘，并加上 Sandwich RMSNorm 防止超深循环塌缩；",
            "循环 r 轮后再过 2 层尾声解码输出。算一笔惊人账：当推理循环 32 轮时，这 8 个物理层瞬间展开出 2 加 4 乘 32 加 2、整整 132 层的超深计算链！",
        ],
    },
    {
        "id": 3,
        "badge": "03 / 05",
        "title": "训练排雷与推理双流程图：怎么稳训 3.5B？推理怎么省显存？",
        "lines": [
            "把循环模型放大到 3.5B 远非易事，论文公开了极其宝贵的训练与推理流程图。",
            "训练上有两大工程杀器：第一，每步用重尾的对数正态泊松分布随机抽循环次数 r（均值 32），逼模型在任意深度都能作答；第二，采用截断反向传播，只反传最后 k 等于 8 轮，让显存开销彻底恒定！",
            "论文还坦诚复盘了 Bad Run 1 踩坑实录：大尺度下普通 RMSNorm 加简单残差相加会导致表征塌缩、所有词向量趋同，换成带参 Sandwich Norm 和线性 Adapter 才彻底跑稳。",
            "到了推理期玩法更灵活：既能调大 r 换精度，也能靠 KL 散度小于 5e-4 按词早退，甚至只缓存最后 4 轮 KV Cache，在省显存的同时 MT-Bench 反而涨到 5.86！",
        ],
    },
    {
        "id": 4,
        "badge": "04 / 05",
        "title": "论文真实成绩单：测试时算力越循环越强 + 跨级挑战 7B！",
        "lines": [
            "来看 Huginn-3.5B 实打实的基准成绩单。首先是测试时循环扩展曲线：完全同一个模型，把推理循环 r 从 4 步拉到 32 步，ARC-E 从 49.1% 飙升到 69.9%，HellaSwag 猛涨 21.7 个点！",
            "第二看同数据公平对照：同样只训 1800 亿 Token，固定深度非循环基线在 GSM8K 数学上只有 2.2%，而 Huginn 循环 32 步拿到 10.24%，将近五倍领先！",
            "训完 8000 亿 Token 后，3.5B 的 Huginn 在数学和代码上直接越级挑战 7B 大模型：GSM8K CoT 拿到 42.08%、Minerva MATH 12.58% 超过 OLMo-7B 两倍多，HumanEval 代码 23.17% 也赢过 OLMo-7B！",
            "更有意思的是开卷闭卷对照 OpenBookQA：闭卷 38.2% 略逊 7B，但一给背景事实立刻暴涨 11 个点到 49.2%——说明它推理极强，只是 3.5B 参数记住的冷知识偏少。",
        ],
    },
    {
        "id": 5,
        "badge": "05 / 05",
        "title": "局限性与四集大串联：从 2018 奠基到 2025 大规模 LoopLM",
        "lines": [
            "最后客观看 Huginn 的局限性：它仍是 8000 亿 Token 规模的概念验证，闭卷常识记忆不如 4 万亿数据训出的 7B 大模型，而且隐空间思考不像文字 CoT 那样直观可读。",
            "但也正因为 Huginn 跑通了大规模预训练，整个 Loop Model 才真正跨过临界点：从 EP.01 提出循环思路、EP.02 证明可编程上限、EP.03 打通长度外推，到今天 EP.04 落地 3.5B 通用大模型！",
            "这也直接开启了 2025 下半年到 2026 年的 Ouro、Pangu-Embedded 等新一代规模化 LoopLM 浪潮。",
            "你可以在下方互动课件里亲自拖动推理循环步数 r，观察有效深度与各项真实指标如何一路飙升！",
        ],
    },
]

# Worker-local fonts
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
    tmp_dir = Path(tempfile.mkdtemp(prefix="ut_ep04_tts_"))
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
        seg_wav = tmp_dir / f"ep04_seg_0{scene['id']}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "pcm_s16le", str(seg_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        seg_mp3 = MEDIA_DIR / f"ep04_seg_0{scene['id']}.mp3"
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
                "audioFile": f"./media/ep04_seg_0{scene['id']}.mp3",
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
    master_wav = tmp_dir / "ep04_master_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(full_concat), "-c:a", "pcm_s16le", str(master_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    total_dur = ffprobe_duration(master_wav)
    return chapters_meta, master_wav, total_dur


def rebuild_master_from_existing():
    chapters_json = MEDIA_DIR / "ep04_chapters.json"
    with open(chapters_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    chapters = data["chapters"]
    tmp_dir = Path(tempfile.mkdtemp(prefix="ut_ep04_rebuild_"))
    silence_wav = tmp_dir / "silence_gap.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", str(PAUSE_BETWEEN_SCENES), str(silence_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    full_inputs = []
    for idx, ch in enumerate(chapters):
        mp3_path = BASE_DIR / ch["audioFile"].lstrip("./")
        wav_path = tmp_dir / f"seg_{ch['id']}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(mp3_path), "-ar", "44100", "-ac", "1", str(wav_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        full_inputs.append(wav_path)
        if idx < len(chapters) - 1:
            full_inputs.append(silence_wav)
    concat_txt = tmp_dir / "full_concat.txt"
    with open(concat_txt, "w") as f:
        for p in full_inputs:
            f.write(f"file '{p}'\n")
    master_wav = tmp_dir / "ep04_master_audio.wav"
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
    draw.rounded_rectangle([72, 32, 192, 82], radius=25, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 132, 57, ch["badge"], FONT_MONO, C_ACCENT)
    draw.text((216, 38), ch["title"], font=FONT_TITLE, fill=C_INK)

    # EP.04 badge top right
    draw.rounded_rectangle([W - 472, 34, W - 72, 80], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(draw, W - 272, 57, "EP.04 · Huginn-3.5B Latent Reasoning (2025)", FONT_SMALL, C_INK_SEC)

    # Top progress bar
    draw.rounded_rectangle([72, 98, W - 72, 105], radius=4, fill=C_MUTED_BG)
    pw = int((W - 144) * max(0.01, min(1.0, global_t / total_dur)))
    draw.rounded_rectangle([72, 98, 72 + pw, 105], radius=4, fill=C_ACCENT)

    # Bottom Subtitle Pill
    draw.rounded_rectangle([130, 928, W - 130, 1044], radius=18, fill=C_SURFACE, outline=C_BORDER, width=2)
    if subtitle:
        wrapped = wrap_text_by_width(draw, subtitle, FONT_SUB, W - 300)
        if len(wrapped) == 1:
            draw_centered_text(draw, W / 2, 986, wrapped[0], FONT_SUB, C_INK)
        else:
            draw_centered_text(draw, W / 2, 964, wrapped[0], FONT_SUB, C_INK)
            draw_centered_text(draw, W / 2, 1008, wrapped[1], FONT_SUB, C_INK)


def render_scene_1(draw: ImageDraw.ImageDraw, p: float):
    # Left Panel: 4-Episode Timeline Bridge
    draw.rounded_rectangle([96, 140, 960, 886], radius=20, fill=C_SURFACE, outline=C_BORDER, width=2)
    draw.text((130, 168), "系列演进：从算法理论迈向 3.5B 通用大模型", font=FONT_H2, fill=C_INK)

    timeline = [
        ("EP.01 · Universal TF (2018)", "提出共享循环 + ACT 早退（逐任务训练）", C_BLUE, C_BLUE_SOFT, 0.0),
        ("EP.02 · Programmable (2023)", "9–13 层手工权重证明等效通用 CPU", C_WARN, C_MUTED_BG, 0.16),
        ("EP.03 · Length Gen (2025.01)", "1–4 层浅核端到端学会百位长度外推", C_BLUE, C_BLUE_SOFT, 0.32),
        ("EP.04 · Huginn-3.5B (2025.02)", "3.5B 物理参数 x 800B Tokens 通用 LLM!", C_ACCENT, C_ACCENT_SOFT, 0.48),
    ]
    for i, (tt, td, col, bg, thresh) in enumerate(timeline):
        y1 = 228 + i * 160
        y2 = y1 + 122
        vis = p >= thresh
        is_last = i == 3
        draw.rounded_rectangle(
            [130, y1, 926, y2],
            radius=16,
            fill=bg if (vis and is_last) else C_MUTED_BG,
            outline=col if vis else C_BORDER,
            width=3 if (vis and is_last) else 2,
        )
        draw.text((156, y1 + 20), tt, font=FONT_H3, fill=col if vis else C_INK_MUTED)
        draw.text((156, y1 + 64), td, font=FONT_BODY, fill=C_INK if vis else C_INK_MUTED)
        if i < 3:
            draw_arrow(draw, 528, y2 + 4, 528, y2 + 34, col if vis else C_BORDER, width=3)

    # Right Panel: Explicit CoT vs Continuous Latent Reasoning ("打腹稿")
    draw.rounded_rectangle([990, 140, 1824, 886], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw.rounded_rectangle([1024, 172, 1380, 214], radius=12, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=1)
    draw_centered_text(draw, 1202, 193, "核心直觉 · 隐空间打腹稿", FONT_H3, C_ACCENT)
    draw.text((1024, 234), "显式 CoT 草稿纸 vs 连续隐空间反复思考", font=FONT_H2, fill=C_INK)

    # Subcard A: Explicit CoT
    draw.rounded_rectangle([1024, 294, 1790, 514], radius=16, fill=C_RED_SOFT, outline=C_RED, width=2)
    draw.text((1050, 314), "主流路线：显式思维链 CoT（在草稿纸上逐字写出）", font=FONT_H3, fill=C_RED)
    cot_lines = [
        "- 每思考 1 步都要吐出自然语言 Token，延迟与上下文飙升",
        "- 强烈依赖专门的推理轨迹微调 / RL 后训练数据",
        "- 许多空间、数值与并行推理难以流畅写成大白话",
    ]
    for li, ln in enumerate(cot_lines):
        draw.text((1050, 360 + li * 42), ln, font=FONT_BODY, fill=C_INK)

    # Subcard B: Huginn Latent Reasoning
    draw.rounded_rectangle([1024, 540, 1790, 852], radius=16, fill=C_GREEN_SOFT, outline=C_GREEN, width=3)
    draw.text((1050, 562), "Huginn 路线：连续隐空间思考（大脑静默打腹稿）", font=FONT_H3, fill=C_GREEN)
    hug_lines = [
        "+ 在说出第 1 个字之前，隐状态已经在核心块里迭代 r 轮",
        "+ 无需特化 CoT 训练语料：800B 常规预训练直接习得",
        "+ 按难度动态调 r：用 3.5B 显存跑出等效 ~50B 参数算力！",
    ]
    for li, ln in enumerate(hug_lines):
        draw.text((1050, 610 + li * 44), ln, font=FONT_BODY, fill=C_INK)

    # Bottom metric pills
    pills = [("物理参数: 3.5B", C_BLUE), ("预训练: 800B Tokens", C_ACCENT), ("最高等效算力: ~50B", C_GREEN)]
    for pi, (ptxt, pcol) in enumerate(pills):
        px1 = 1050 + pi * 244
        draw.rounded_rectangle([px1, 766, px1 + 226, 822], radius=12, fill=C_SURFACE, outline=pcol, width=2)
        draw_centered_text(draw, px1 + 113, 794, ptxt, FONT_MONO, pcol)


def render_scene_2(draw: ImageDraw.ImageDraw, p: float):
    # Concrete Architecture Diagram: Prelude (2L) -> Recurrent Core (4L x r) -> Coda (2L)
    draw.rounded_rectangle([96, 138, 1824, 888], radius=22, fill=C_SURFACE, outline=C_BORDER, width=2)
    r_step = [4, 8, 16, 32][min(3, int(p * 4.0))]
    eff_depth = 2 + 4 * r_step + 2
    draw.text((130, 164), f"Huginn-3.5B 具体架构图：仅 8 个物理层 -> 当 r={r_step} 时展开为 {eff_depth} 层超深网络！", font=FONT_H2, fill=C_INK)

    # 1. Input Token & Prelude P (2 Layers)
    draw.rounded_rectangle([130, 290, 446, 594], radius=18, fill=C_BLUE_SOFT, outline=C_BLUE, width=2)
    draw_centered_text(draw, 288, 330, "1. Prelude 前奏块 P", FONT_H3, C_BLUE)
    draw_centered_text(draw, 288, 370, "2 个独立 Transformer 层", FONT_BODY, C_INK)
    draw.rounded_rectangle([156, 408, 420, 566], radius=12, fill=C_SURFACE, outline=C_BLUE, width=1)
    draw_centered_text(draw, 288, 444, "输入 Token x -> Embed", FONT_BODY, C_INK_SEC)
    draw_centered_text(draw, 288, 488, "编码生成特征 e", FONT_MONO, C_BLUE)
    draw_centered_text(draw, 288, 532, "仅执行 1 次 (不循环)", FONT_SMALL, C_INK_MUTED)

    # Injection arrow from Prelude e to Adapter inside Recurrent Core
    draw_arrow(draw, 448, 440, 566, 440, C_WARN, width=4)
    draw.rounded_rectangle([454, 386, 558, 424], radius=8, fill=C_SURFACE, outline=C_WARN, width=1)
    draw_centered_text(draw, 506, 405, "注入 e", FONT_MONO, C_WARN)

    # Random Init s_0 below injection
    draw.rounded_rectangle([130, 636, 446, 756], radius=14, fill=C_MUTED_BG, outline=C_BORDER, width=2)
    draw_centered_text(draw, 288, 676, "初始隐状态 s_0", FONT_H3, C_INK)
    draw_centered_text(draw, 288, 718, "从高斯噪声 N(0, sigma^2) 采样", FONT_SMALL, C_INK_SEC)
    draw.line([(448, 696), (510, 696), (510, 466)], fill=C_INK_SEC, width=3)
    draw_arrow(draw, 510, 466, 566, 466, C_INK_SEC, width=3)

    # 2. Center Recurrent Core R (4 Shared Layers + Adapter + Sandwich Norm)
    draw.rounded_rectangle([570, 228, 1296, 766], radius=20, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=3)
    draw_centered_text(draw, 933, 266, f"2. Recurrent Core 循环主歌块 R (4 共享层 · 循环 r = {r_step})", FONT_H3, C_ACCENT)

    core_blocks = [
        (304, 396, "Linear Adapter A(s_{i-1}, e)", "拼接当前隐状态与前奏输入特征 e 并线性投影（防遗忘）", C_WARN, C_MUTED_BG),
        (414, 526, "4 × Transformer Block (共享权重反复迭代)", "55 Attention Heads (head=96) + MLP(17920), d=5280", C_ACCENT, C_SURFACE),
        (544, 636, "Sandwich RMSNorm 护栏 (Pre + Post 双重归一化)", "防止超深循环百层后各 Token 表征同质化塌缩！", C_GREEN, C_GREEN_SOFT),
        (654, 738, f"输出当前轮状态 s_{r_step} (循环中)", "支持弹性调整 r 或每轮 KL 早退判断", C_BLUE, C_BLUE_SOFT),
    ]
    for ci, (cy1, cy2, ct, cd, ccol, cbg) in enumerate(core_blocks):
        draw.rounded_rectangle([606, cy1, 1260, cy2], radius=14, fill=cbg, outline=ccol, width=2)
        draw_centered_text(draw, 933, cy1 + 30, ct, FONT_H3, ccol)
        draw_centered_text(draw, 933, cy1 + 64, cd, FONT_SMALL, C_INK)
        if ci < len(core_blocks) - 1:
            draw_arrow(draw, 933, cy2, 933, core_blocks[ci + 1][0], C_INK_SEC, width=2)

    # Loopback wire on right/top of Recurrent Core
    draw.line([(1260, 696), (1346, 696), (1346, 350)], fill=C_ACCENT, width=4)
    draw_arrow(draw, 1346, 350, 1264, 350, C_ACCENT, width=4)
    lp = (p * 3.8) % 1.0
    if lp < 0.2:
        lx, ly = 1260 + 86 * (lp / 0.2), 696
    elif lp < 0.8:
        lx, ly = 1346, 696 - 346 * ((lp - 0.2) / 0.6)
    else:
        lx, ly = 1346 - 82 * ((lp - 0.8) / 0.2), 350
    draw.ellipse([lx - 10, ly - 10, lx + 10, ly + 10], fill=C_WARN, outline=C_INK, width=2)
    draw.rounded_rectangle([1276, 470, 1412, 560], radius=12, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 1344, 496, "Loop R", FONT_MONO, C_ACCENT)
    draw_centered_text(draw, 1344, 530, f"r = {r_step} 轮", FONT_SMALL, C_INK)

    # Arrow from Recurrent Core to Coda C
    draw_arrow(draw, 1296, 696, 1446, 696, C_GREEN, width=4)

    # 3. Coda C (2 Layers + LM Head)
    draw.rounded_rectangle([1450, 290, 1790, 756], radius=18, fill=C_GREEN_SOFT, outline=C_GREEN, width=2)
    draw_centered_text(draw, 1620, 332, "3. Coda 尾声块 C", FONT_H3, C_GREEN)
    draw_centered_text(draw, 1620, 372, "2 个独立层 + 解码头", FONT_BODY, C_INK)
    draw.rounded_rectangle([1476, 412, 1764, 580], radius=12, fill=C_SURFACE, outline=C_GREEN, width=1)
    draw_centered_text(draw, 1620, 456, "接收收敛态 s_r", FONT_BODY, C_INK_SEC)
    draw_centered_text(draw, 1620, 502, "Softmax -> Next Token", FONT_MONO, C_GREEN)
    draw_centered_text(draw, 1620, 546, "仅执行 1 次收尾输出", FONT_SMALL, C_INK_MUTED)
    draw.rounded_rectangle([1476, 608, 1764, 728], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(draw, 1620, 646, "当前有效计算深度:", FONT_SMALL, C_INK_SEC)
    draw_centered_text(draw, 1620, 688, f"2 + 4×{r_step} + 2 = {eff_depth} 层", FONT_H3, C_ACCENT)

    # Bottom Spec Strip
    draw.rounded_rectangle([130, 790, 1790, 862], radius=14, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(
        draw,
        960,
        826,
        "实数账本：隐藏维 d=5280 | 55头 (head=96) | MLP=17920 | 仅 8 实层 -> r=32 展开 132 层 | 最高等效 ~50B 算力",
        FONT_BODY,
        C_INK,
    )


def render_scene_3(draw: ImageDraw.ImageDraw, p: float):
    # Left Card: Training Flowchart + Bad Run 1 Pitfall | Right Card: Inference Flowchart + KV Compression
    draw.rounded_rectangle([96, 138, 938, 888], radius=22, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw.rounded_rectangle([130, 170, 520, 212], radius=12, fill=C_BLUE_SOFT, outline=C_BLUE, width=1)
    draw_centered_text(draw, 325, 191, "训练流程图 · 如何稳训 3.5B 循环核", FONT_H3, C_BLUE)
    draw.text((130, 232), "对数正态泊松采样 + 截断反向传播", font=FONT_H2, fill=C_INK)

    train_steps = [
        ("1. 随机采样循环次数 r", "r ~ LogNormal-Poisson (均值 32, 重尾可抽超深步数)", C_BLUE),
        ("2. 前向跑完 r 轮循环", "前 r - 8 轮关闭梯度 (no_grad) 大幅省显存", C_BLUE),
        ("3. Truncated BPTT (k = 8)", "仅最后 8 轮反传梯度 (Prelude 因每步注入照常更新)", C_ACCENT),
    ]
    tr_act = int((p * 3.8) % 3)
    for ti, (tt, td, tcol) in enumerate(train_steps):
        ty1 = 290 + ti * 118
        ty2 = ty1 + 88
        act = ti == tr_act
        draw.rounded_rectangle([134, ty1, 900, ty2], radius=14, fill=C_BLUE_SOFT if act else C_MUTED_BG, outline=tcol if act else C_BORDER, width=3 if act else 2)
        draw_centered_text(draw, 517, ty1 + 28, tt, FONT_H3, tcol if act else C_INK)
        draw_centered_text(draw, 517, ty1 + 62, td, FONT_BODY, C_INK_SEC)
        if ti < 2:
            draw_arrow(draw, 517, ty2 + 2, 517, ty2 + 28, C_BLUE, width=3)

    # Bad Run 1 Pitfall Box
    draw.rounded_rectangle([134, 636, 900, 862], radius=16, fill=C_RED_SOFT, outline=C_RED, width=2)
    draw.text((158, 654), "大尺度踩坑实录：Bad Run 1 崩溃与修复", font=FONT_H3, fill=C_RED)
    draw.text((158, 696), "- 现象：无参 RMSNorm + 简单相加 -> 所有词隐状态相关性趋近 1.0 (塌缩!)", font=FONT_SMALL, fill=C_INK)
    draw.text((158, 732), "+ 修复 1：改用带参 Sandwich RMSNorm 稳住百层数值尺度", font=FONT_BODY, fill=C_GREEN)
    draw.text((158, 772), "+ 修复 2：改用线性投影 Adapter A(s,e) + 微调小输出初始化", font=FONT_BODY, fill=C_GREEN)
    draw.text((158, 814), "结果：在 Frontier 超算集群上稳健跑完 800B Tokens 预训练！", font=FONT_SMALL, fill=C_WARN)

    # Right Card: Inference Flowchart + KV Cache Compression
    draw.rounded_rectangle([982, 138, 1824, 888], radius=22, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw.rounded_rectangle([1016, 170, 1430, 212], radius=12, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=1)
    draw_centered_text(draw, 1223, 191, "推理流程图 · 弹性深度与省显存黑科技", FONT_H3, C_ACCENT)
    draw.text((1016, 232), "KL 早退门控 + KV Cache 只存最后 s 轮", font=FONT_H2, fill=C_INK)

    cur_t = 1 + int((p * 5.0) % 5)
    kl_vals = [0.12, 0.045, 0.011, 0.0021, 0.0003]
    kl = kl_vals[cur_t - 1]
    halted = kl < 0.0005

    draw.rounded_rectangle([1026, 290, 1590, 352], radius=12, fill=C_MUTED_BG, outline=C_BLUE, width=2)
    draw_centered_text(draw, 1308, 321, "1. 任意指定推理步数 r (或启用自适应早退)", FONT_H3, C_INK)
    draw_arrow(draw, 1308, 352, 1308, 378, C_INK, width=3)

    draw.rounded_rectangle([1026, 380, 1590, 456], radius=14, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=3)
    draw_centered_text(draw, 1308, 408, f"2. 共享核循环第 {cur_t} 段 ｜ KV 仅缓存最近 s 轮", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 1308, 438, f"KL(p_t || p_(t-1)) = {kl:.4f}", FONT_MONO, C_INK)
    draw_arrow(draw, 1308, 456, 1308, 490, C_INK, width=3)

    dcx, dcy = 1308, 552
    diamond = [(dcx, dcy - 60), (dcx + 174, dcy), (dcx, dcy + 60), (dcx - 174, dcy)]
    draw.polygon(diamond, fill=C_GREEN_SOFT if halted else C_MUTED_BG, outline=C_GREEN if halted else C_WARN, width=3)
    draw_centered_text(draw, dcx, dcy - 14, "KL 散度早退检查", FONT_H3, C_GREEN if halted else C_WARN)
    draw_centered_text(draw, dcx, dcy + 16, "KL < 5e-4 ?", FONT_MONO, C_INK)

    draw.line([(dcx + 174, dcy), (1710, dcy), (1710, 418)], fill=C_ACCENT, width=4)
    draw_arrow(draw, 1710, 418, 1594, 418, C_ACCENT, width=4)
    draw.rounded_rectangle([1612, 462, 1806, 532], radius=12, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 1709, 484, "No: 未稳定", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 1709, 512, "继续下一轮", FONT_SMALL, C_INK)

    draw_arrow(draw, dcx, dcy + 60, dcx, 646, C_GREEN if halted else C_INK_MUTED, width=4)
    draw.rounded_rectangle([1026, 648, 1590, 712], radius=12, fill=C_GREEN_SOFT if halted else C_MUTED_BG, outline=C_GREEN if halted else C_BORDER, width=2)
    draw_centered_text(draw, 1308, 680, "Yes: 输出分布已稳 -> 早退进 Coda 输出", FONT_H3, C_GREEN if halted else C_INK_MUTED)

    # Bottom KV Compression Table 4 Card
    draw.rounded_rectangle([1026, 732, 1790, 862], radius=14, fill=C_MUTED_BG, outline=C_GREEN, width=2)
    draw.text((1048, 746), "KV Cache 压缩实测 (MT-Bench 1-turn · Table 4 原论文数字):", font=FONT_H3, fill=C_GREEN)
    draw.text((1048, 784), "全量存 32 轮: 5.662  |  全量存 64 轮: 5.693  |  Argmax 稳态停机: 5.912", font=FONT_SMALL, fill=C_INK_SEC)
    draw.text((1048, 818), "只存最后 s=4 轮 KV Cache: 5.856 (大幅省显存，对话分反而不降反升!)", font=FONT_BODY, fill=C_WARN)


def render_scene_4(draw: ImageDraw.ImageDraw, p: float):
    # Left Panel: Test-Time Scaling Curves (r=4->32) + Same-Data 0.18T Baseline (Tables 0 & 2)
    draw.rounded_rectangle([96, 140, 1020, 886], radius=20, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw.rounded_rectangle([130, 170, 580, 212], radius=12, fill=C_BLUE_SOFT, outline=C_BLUE, width=1)
    draw_centered_text(draw, 355, 191, "真实测试时扩展 & 同数据对照 (Table 0/2)", FONT_H3, C_BLUE)
    draw.text((130, 232), "同一个 Huginn-3.5B：循环 r 越大越聪明！", font=FONT_H2, fill=C_INK)

    anim = ease_out(min(1.0, p * 1.4))
    scale_rows = [
        ("ARC-Easy (常识推理)", "r=4: 49.07% -> r=8: 65.11% -> r=16: 69.49% -> r=32: 69.91%", 0.6991, "+20.8%"),
        ("HellaSwag (语境补全)", "r=4: 43.46% -> r=8: 58.54% -> r=16: 64.67% -> r=32: 65.21%", 0.6521, "+21.7%"),
        ("MMLU / SciQ", "MMLU: 23.39% -> 31.38% (+8.0) | SciQ: 80.0% -> 93.5%", 0.935, "+13.5%"),
    ]
    for si, (stitle, sdetail, sval, sg) in enumerate(scale_rows):
        ry1 = 286 + si * 104
        draw.rounded_rectangle([130, ry1, 986, ry1 + 92], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
        draw.text((150, ry1 + 12), stitle, font=FONT_H3, fill=C_INK)
        draw.rounded_rectangle([850, ry1 + 10, 968, ry1 + 40], radius=8, fill=C_GREEN_SOFT, outline=C_GREEN, width=1)
        draw_centered_text(draw, 909, ry1 + 25, sg, FONT_MONO, C_GREEN)
        draw.text((150, ry1 + 44), sdetail, font=FONT_SMALL, fill=C_INK_SEC)
        draw.rounded_rectangle([150, ry1 + 70, 966, ry1 + 82], radius=4, fill=C_SURFACE)
        draw.rounded_rectangle([150, ry1 + 70, 150 + max(10, int(816 * sval * anim)), ry1 + 82], radius=4, fill=C_BLUE)

    # Bottom Left: Fair Same-Data 0.18T Comparison (Table 2)
    draw.rounded_rectangle([130, 610, 986, 856], radius=16, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=2)
    draw.text((154, 628), "同数据公平对照 (完全相同训练集 · 180B Tokens Checkpoint)", font=FONT_H3, fill=C_ACCENT)
    pairs = [
        ("GSM8K CoT (数学推理)", "Fixed: 2.20%", "Huginn(r=32): 10.24% (4.7 倍!)"),
        ("HellaSwag (语言推理)", "Fixed: 37.34%", "Huginn(r=32): 48.80% (+11.5%)"),
        ("ARC-E / SciQ", "Fixed: 46.4% / 73.2%", "Huginn(r=32): 53.6% / 80.6%"),
    ]
    for pi, (pname, pbase, pours) in enumerate(pairs):
        py = 672 + pi * 58
        draw.rounded_rectangle([154, py, 962, py + 46], radius=10, fill=C_SURFACE)
        draw.text((170, py + 12), pname, font=FONT_SMALL, fill=C_INK)
        draw.text((390, py + 12), pbase, font=FONT_SMALL, fill=C_RED)
        draw.text((616, py + 12), pours, font=FONT_MONO, fill=C_GREEN)

    # Right Panel: 3.5B Punching Above 7B Weight Class + OpenBookQA Proof (Tables 1 & 3)
    draw.rounded_rectangle([1050, 140, 1824, 886], radius=20, fill=C_SURFACE, outline=C_GREEN, width=2)
    draw.rounded_rectangle([1084, 170, 1470, 212], radius=12, fill=C_GREEN_SOFT, outline=C_GREEN, width=1)
    draw_centered_text(draw, 1277, 191, "0.8T 收官战绩 · 3.5B 越级挑战 7B", FONT_H3, C_GREEN)
    draw.text((1084, 232), "数学与代码反超 OLMo-7B (2.75T 数据)", font=FONT_H2, fill=C_INK)

    # Table Header
    draw.rounded_rectangle([1084, 286, 1790, 332], radius=10, fill=C_MUTED_BG)
    draw.text((1104, 299), "推理 / 代码基准", font=FONT_SMALL, fill=C_INK_SEC)
    draw.text((1356, 299), "OLMo-7B-0724", font=FONT_SMALL, fill=C_WARN)
    draw.text((1556, 299), "Huginn-3.5B (r=32)", font=FONT_SMALL, fill=C_GREEN)

    punch_rows = [
        ("GSM8K CoT (Strict)", "28.89%", "42.08% (+13.2%)", 0.15),
        ("Minerva MATH", "5.62%", "12.58% (2.2 倍!)", 0.30),
        ("HumanEval (代码)", "20.12%", "23.17% (+3.1%)", 0.45),
        ("MBPP (代码)", "25.60%", "24.80% (逼近 7B)", 0.60),
    ]
    for ri, (rname, rolmo, rhug, thresh) in enumerate(punch_rows):
        ry1 = 344 + ri * 78
        vis = p >= thresh
        draw.rounded_rectangle([1084, ry1, 1790, ry1 + 66], radius=12, fill=C_MUTED_BG, outline=C_GREEN if vis else C_BORDER, width=2)
        draw.text((1104, ry1 + 21), rname, font=FONT_H3, fill=C_INK if vis else C_INK_MUTED)
        draw.text((1356, ry1 + 22), rolmo, font=FONT_MONO, fill=C_WARN if vis else C_INK_MUTED)
        draw.text((1556, ry1 + 22), rhug, font=FONT_MONO, fill=C_GREEN if vis else C_INK_MUTED)

    # OpenBookQA Insight Card (Table 3)
    draw.rounded_rectangle([1084, 668, 1790, 856], radius=16, fill=C_BLUE_SOFT, outline=C_BLUE, width=2)
    draw.text((1108, 686), "巧妙诊断 (Table 3 OpenBookQA): 推理强 vs 记事实少", font=FONT_H3, fill=C_BLUE)
    draw.text((1108, 728), "闭卷考试 (靠背参数): Huginn 38.2%  (7B OLMo: 41.6%~46.2%)", font=FONT_BODY, fill=C_INK_SEC)
    draw.text((1108, 766), "开卷考试 (给背景事实): Huginn 49.2%  -> 暴涨 +11.0 个点!", font=FONT_H3, fill=C_GREEN)
    draw.text((1108, 808), "结论：小参数记忆事实有限，但给足信息时推理能力追平 7B 大模型！", font=FONT_SMALL, fill=C_INK)


def render_scene_5(draw: ImageDraw.ImageDraw, p: float):
    # Top Banner + 4-Episode Full Series Panorama Table + Honest Limitations
    draw.rounded_rectangle([96, 138, 1824, 272], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=3)
    draw_centered_text(draw, 960, 174, "四集大串联 · EP.01 (2018) -> EP.02 (2023) -> EP.03 (25.01) -> EP.04 Huginn (25.02)", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 960, 226, "从「理论玩具与外推规律」正式步入「通用预训练 LoopLM 大模型」", FONT_TITLE, C_INK)

    # 5-Column Table covering EP.01, EP.02, EP.03, EP.04
    tx1, ty1, tx2, ty2 = 96, 294, 1824, 754
    draw.rounded_rectangle([tx1, ty1, tx2, ty2], radius=18, fill=C_SURFACE, outline=C_BORDER, width=2)

    cols = [
        (96, 286, "核心维度", C_MUTED_BG, C_INK_SEC),
        (286, 650, "EP.01 UT (2018)", C_BLUE_SOFT, C_BLUE),
        (650, 1020, "EP.02 Prog (2023)", C_MUTED_BG, C_WARN),
        (1020, 1410, "EP.03 LengthGen (25.01)", C_BLUE_SOFT, C_BLUE),
        (1410, 1824, "EP.04 Huginn-3.5B (25.02)", C_ACCENT_SOFT, C_ACCENT),
    ]
    hy1, hy2 = 294, 364
    for cx1, cx2, title, bg, col in cols:
        draw.rectangle([cx1 + 1, hy1 + 1, cx2 - 1, hy2], fill=bg)
        draw_centered_text(draw, (cx1 + cx2) / 2, (hy1 + hy2) / 2, title, FONT_H3, col)
    draw.line([(tx1, hy2), (tx2, hy2)], fill=C_BORDER, width=2)

    rows = [
        ("结构与参数", "1 共享 Encoder + ACT\n逐任务训练", "9层2头(SUBLEQ)\n13层1头冻结构造", "1~4层浅核 Decoder\nNoPE + Input Injection", "2L前奏 + 4L循环 + 2L尾声\n3.5B / d=5280 / r=32->132L", 0.05),
        ("训练与早退", "端到端训练\nACT 动态停机", "零训练人工构造\n按时钟周期步进", "课程 + 终局 FOP\nMaxConf 自发收敛停", "0.8T 预训练 + 泊松 r\nk=8 截断反传 + KL 早退", 0.22),
        ("真实代表指标", "bAbI 0.29% 错\nLAMBADA PPL 142", "Matrix/SGD O(1)\n误差 O(1/sqrt(m))", "Parity 40+ / Copy 35+\n外推近 100%", "GSM8K CoT 42.08%\nHumanEval 23.17% 胜7B", 0.40),
        ("诚实局限性", "需逐任务重新训练\n未做通用预训练", "权重纯手工解析\n长循环积累误差", "不支持嵌套多循环\n训练需已知 T(n)", "闭卷记知识较 7B 偏少\n隐思考不如 CoT 可读", 0.58),
    ]

    row_h = (ty2 - hy2) / len(rows)
    for ri, (dim, c1, c2, c3, c4, thresh) in enumerate(rows):
        ry1 = int(hy2 + ri * row_h)
        ry2 = int(hy2 + (ri + 1) * row_h)
        if ri > 0:
            draw.line([(tx1, ry1), (tx2, ry1)], fill=C_BORDER, width=1)
        vis = p >= thresh
        draw.rectangle([1411, ry1 + 1, 1822, ry2 - 1], fill=(34, 29, 32) if vis else C_SURFACE)
        draw_centered_text(draw, (96 + 286) / 2, (ry1 + ry2) / 2, dim, FONT_H3, C_INK if vis else C_INK_MUTED)
        for cx1, cx2, txt, col in [
            (286, 650, c1, C_INK_SEC if vis else C_INK_MUTED),
            (650, 1020, c2, C_INK_SEC if vis else C_INK_MUTED),
            (1020, 1410, c3, C_INK if vis else C_INK_MUTED),
            (1410, 1824, c4, C_GREEN if (vis and ri == 2) else (C_INK if vis else C_INK_MUTED)),
        ]:
            lines = txt.split("\n")
            cy_mid = (ry1 + ry2) / 2
            for li, ln in enumerate(lines):
                draw_centered_text(draw, (cx1 + cx2) / 2, cy_mid - 14 + li * 28, ln, FONT_SMALL, col)

    for cx1, _, _, _, _ in cols[1:]:
        draw.line([(cx1, ty1), (cx1, ty2)], fill=C_BORDER, width=2)
    draw.rounded_rectangle([1410, ty1, 1824, ty2], radius=12, fill=None, outline=C_ACCENT, width=3)

    draw.rounded_rectangle([96, 778, 1824, 872], radius=14, fill=C_MUTED_BG, outline=C_GREEN, width=2)
    draw_centered_text(
        draw,
        960,
        810,
        "历史转折点：Huginn 验证了隐空间 Loop 预训练可行性 -> 直接引爆 2025-2026 Ouro / Pangu-Embedded 浪潮！",
        FONT_H3,
        C_GREEN,
    )
    draw_centered_text(
        draw,
        960,
        848,
        "可切换网页「模式 B 互动课件」调节循环次数 r，亲眼观察 132 层等效深度与基准分数飙升",
        FONT_SMALL,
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
    frame_indices, chapters, total_dur, qc_targets = args
    results = []
    qc_outputs = []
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

        img = Image.new("RGB", (W, H), C_BG)
        draw = ImageDraw.Draw(img)
        SCENE_RENDERERS[ch["id"]](draw, p)
        draw_chrome(draw, ch, gt, total_dur, subtitle)

        raw = img.tobytes()
        results.append(raw)
        for cid, target_f in qc_targets.items():
            if f_idx == target_f:
                qc_outputs.append((cid, raw))
    return results, qc_outputs


def render_video(chapters: list, master_wav: Path, total_dur: float):
    out_mp4 = MEDIA_DIR / "ep04_huginn_latent_reasoning.mp4"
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
    qc_targets = {c["id"]: min(total_frames - 1, int((c["start"] + c["duration"] * 0.72) * FPS)) for c in chapters}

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
                qc_img.save(f"/tmp/ep04_qc_scene{cid}.png")

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_out}")
    return out_mp4


def main():
    chapters_json = MEDIA_DIR / "ep04_chapters.json"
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
