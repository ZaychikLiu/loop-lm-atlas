#!/usr/bin/env python3
"""
EP.03: Looped Transformers for Length Generalization (Fan et al., ICLR 2025, arXiv:2409.15647)
Generates Chinese narration audio (ep03_seg_01..ep03_seg_05.mp3), media/ep03_chapters.json,
and media/ep03_length_generalization.mp4 using parallel Pillow rendering + ffmpeg.
Explicitly bridges EP.01 (Universal Transformers) & EP.02 (Programmable Computers) -> EP.03,
with concrete Decoder-only + Input Injection architecture, training/inference dual flowcharts,
and baseline comparisons (Vanilla NTP, NTP-Pause, CoT, Looped TF).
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
        "title": "衔接 EP.01 & EP.02：端到端训练能学会超长外推吗？",
        "lines": [
            "欢迎来到 Loop 架构系列第三集！前两集我们先后看懂了 2018 年的 Universal Transformers 和 2023 年的可编程循环计算机。",
            "EP.01 提出了共享循环加 ACT，EP.02 用 13 层手工冻结权重证明了计算上限，但核心难题仍在：不手工写权重、只靠端到端梯度训练，模型能自动学会外推到超长序列吗？",
            "标准 Transformer 在训练长度 20 以内表现满分，可一旦测试长度拉到 100 甚至 200，固定层数深度立刻不够用，准确率断崖崩盘。",
            "ICLR 2025 这篇 Looped Transformers for Length Generalization 给出了一套干净的理论与训练范式，让循环网络端到端学会了跨长度通用算法！",
        ],
    },
    {
        "id": 2,
        "badge": "02 / 05",
        "title": "架构与理论：n-RASP-L + NoPE + Input Injection（极浅 1~4 层核）",
        "lines": [
            "为什么循环架构天生适合超长外推？论文把理论框架扩展为 n-RASP-L：算法本质是固定规则循环 T(n) 步，比如复制与奇偶校验跑 n 步，二进制加法跑 n 步传播进位。",
            "对应到 Table 1 的具体网络结构，作者只保留了极其干净的 Decoder-only 循环核，并抓住了三个核心开关：",
            "第一是 NoPE，彻底去掉传统位置编码避免超长坐标溢出；第二是每次循环都回注原始输入 Input Injection 防止忘题；第三是用端到端 FOP 一次输出全答案。",
            "令人惊喜的是，论文 Table 2 实测共享块根本不用堆很深：奇偶校验只要 1 层、复制只要 2 层、加法 3 层、乘法 4 层，相比非循环基线整整省下 20 倍物理深度！",
        ],
    },
    {
        "id": 3,
        "badge": "03 / 05",
        "title": "内部双流程图：课程学习与 FOP 训练 vs 置信度自动停机",
        "lines": [
            "这套极浅网络怎么训练、推理时又怎么知道该循环几轮？我们对照左右两张执行流程图来看。",
            "训练阶段用课程学习把短样本从长度 1 逐步加到 20，无需任何思维链 CoT 草稿标注；按步数跑满 T(n) 轮后，仅在最后一步做全答案监督 FOP 反向传播。",
            "这一步逼迫网络把通用迭代规则压进共享权重，而不是死记固定位置。",
            "推理阶段更神奇：论文发现加法、复制等任务在解出答案后会自发收敛！只要监测输出的最大置信度，就会刚好卡在准确率接近 100% 时自动停机退出。",
        ],
    },
    {
        "id": 4,
        "badge": "04 / 05",
        "title": "论文真实实验成绩单：六大外推难题 + 三大消融 + 局限性",
        "lines": [
            "来看原论文的真实实验成绩单：作者评测了奇偶校验、重复复制、无提示二进制加法、二进制求和、乘法与去重集合六大外推难题。",
            "例如奇偶校验只在长度 1 到 20 训练，测试外推到 40 位依然接近 100% 精确匹配；在加法与复制上，传统 NTP 基线只要超过训练长度 10 位就彻底归零崩盘，循环模型却几乎全对。",
            "三大消融实验同样一针见血：去掉 Input Injection 后加法外推明显掉点；非循环加 Pause 停顿符只增加横向算力，纵向深度不够依然打不过循环。",
            "当然论文也坦诚指出三大局限：当前不支持循环嵌套循环、超长步数 BPTT 显存开销较大，而且训练时依然需要预先知道任务步数 T(n)。",
        ],
    },
    {
        "id": 5,
        "badge": "05 / 05",
        "title": "奠基三部曲总对比：从 2018 UT 到 2025 长度外推",
        "lines": [
            "到这里，Loop Model 奠基三部曲正式连成一条完整主线。我们用一张总表做最终复盘：",
            "EP.01 Universal Transformer 首次把共享循环和 ACT 带入视野，在 bAbI 上把错误率从 22.1% 降到 0.29%；",
            "EP.02 用 9 到 13 层冻结手工权重证明了循环核等价通用计算机；而 EP.03 用极浅 1 到 4 层加 NoPE 与 Input Injection，打通了端到端训练的跨长度外推。",
            "你可以切换下方互动课件亲自调节 n-RASP-L 循环深度和置信度停机模拟器，接下来我们就迈入 2025 到 2026 年大规模预训练 LoopLM 时代！",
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
    tmp_dir = Path(tempfile.mkdtemp(prefix="ut_ep03_tts_"))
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
        seg_wav = tmp_dir / f"ep03_seg_0{scene['id']}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "pcm_s16le", str(seg_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        seg_mp3 = MEDIA_DIR / f"ep03_seg_0{scene['id']}.mp3"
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
                "audioFile": f"./media/ep03_seg_0{scene['id']}.mp3",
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
    master_wav = tmp_dir / "ep03_master_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(full_concat), "-c:a", "pcm_s16le", str(master_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    total_dur = ffprobe_duration(master_wav)
    return chapters_meta, master_wav, total_dur


def rebuild_master_from_existing():
    chapters_json = MEDIA_DIR / "ep03_chapters.json"
    with open(chapters_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    chapters = data["chapters"]
    tmp_dir = Path(tempfile.mkdtemp(prefix="ut_ep03_rebuild_"))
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
    master_wav = tmp_dir / "ep03_master_audio.wav"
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

    # EP.03 badge top right (generous 414px width so zero clipping)
    draw.rounded_rectangle([W - 486, 34, W - 72, 80], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(draw, W - 279, 57, "EP.03 · Length Generalization (ICLR 2025)", FONT_SMALL, C_INK_SEC)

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
    # Left Panel: Series Evolution Bridge EP.01 -> EP.02 -> EP.03
    draw.rounded_rectangle([96, 146, 944, 882], radius=20, fill=C_SURFACE, outline=C_BORDER, width=2)
    draw.text((130, 174), "系列三部曲演进：为什么需要 EP.03？", font=FONT_H2, fill=C_INK)

    bridge = [
        ("EP.01 · Universal TF (2018)", "提出共享循环 + ACT 动态早退", "痛点：短序列与特定任务需分别训练，超长算法泛化缺理论指南", C_BLUE, C_BLUE_SOFT, 0.0),
        ("EP.02 · Programmable (2023)", "13 层冻结手工权重运行 SUBLEQ", "痛点：依靠人工构造静态权重，端到端梯度能否自己学会？", C_WARN, C_MUTED_BG, 0.22),
        ("EP.03 · Length Gen (ICLR 2025)", "端到端训练 Loop Decoder 实现超长外推", "突破：只看 n <= 20 短样本，测试自动外推至 n = 100~200！", C_ACCENT, C_ACCENT_SOFT, 0.45),
    ]
    for bi, (bt, bsub, bnote, col, bg, thresh) in enumerate(bridge):
        y1 = 236 + bi * 212
        y2 = y1 + 170
        vis = p >= thresh
        draw.rounded_rectangle([130, y1, 910, y2], radius=16, fill=bg if (vis and bi == 2) else C_MUTED_BG, outline=col if vis else C_BORDER, width=3 if (vis and bi == 2) else 2)
        draw.text((156, y1 + 18), bt, font=FONT_H3, fill=col if vis else C_INK_MUTED)
        draw.text((156, y1 + 56), bsub, font=FONT_H3, fill=C_INK if vis else C_INK_MUTED)
        wrapped = wrap_text_by_width(draw, bnote, FONT_BODY, 720)
        for wi, wln in enumerate(wrapped[:2]):
            draw.text((156, y1 + 98 + wi * 30), wln, font=FONT_BODY, fill=C_INK_SEC if vis else C_INK_MUTED)
        if bi < 2:
            draw_arrow(draw, 520, y2 + 4, 520, y2 + 38, col if vis else C_BORDER, width=4)

    # Right Panel: Length Generalization Curve Chart (Train <= 20 vs Test 100..200)
    draw.rounded_rectangle([980, 146, 1824, 882], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw.rounded_rectangle([1014, 176, 1348, 218], radius=12, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=1)
    draw_centered_text(draw, 1181, 197, "长度外推核心对比曲线", FONT_H3, C_ACCENT)
    draw.text((1014, 238), "测试序列长度远超训练分布时的准确率", font=FONT_H2, fill=C_INK)

    cx1, cy1, cx2, cy2 = 1018, 304, 1786, 718
    draw.rounded_rectangle([cx1, cy1, cx2, cy2], radius=16, fill=C_MUTED_BG, outline=C_BORDER, width=1)

    ax_x, ax_y = cx1 + 78, cy2 - 58
    ax_r, ax_t = cx2 - 42, cy1 + 66
    draw.line([(ax_x, ax_t), (ax_x, ax_y)], fill=C_INK_MUTED, width=2)
    draw.line([(ax_x, ax_y), (ax_r, ax_y)], fill=C_INK_MUTED, width=2)
    draw.text((ax_x - 56, ax_t - 8), "100%", font=FONT_SMALL, fill=C_INK_MUTED)
    draw.text((ax_x - 36, ax_y - 12), "0%", font=FONT_SMALL, fill=C_INK_MUTED)

    for lbl, frac in [("n=10", 0.08), ("n=20", 0.22), ("n=100", 0.58), ("n=200", 0.94)]:
        tx = ax_x + int((ax_r - ax_x) * frac)
        draw_centered_text(draw, tx, ax_y + 24, lbl, FONT_SMALL, C_ACCENT if frac > 0.3 else C_INK_SEC)

    # Vertical dashed training cutoff at n=20 (0.24) — label placed cleanly above 100% line
    train_x = ax_x + int((ax_r - ax_x) * 0.24)
    for y in range(ax_t, ax_y, 16):
        draw.line([(train_x, y), (train_x, min(y + 8, ax_y))], fill=C_WARN, width=2)
    draw.rounded_rectangle([train_x - 76, cy1 + 14, train_x + 76, cy1 + 46], radius=8, fill=C_SURFACE, outline=C_WARN, width=1)
    draw_centered_text(draw, train_x, cy1 + 30, "训练长度 <= 20", FONT_SMALL, C_WARN)

    prog = ease_out(min(1.0, p * 1.35))
    steps = 44
    max_i = max(2, int(steps * prog))
    loop_pts, std_pts, cot_pts = [], [], []
    for i in range(max_i + 1):
        u = i / steps
        px = ax_x + u * (ax_r - ax_x)
        # EP.03 Looped TF stays high (~99% -> ~93%)
        lv = 0.99 if u <= 0.24 else max(0.91, 0.99 - 0.10 * (u - 0.24))
        # CoT drops gently then sharper (~98% -> ~38%)
        cv = 0.98 if u <= 0.24 else max(0.32, 0.98 - 0.95 * ((u - 0.24) ** 1.1))
        # Standard TF / NTP collapses right after n=20 (~98% -> ~5%)
        sv = 0.98 if u <= 0.24 else max(0.04, 0.98 * math.exp(-7.5 * (u - 0.24)))
        loop_pts.append((px, ax_y - lv * (ax_y - ax_t)))
        cot_pts.append((px, ax_y - cv * (ax_y - ax_t)))
        std_pts.append((px, ax_y - sv * (ax_y - ax_t)))

    draw.line(std_pts, fill=C_RED, width=5)
    draw.line(cot_pts, fill=C_WARN, width=4)
    draw.line(loop_pts, fill=C_GREEN, width=5)

    # Legend pills cleanly placed inside chart right side
    draw.rounded_rectangle([cx2 - 360, cy1 + 120, cx2 - 22, cy1 + 258], radius=12, fill=C_SURFACE, outline=C_BORDER, width=1)
    legends = [
        ("EP.03 Looped TF (端到端训练)", C_GREEN, 146),
        ("CoT 思维链基线 (误差雪崩)", C_WARN, 188),
        ("标准 TF / NTP (深度被锁死)", C_RED, 230),
    ]
    for ltxt, lcol, ly_off in legends:
        draw.line([(cx2 - 342, cy1 + ly_off), (cx2 - 310, cy1 + ly_off)], fill=lcol, width=5)
        draw.text((cx2 - 298, cy1 + ly_off - 11), ltxt, font=FONT_SMALL, fill=C_INK)

    draw.rounded_rectangle([1018, 748, 1786, 850], radius=14, fill=C_GREEN_SOFT, outline=C_GREEN, width=2)
    draw_centered_text(draw, 1402, 784, "关键机制：循环次数随序列长度 n 扩展，打破固定深度天花板", FONT_H3, C_GREEN)
    draw_centered_text(draw, 1402, 822, "即使只在短序列（n <= 20）上做端到端监督，依然泛化到 n = 100~200", FONT_BODY, C_INK)


def render_scene_2(draw: ImageDraw.ImageDraw, p: float):
    # Left Panel: Concrete Decoder-Only Looped Transformer + Input Injection Architecture
    draw.rounded_rectangle([96, 138, 1146, 888], radius=22, fill=C_SURFACE, outline=C_BORDER, width=2)
    step = 1 + int((p * 4.0) % 4)
    sub = int((p * 12.0) % 4)
    draw.text((130, 162), f"Decoder-Only 循环架构 + Input Injection (当前 Loop t = {step})", font=FONT_H2, fill=C_INK)

    # Input X_0 -> P_pre
    draw.rounded_rectangle([136, 756, 420, 848], radius=14, fill=C_MUTED_BG, outline=C_BLUE, width=2)
    draw_centered_text(draw, 278, 788, "输入序列 X (长度 n)", FONT_H3, C_BLUE)
    draw_centered_text(draw, 278, 822, "P_pre 嵌入编码 X_0", FONT_SMALL, C_INK_SEC)

    # Dashed/solid Input Injection bypass line from X_0 into Loop Core
    draw.line([(278, 756), (278, 636), (484, 636)], fill=C_WARN, width=3)
    draw_arrow(draw, 278, 636, 484, 636, C_WARN, width=3)
    draw.rounded_rectangle([136, 560, 412, 690], radius=14, fill=C_MUTED_BG, outline=C_WARN, width=2)
    draw_centered_text(draw, 274, 594, "原始输入注入", FONT_H3, C_WARN)
    draw_centered_text(draw, 274, 628, "Input Injection", FONT_MONO, C_INK)
    draw_centered_text(draw, 274, 662, "每轮叠加 X_0 防遗忘", FONT_SMALL, C_INK_SEC)

    # Center Weight-Tied Decoder Loop Core
    draw.rounded_rectangle([486, 224, 1006, 728], radius=18, fill=C_MUTED_BG, outline=C_ACCENT, width=3)
    draw_centered_text(draw, 746, 254, f"Weight-Tied Decoder Block (共享权重循环 t={step})", FONT_H3, C_ACCENT)

    # Bottom-to-Top or Top-to-Bottom? Top-to-bottom is crystal clear:
    blocks = [
        (286, 362, "1. Input Injection 融合", f"H_in = H^({step-1}) + X_0 (保留原始输入线索)", sub == 0, C_WARN, C_MUTED_BG),
        (382, 464, "2. Causal Multi-Head Attention", "带因果掩码的自注意力 · 向左对齐移位", sub == 1, C_BLUE, C_BLUE_SOFT),
        (484, 542, "3. Residual & LayerNorm", "H_attn = Norm(H_in + CausalAttn(H_in))", sub == 2, C_INK_SEC, C_SURFACE),
        (562, 644, "4. Position-wise FFN", "执行异或 XOR / 进位 Carry / 局部状态转移", sub == 2, C_ACCENT, C_ACCENT_SOFT),
        (664, 712, f"5. Norm -> 状态 H^({step})", "若未达步数 T(n) 则继续回环", sub == 3, C_GREEN, C_GREEN_SOFT),
    ]
    for bi, (by1, by2, bt, bd, active, col, bg) in enumerate(blocks):
        draw.rounded_rectangle([514, by1, 978, by2], radius=12, fill=bg if active else C_SURFACE, outline=col if active else C_BORDER, width=3 if active else 2)
        draw_centered_text(draw, 746, by1 + 20, bt, FONT_H3 if (by2 - by1) >= 68 else FONT_BODY, col if active else C_INK)
        draw_centered_text(draw, 746, by1 + (50 if (by2 - by1) >= 68 else 36), bd, FONT_SMALL, C_INK_SEC)
        if bi < len(blocks) - 1:
            draw_arrow(draw, 746, by2, 746, blocks[bi + 1][0], C_INK_SEC, width=2)

    # Loopback wire on right side of Loop Core
    draw.line([(978, 688), (1088, 688), (1088, 324)], fill=C_ACCENT, width=4)
    draw_arrow(draw, 1088, 324, 982, 324, C_ACCENT, width=4)
    lp = (p * 3.6) % 1.0
    if lp < 0.2:
        lx, ly = 978 + 110 * (lp / 0.2), 688
    elif lp < 0.8:
        lx, ly = 1088, 688 - 364 * ((lp - 0.2) / 0.6)
    else:
        lx, ly = 1088 - 106 * ((lp - 0.8) / 0.2), 324
    draw.ellipse([lx - 10, ly - 10, lx + 10, ly + 10], fill=C_WARN, outline=C_INK, width=2)

    draw.rounded_rectangle([1018, 456, 1134, 558], radius=12, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 1076, 488, "Loop", FONT_MONO, C_ACCENT)
    draw_centered_text(draw, 1076, 524, f"t=1..T(n)", FONT_SMALL, C_INK)

    # Output Head P_post at bottom right
    draw_arrow(draw, 746, 728, 746, 766, C_GREEN, width=3)
    draw.rounded_rectangle([546, 768, 946, 848], radius=14, fill=C_GREEN_SOFT, outline=C_GREEN, width=2)
    draw_centered_text(draw, 746, 796, "P_post 线性投影头 (LM Head)", FONT_H3, C_GREEN)
    draw_centered_text(draw, 746, 828, "输出最终答案序列 / 下一词分布", FONT_SMALL, C_INK)

    # Right Panel: Table 1 Three Key Switches + Table 2 n-RASP-L Mapping
    draw.rounded_rectangle([1174, 138, 1824, 888], radius=22, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw.rounded_rectangle([1206, 170, 1550, 212], radius=12, fill=C_BLUE_SOFT, outline=C_BLUE, width=1)
    draw_centered_text(draw, 1378, 191, "Table 1 & 2 架构密码 + n-RASP-L", FONT_H3, C_BLUE)
    draw.text((1206, 232), "三大设计开关 + 极浅共享块配置", font=FONT_H2, fill=C_INK)

    # 3 compact Table 1 switches
    draw.rounded_rectangle([1206, 286, 1792, 396], radius=14, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=2)
    draw.text((1228, 298), "相比 UT/PonderNet 的三大改动 (Table 1)", font=FONT_H3, fill=C_ACCENT)
    draw.text((1228, 330), "1. NoPE 无位置编码 + Input Injection 原始输入每轮回注", font=FONT_SMALL, fill=C_INK)
    draw.text((1228, 360), "2. FOP 全答案一次预测 + 仅 1~4 层核 (省下 20 倍物理深度!)", font=FONT_SMALL, fill=C_GREEN)

    rasp_cards = [
        ("01 · Parity 奇偶校验 (T=n)", "1 层 · 64 头 (Interval 500)", "无需位置编码，每轮合并相邻比特与 XOR\n训练 len [1, 20] -> 测试 len 40+ 近 100%", C_BLUE),
        ("02 · Copy 重复复制 (T=n)", "2 层 · 8 头 (Interval 1000)", "无位置编码下可靠搬运含重复 0/1 的长串\n训练 len < 20 -> 测试 len 35+ 稳定泛化", C_ACCENT),
        ("03 · Binary Add / Mult", "3层/4层 · 8头 (Table 2)", "加法 T=n 传进位 | 乘法 T=L1xL2 (训练<12)\n全部对比 20 倍层深的 Vanilla NTP 基准", C_GREEN),
    ]
    for ri, (rt, rsteps, rdesc, rcol) in enumerate(rasp_cards):
        ry1 = 414 + ri * 134
        draw.rounded_rectangle([1206, ry1, 1792, ry1 + 120], radius=14, fill=C_MUTED_BG, outline=rcol, width=2)
        draw.text((1228, ry1 + 14), rt, font=FONT_H3, fill=rcol)
        draw.rounded_rectangle([1526, ry1 + 10, 1776, ry1 + 42], radius=8, fill=C_SURFACE, outline=rcol, width=1)
        draw_centered_text(draw, 1651, ry1 + 26, rsteps, FONT_SMALL, C_INK)
        for li, ln in enumerate(rdesc.split("\n")):
            draw.text((1228, ry1 + 54 + li * 28), ln, font=FONT_SMALL, fill=C_INK_SEC)

    draw.rounded_rectangle([1206, 822, 1792, 868], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(draw, 1499, 845, "核心公式：Algorithm = P_pre -> (DecoderBlock)^T(n) -> P_post", FONT_MONO, C_WARN)


def render_scene_3(draw: ImageDraw.ImageDraw, p: float):
    # Dual Side-by-Side Flowcharts: Left = Curriculum + FOP Training | Right = Confidence Inference
    draw.rounded_rectangle([96, 138, 938, 888], radius=22, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw.rounded_rectangle([130, 170, 490, 212], radius=12, fill=C_BLUE_SOFT, outline=C_BLUE, width=1)
    draw_centered_text(draw, 310, 191, "训练阶段流程图 · 课程 + FOP", FONT_H3, C_BLUE)
    draw.text((130, 232), "无需 CoT 草稿，由短到长端到端监督！", font=FONT_H2, fill=C_INK)

    train_steps = [
        ("1. Curriculum 课程采样短序列", "长度从最矮起步，按 Interval=500~1600 渐增至 20", C_BLUE),
        ("2. 设定循环次数 T(n)", "按问题长度设定 T(n) 步 (例如 Copy/Add 设 T=n)", C_BLUE),
        ("3. Weight-Tied 迭代前向", "启用 NoPE + Input Injection，1~4 层核自环跑 T(n) 步", C_ACCENT),
        ("4. 终局 FOP 全答案监督", "仅在最后第 T(n) 步计算 Full-Answer Loss 并 BPTT", C_GREEN),
    ]
    tr_act = int((p * 4.5) % 4)
    for ti, (tt, td, tcol) in enumerate(train_steps):
        ty1 = 294 + ti * 124
        ty2 = ty1 + 90
        act = ti == tr_act
        draw.rounded_rectangle([136, ty1, 898, ty2], radius=14, fill=C_MUTED_BG if not act else C_BLUE_SOFT, outline=tcol if act else C_BORDER, width=3 if act else 2)
        draw_centered_text(draw, 517, ty1 + 30, tt, FONT_H3, tcol if act else C_INK)
        draw_centered_text(draw, 517, ty1 + 64, td, FONT_BODY, C_INK_SEC)
        if ti < 3:
            draw_arrow(draw, 517, ty2 + 2, 517, ty2 + 32, C_BLUE, width=3)

    draw.rounded_rectangle([136, 786, 898, 862], radius=14, fill=C_GREEN_SOFT, outline=C_GREEN, width=2)
    draw_centered_text(draw, 517, 812, "核心效果：迫使极浅权重学出「位置与长度无关」状态转移", FONT_H3, C_GREEN)
    draw_centered_text(draw, 517, 842, "不用手写 CoT 步骤标注，且比训练 20x 深非循环 FOP 更易收敛", FONT_SMALL, C_INK_SEC)

    # Right Card: Inference Flowchart + Spontaneous Convergence
    draw.rounded_rectangle([982, 138, 1824, 888], radius=22, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw.rounded_rectangle([1016, 170, 1440, 212], radius=12, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=1)
    draw_centered_text(draw, 1228, 191, "推理阶段 · 自发收敛 + 置信度早停", FONT_H3, C_ACCENT)
    draw.text((1016, 232), "超长未知输入：交叉熵降到最低点即停", font=FONT_H2, fill=C_INK)

    cur_t = 1 + int((p * 5.0) % 5)
    conf_vals = [0.41, 0.58, 0.76, 0.91, 0.99]
    cur_conf = conf_vals[cur_t - 1]
    halted = cur_conf >= 0.95

    draw.rounded_rectangle([1026, 294, 1590, 358], radius=12, fill=C_MUTED_BG, outline=C_BLUE, width=2)
    draw_centered_text(draw, 1308, 326, "1. 输入超长测试序列 (如 len = 30 ~ 40+)", FONT_H3, C_INK)
    draw_arrow(draw, 1308, 358, 1308, 386, C_INK, width=3)

    draw.rounded_rectangle([1026, 388, 1590, 466], radius=14, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=3)
    draw_centered_text(draw, 1308, 416, f"2. 循环块第 {cur_t} 轮解码并算交叉熵/置信度", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 1308, 446, f"Max Confidence = {cur_conf:.2f} (B=1 单样本或测试集)", FONT_MONO, C_INK)
    draw_arrow(draw, 1308, 466, 1308, 502, C_INK, width=3)

    dcx, dcy = 1308, 566
    diamond = [(dcx, dcy - 62), (dcx + 172, dcy), (dcx, dcy + 62), (dcx - 172, dcy)]
    draw.polygon(diamond, fill=C_GREEN_SOFT if halted else C_MUTED_BG, outline=C_GREEN if halted else C_WARN, width=3)
    draw_centered_text(draw, dcx, dcy - 14, "收敛早停检查", FONT_H3, C_GREEN if halted else C_WARN)
    draw_centered_text(draw, dcx, dcy + 16, "置信度达峰值/收敛 ?", FONT_MONO, C_INK)

    draw.line([(dcx + 172, dcy), (1710, dcy), (1710, 427)], fill=C_ACCENT, width=4)
    draw_arrow(draw, 1710, 427, 1594, 427, C_ACCENT, width=4)
    draw.rounded_rectangle([1612, 466, 1806, 540], radius=12, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 1709, 490, "No: 未收敛", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 1709, 518, "t <- t + 1 继续", FONT_SMALL, C_INK)

    draw_arrow(draw, dcx, dcy + 62, dcx, 668, C_GREEN if halted else C_INK_MUTED, width=4)
    draw.rounded_rectangle([1026, 670, 1590, 744], radius=14, fill=C_GREEN_SOFT if halted else C_MUTED_BG, outline=C_GREEN if halted else C_BORDER, width=3 if halted else 2)
    draw_centered_text(draw, 1308, 696, "Yes: 自动锁定近 100% 准确率输出", FONT_H3, C_GREEN if halted else C_INK_MUTED)
    draw_centered_text(draw, 1308, 726, "Addition / Copy 解出后自发稳定收敛！", FONT_SMALL, C_INK if halted else C_INK_MUTED)

    draw.rounded_rectangle([1026, 768, 1790, 862], radius=14, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw.text((1048, 782), f"实时置信度进度 (t = {cur_t}): {int(cur_conf * 100)}%   |   收敛停机线 = 95%", font=FONT_MONO, fill=C_GREEN if halted else C_WARN)
    draw.rounded_rectangle([1048, 818, 1768, 842], radius=8, fill=C_SURFACE)
    bw = int(720 * cur_conf)
    draw.rounded_rectangle([1048, 818, 1048 + bw, 842], radius=8, fill=C_GREEN if halted else C_ACCENT)
    thresh_x = 1048 + int(720 * 0.95)
    draw.line([(thresh_x, 812), (thresh_x, 848)], fill=C_WARN, width=3)


def render_scene_4(draw: ImageDraw.ImageDraw, p: float):
    # Left Panel: Verbatim 6 Tasks from arXiv:2409.15647 (NO fabricated numbers!)
    draw.rounded_rectangle([96, 140, 1140, 886], radius=20, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw.text((130, 166), "原论文真实成绩单：六大外推难题实测 (arXiv:2409.15647)", font=FONT_H2, fill=C_INK)

    # Table Header
    draw.rounded_rectangle([130, 214, 1106, 260], radius=10, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw.text((148, 227), "算法任务 (Table 2 模型尺寸)", font=FONT_SMALL, fill=C_INK_SEC)
    draw.text((494, 227), "训练区间", font=FONT_SMALL, fill=C_BLUE)
    draw.text((624, 227), "外推实测 (vs NTP / NTP-Pause / NTP-Loop)", font=FONT_SMALL, fill=C_GREEN)

    tasks = [
        ("Parity 奇偶校验", "1层 · 64头", "[1, 20]", "外推 >40 位仍近 100% 精确匹配", 0.04, C_BLUE),
        ("Copy 重复符号复制", "2层 · 8头", "[1, 20)", "测试 len=35 / max+10 仍近乎全对 (NTP 归零)", 0.16, C_GREEN),
        ("Binary Addition (无提示)", "3层 · 8头", "[1, 20)", "正序输出测试 len=30 仍近乎全对 (NTP 归零)", 0.28, C_GREEN),
        ("Binary Sum (反序求和)", "2层 · 16头", "[1, 20)", "测试 len=24+ 大幅胜过 NTP / Pause", 0.40, C_ACCENT),
        ("Unique Set (50词去重)", "3层 · 8头", "[1, 20)", "测试 len=35+ 精准保持首次出现顺序", 0.52, C_ACCENT),
        ("Binary Multiplication", "4层 · 8头", "[1, 12)", "步数 T=L1xL2，测试 len=16+ 稳健外推", 0.64, C_WARN),
    ]
    for ti, (tname, tsize, ttrain, tres, thresh, tcol) in enumerate(tasks):
        ry1 = 272 + ti * 98
        ry2 = ry1 + 86
        vis = p >= thresh
        draw.rounded_rectangle([130, ry1, 1106, ry2], radius=12, fill=C_MUTED_BG, outline=tcol if vis else C_BORDER, width=2)
        draw.text((148, ry1 + 14), tname, font=FONT_H3, fill=C_INK if vis else C_INK_MUTED)
        draw.text((148, ry1 + 48), tsize, font=FONT_SMALL, fill=C_INK_SEC if vis else C_INK_MUTED)
        draw.text((494, ry1 + 30), ttrain, font=FONT_MONO, fill=C_BLUE if vis else C_INK_MUTED)
        draw.text((624, ry1 + 30), tres, font=FONT_BODY, fill=C_GREEN if (vis and ti < 3) else (C_INK if vis else C_INK_MUTED))

    # Right Panel: 3 Real Ablations + Honest Paper Limitations
    draw.rounded_rectangle([1170, 140, 1824, 886], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw.rounded_rectangle([1204, 170, 1560, 212], radius=12, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=1)
    draw_centered_text(draw, 1382, 191, "三大消融实锤 + 诚实局限性", FONT_H3, C_ACCENT)
    draw.text((1204, 232), "每个模块到底贡献了什么？", font=FONT_H2, fill=C_INK)

    ab_cards = [
        ("消融 1 · 去掉 Input Injection", C_WARN, C_MUTED_BG, "Addition / Sum / Unique Set 外推显著下滑\n证明每轮回注原始输入防遗忘不可或缺"),
        ("消融 2 · Pause Token 与普通 FOP", C_BLUE, C_BLUE_SOFT, "Pause 仅加并行宽度、20倍深 FOP 极难训练\n均显著落后于浅层循环自适应深度"),
        ("消融 3 · 自发收敛决定停机策略", C_GREEN, C_GREEN_SOFT, "Addition/Copy 解出后自发稳定收敛，\n单样本 B=1 置信度停机即逼近 Oracle"),
    ]
    for ai, (at, acol, abg, ad) in enumerate(ab_cards):
        ay1 = 286 + ai * 136
        draw.rounded_rectangle([1204, ay1, 1790, ay1 + 120], radius=14, fill=abg, outline=acol, width=2)
        draw.text((1224, ay1 + 14), at, font=FONT_H3, fill=acol)
        for li, ln in enumerate(ad.split("\n")):
            draw.text((1224, ay1 + 50 + li * 30), ln, font=FONT_SMALL, fill=C_INK)

    draw.rounded_rectangle([1204, 696, 1790, 862], radius=16, fill=C_RED_SOFT, outline=C_RED, width=2)
    draw.text((1224, 712), "论文诚实局限性 (Section 7 Limitations)", font=FONT_H3, fill=C_RED)
    draw.text((1224, 748), "- 暂不支持「嵌套多循环」 (loop-in-loop)", font=FONT_SMALL, fill=C_INK)
    draw.text((1224, 780), "- 长步数端到端 BPTT 计算/显存成本偏高", font=FONT_SMALL, fill=C_INK)
    draw.text((1224, 812), "- 训练仍需预先知道任务对应循环步数 T(n)", font=FONT_SMALL, fill=C_INK)


def render_scene_5(draw: ImageDraw.ImageDraw, p: float):
    # Top Compact Summary Banner
    draw.rounded_rectangle([96, 140, 1824, 286], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=3)
    draw_centered_text(draw, 960, 178, "奠基三部曲总览 · EP.01 (2018) -> EP.02 (2023) -> EP.03 (ICLR 2025)", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 960, 232, "从「循环思维」到「可编程机」再到「端到端超长长度外推」", FONT_TITLE, C_INK)

    # 5-Column Full Comparison Matrix
    tx1, ty1, tx2, ty2 = 96, 312, 1824, 792
    draw.rounded_rectangle([tx1, ty1, tx2, ty2], radius=18, fill=C_SURFACE, outline=C_BORDER, width=2)

    cols = [
        (96, 310, "对比维度", C_MUTED_BG, C_INK_SEC),
        (310, 680, "标准 TF / CoT", C_MUTED_BG, C_WARN),
        (680, 1060, "EP.01 UT (2018)", C_BLUE_SOFT, C_BLUE),
        (1060, 1440, "EP.02 Prog (2023)", C_MUTED_BG, C_WARN),
        (1440, 1824, "EP.03 LengthGen (2025)", C_ACCENT_SOFT, C_ACCENT),
    ]
    hy1, hy2 = 312, 384
    for cx1, cx2, title, bg, col in cols:
        draw.rectangle([cx1 + 1, hy1 + 1, cx2 - 1, hy2], fill=bg)
        draw_centered_text(draw, (cx1 + cx2) / 2, (hy1 + hy2) / 2, title, FONT_H3, col)
    draw.line([(tx1, hy2), (tx2, hy2)], fill=C_BORDER, width=2)

    rows = [
        ("权重与层数", "独立堆叠 (常需20x深)", "1 共享块 + ACT 训练", "9层2头(SUBLEQ)/13层冻结", "1~4 层浅核端到端梯度训练", 0.05),
        ("架构关键机制", "位置编码 + 显式 CoT 草稿", "PE(pos) + TE(t) 二维注入", "打孔卡内存 X 自环迭代", "NoPE + Input Injection + FOP", 0.22),
        ("监督与早退", "依赖完整文本草稿标注", "ACT 门控 (PPL 319->142)", "固定周期 T 时钟步进", "课程+终局 FOP / 置信度收敛停", 0.40),
        ("核心实测指标", "max+10 外推常归零", "bAbI 0.29% / Reverse 96%", "算子误差 O(1/sqrt(m))", "Parity 40+ / Copy 35+ 近 100%", 0.58),
    ]

    row_h = (ty2 - hy2) / len(rows)
    for ri, (dim, c1, c2, c3, c4, thresh) in enumerate(rows):
        ry1 = int(hy2 + ri * row_h)
        ry2 = int(hy2 + (ri + 1) * row_h)
        if ri > 0:
            draw.line([(tx1, ry1), (tx2, ry1)], fill=C_BORDER, width=1)
        vis = p >= thresh
        draw.rectangle([1441, ry1 + 1, 1822, ry2 - 1], fill=(34, 29, 32) if vis else C_SURFACE)
        draw_centered_text(draw, (96 + 310) / 2, (ry1 + ry2) / 2, dim, FONT_H3, C_INK if vis else C_INK_MUTED)
        for cx1, cx2, txt, col in [
            (310, 680, c1, C_INK_SEC if vis else C_INK_MUTED),
            (680, 1060, c2, C_INK if vis else C_INK_MUTED),
            (1060, 1440, c3, C_INK if vis else C_INK_MUTED),
            (1440, 1824, c4, C_GREEN if (vis and ri >= 2) else (C_INK if vis else C_INK_MUTED)),
        ]:
            draw_centered_text(draw, (cx1 + cx2) / 2, (ry1 + ry2) / 2, txt, FONT_BODY, col)

    for cx1, _, _, _, _ in cols[1:]:
        draw.line([(cx1, ty1), (cx1, ty2)], fill=C_BORDER, width=2)
    draw.rounded_rectangle([1440, ty1, 1824, ty2], radius=12, fill=None, outline=C_ACCENT, width=3)

    draw.rounded_rectangle([96, 814, 1824, 880], radius=14, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(
        draw,
        960,
        847,
        "下一阶段预告：三大理论基石就位 -> 2025-2026 大规模预训练 LoopLM (Huginn-3.5B / Ouro / Pangu-Embedded)",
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
    out_mp4 = MEDIA_DIR / "ep03_length_generalization.mp4"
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
                qc_img.save(f"/tmp/ep03_qc_scene{cid}.png")

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_out}")
    return out_mp4


def main():
    chapters_json = MEDIA_DIR / "ep03_chapters.json"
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
