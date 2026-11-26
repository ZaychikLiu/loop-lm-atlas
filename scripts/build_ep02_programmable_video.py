#!/usr/bin/env python3
"""
EP.02: Looped Transformers as Programmable Computers (Giannou et al., ICML 2023, arXiv:2301.13196)
Generates Chinese narration audio (ep02_seg_01..ep02_seg_05.mp3), media/ep02_chapters.json,
and media/ep02_programmable_computer.mp4 using parallel Pillow rendering + ffmpeg.
Explicitly bridges EP.01 Universal Transformers -> EP.02 Programmable Looped Computers,
including concrete punchcard architecture, 13-layer SUBLEQ pipeline flowchart, and baselines comparison.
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
        "title": "衔接 EP.01：从「循环思考」到「可编程通用计算机」",
        "lines": [
            "欢迎来到 Loop 架构系列第二集！上一集我们拆解了 2018 年的 Universal Transformers。",
            "它靠共享单层循环加上 ACT 动态早退，证明了循环机制能带来图灵完备性与更强的算法推理能力。",
            "但当时每个任务仍要单独训练模型权重。到了 2023 年，这篇 Looped Transformers as Programmable Computers 提出一个更激进的问题：",
            "能否用一组完全冻结、绝不重新训练的静态权重，仅靠外挂循环，直接把输入序列变成可运行任意程序的计算机？",
        ],
    },
    {
        "id": 2,
        "badge": "02 / 05",
        "title": "整体架构：输入即「打孔卡」内存 + 9–13 层冻结循环核",
        "lines": [
            "我们直接看它的具体架构：论文把整个输入矩阵 X 当作计算机的统一工作内存，就像一张数字「打孔卡」。",
            "打孔卡从左到右分为三个区域：最左侧是草稿区 Scratchpad，实时存放程序计数器 PC 与标志位；",
            "中间是数据内存区 Memory，存储数值、矩阵或参数；最右侧则是只读指令区 Commands。",
            "把打孔卡送入仅需 9 到 13 层、权重完全冻结的常规 Transformer，输出矩阵原封不动回环喂给输入端，每循环一轮就是 CPU 执行一个时钟周期！",
        ],
    },
    {
        "id": 3,
        "badge": "03 / 05",
        "title": "内部网络流程图：9 层 2 头如何跑通 SUBLEQ 指令？",
        "lines": [
            "原论文精确证明：只需 9 层、每层 2 个注意力头的普通 Transformer，就能跑通图灵完备的单指令集 SUBLEQ！",
            "一条指令只有 a、b、c 三个内存地址：意思是把 mem[b] 减去 mem[a] 写回，若结果非正就跳转到指令 c。",
            "内部 9 层严格流水线化：第 1 到 2 层由 Attention 按当前 PC 取指并检查标志；第 3 到 4 层把 mem[a] 和 mem[b] 拉到草稿区；",
            "第 5 到 7 层依靠 FFN 完成减法计算、条件判断并更新 PC；最后第 8 到 9 层将结果精准写回内存，完成一个完整时钟周期。",
        ],
    },
    {
        "id": 4,
        "badge": "04 / 05",
        "title": "论文硬核指标：Table 1 硬件账单 + 误差界与局限性",
        "lines": [
            "论文最硬核的地方在于给出了精确的硬件账单：除了 9 层 2 头跑通用 SUBLEQ，扩展到 13 层、仅需 1 个注意力头，就能跑起整套高级程序栈！",
            "作者给出严谨误差界：矩阵乘法只需 2 层 1 头即可逼近任意精度；FLEQ 计算器误差按头数平方根反比收敛；矩阵求逆、幂迭代与上下文随机梯度下降 SGD 全部只占 13 层 1 头！",
            "对比传统非循环展开极其震撼：T 步程序展开需 O(T) 层物理深度会直接爆显存，而循环核永远锁死常数 O(1) 层。",
            "但也要客观看局限性：这些权重全由人工解析构造而非数据训练，且超长循环下浮点截断误差会逐渐累积，自然引出下一集问题：模型自己能学出来吗？",
        ],
    },
    {
        "id": 5,
        "badge": "05 / 05",
        "title": "三代架构对比与本集小结：看清 Attention 与 FFN 分工",
        "lines": [
            "用一张全景对比表串联前两集：标准 Transformer 深度固定，适合浅层并行特征提取；",
            "EP.01 Universal Transformer 首次用共享块循环与 ACT 早退实现动态深度思考；",
            "而 EP.02 更进一步，用 9 到 13 层冻结核证明了底层分工：Attention 担任内存读写路由，FFN 负责算术与分支跳转。",
            "你可以在下方互动课件单步调试 SUBLEQ 时钟周期，下一集我们看端到端训练如何突破百位长度外推！",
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
    tmp_dir = Path(tempfile.mkdtemp(prefix="ut_ep02_tts_"))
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
        seg_wav = tmp_dir / f"ep02_seg_0{scene['id']}.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:a", "pcm_s16le", str(seg_wav)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        seg_mp3 = MEDIA_DIR / f"ep02_seg_0{scene['id']}.mp3"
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
                "audioFile": f"./media/ep02_seg_0{scene['id']}.mp3",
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
    master_wav = tmp_dir / "ep02_master_audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(full_concat), "-c:a", "pcm_s16le", str(master_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    total_dur = ffprobe_duration(master_wav)
    return chapters_meta, master_wav, total_dur


def rebuild_master_from_existing():
    chapters_json = MEDIA_DIR / "ep02_chapters.json"
    with open(chapters_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    chapters = data["chapters"]
    tmp_dir = Path(tempfile.mkdtemp(prefix="ut_ep02_rebuild_"))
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
    master_wav = tmp_dir / "ep02_master_audio.wav"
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

    # EP.02 badge top right
    draw.rounded_rectangle([W - 468, 34, W - 72, 80], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(draw, W - 270, 57, "EP.02 · Programmable Computers (2023)", FONT_SMALL, C_INK_SEC)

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
    # Evolutionary Comparison Flowchart: Standard TF -> EP.01 UT -> EP.02 Programmable Computers
    draw.text((104, 146), "三步演进路线图：从固定前向网络，经 EP.01 动态循环，走向 EP.02 通用计算机", font=FONT_H2, fill=C_INK)

    stages = [
        (
            96,
            612,
            "Stage 0 · 标准 Transformer (2017)",
            "固定层数一次性前向",
            C_WARN,
            C_MUTED_BG,
            [
                ("架构形式", "L 个独立权重层依次堆叠"),
                ("权重状态", "针对特定任务梯度训练固定"),
                ("程序写入", "逻辑死编码在权重中，无循环"),
                ("局限性", "深度受限，无法跑多步通用算法"),
            ],
            "单次前向  L 层",
            0.0,
        ),
        (
            678,
            1194,
            "Stage 1 · EP.01 Universal TF (2018)",
            "权重共享循环 + ACT 动态早退",
            C_BLUE,
            C_BLUE_SOFT,
            [
                ("架构形式", "1 个共享 Block 循环 T 轮 + ACT"),
                ("权重状态", "需按具体任务训练（如翻译/推理）"),
                ("关键突破", "理论上首次证明「图灵完备性」"),
                ("未解问题", "换新任务仍要重训网络权重"),
            ],
            "共享循环 T 轮",
            0.25,
        ),
        (
            1260,
            1824,
            "Stage 2 · EP.02 Programmable (2023)",
            "13 层冻结核 + 打孔卡程序循环",
            C_ACCENT,
            C_ACCENT_SOFT,
            [
                ("架构形式", "9–13 层手工构造 TF 外挂自环"),
                ("权重状态", "100% 完全冻结！绝不重新训练"),
                ("程序写入", "指令直接写进输入矩阵 X 当软件"),
                ("核心本质", "每循环 1 轮 = CPU 执行 1 个时钟"),
            ],
            "9-13 层冻结 x T 周期",
            0.50,
        ),
    ]

    for idx, (x1, x2, badge, title, col, bg, rows, foot, thresh) in enumerate(stages):
        show = p >= thresh
        outline = col if show else C_BORDER
        draw.rounded_rectangle([x1, 206, x2, 836], radius=20, fill=C_SURFACE, outline=outline, width=3 if show else 2)
        draw.rounded_rectangle([x1 + 26, 234, x2 - 26, 278], radius=12, fill=bg if show else C_MUTED_BG, outline=outline, width=1)
        draw_centered_text(draw, (x1 + x2) / 2, 256, badge, FONT_H3, col if show else C_INK_MUTED)
        draw_centered_text(draw, (x1 + x2) / 2, 314, title, FONT_H2, C_INK if show else C_INK_MUTED)

        for ri, (k, v) in enumerate(rows):
            ry = 360 + ri * 96
            draw.rounded_rectangle([x1 + 26, ry, x2 - 26, ry + 78], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
            draw.text((x1 + 42, ry + 12), k, font=FONT_SMALL, fill=col if show else C_INK_MUTED)
            draw.text((x1 + 42, ry + 40), v, font=FONT_BODY, fill=C_INK if show else C_INK_MUTED)

        draw.rounded_rectangle([x1 + 56, 758, x2 - 56, 808], radius=12, fill=bg if show else C_MUTED_BG, outline=outline, width=2)
        draw_centered_text(draw, (x1 + x2) / 2, 783, foot, FONT_MONO, col if show else C_INK_MUTED)

        if idx < 2:
            nx1 = stages[idx + 1][0]
            draw_arrow(draw, x2 + 6, 520, nx1 - 6, 520, col if show else C_BORDER, width=4)

    draw.rounded_rectangle([96, 854, 1824, 896], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(
        draw,
        960,
        875,
        "核心对比：EP.01 把循环当「自适应推理深度」，EP.02 把循环当「通用 CPU 时钟周期」",
        FONT_BODY,
        C_INK_SEC,
    )


def render_scene_2(draw: ImageDraw.ImageDraw, p: float):
    # Top Architecture Diagram: Punchcard Input Matrix X -> Frozen 13-Layer Transformer -> Loopback
    draw.rounded_rectangle([96, 138, 1824, 888], radius=22, fill=C_SURFACE, outline=C_BORDER, width=2)

    cycle = 1 + int((p * 4.0) % 4)
    draw.text((132, 162), f"EP.02 系统架构图：打孔卡输入矩阵 X  <->  9–13 层冻结循环核 (周期 t = {cycle})", font=FONT_H2, fill=C_INK)

    # Punchcard Container (Top Block)
    px1, py1, px2, py2 = 132, 224, 1620, 446
    draw.rounded_rectangle([px1, py1, px2, py2], radius=18, fill=C_MUTED_BG, outline=C_BLUE, width=2)
    draw.text((156, 238), "统一工作内存矩阵 X (宽度 O(log n + N) 或 O(d)) —— 数字「打孔卡」", font=FONT_H3, fill=C_BLUE)

    sections = [
        (156, 594, "1. Scratchpad 草稿区", C_ACCENT, C_ACCENT_SOFT, [
            ("PC", f"0x0{cycle-1}"),
            ("Flag", "0 / <=0"),
            ("OpA", "mem[a]"),
            ("OpB", "mem[b]"),
        ]),
        (618, 1110, "2. Data Memory 数据内存区", C_GREEN, C_GREEN_SOFT, [
            ("m[0]", "x0 = 8"),
            ("m[1]", "x1 = 3"),
            ("m[2]", "res = 5"),
            ("m[3]", "SGD w"),
        ]),
        (1134, 1596, "3. Commands 只读指令区", C_BLUE, C_BLUE_SOFT, [
            ("Inst0", "SUBLEQ"),
            ("Inst1", "(a,b,c)"),
            ("Inst2", "FLEQ"),
            ("Inst3", "HALT"),
        ]),
    ]

    for sx1, sx2, stitle, col, bg, slots in sections:
        draw.rounded_rectangle([sx1, 276, sx2, 424], radius=14, fill=C_SURFACE, outline=col, width=2)
        draw.text((sx1 + 16, 288), stitle, font=FONT_H3, fill=col)
        slot_w = (sx2 - sx1 - 52) / len(slots)
        for si, (k, v) in enumerate(slots):
            bx1 = int(sx1 + 14 + si * (slot_w + 8))
            bx2 = int(bx1 + slot_w)
            active = (cycle % 2 == 1 and si == 0) or (cycle % 2 == 0 and si == 2)
            draw.rounded_rectangle([bx1, 328, bx2, 410], radius=10, fill=bg if active else C_MUTED_BG, outline=col if active else C_BORDER, width=2 if active else 1)
            draw_centered_text(draw, (bx1 + bx2) / 2, 354, k, FONT_MONO, col)
            draw_centered_text(draw, (bx1 + bx2) / 2, 386, v, FONT_SMALL, C_INK)

    # Parallel forward arrows downward
    for ax in [375, 864, 1365]:
        draw_arrow(draw, ax, 448, ax, 534, C_INK, width=3)
    draw_centered_text(draw, 876, 492, "整张矩阵 X_(t) 并行送入循环核（SUBLEQ 只需 9 层 2 头 · 矩阵求逆/SGD 只需 13 层 1 头）", FONT_BODY, C_INK_SEC)

    # Bottom Block: Frozen 9-13 Layer Transformer
    fx1, fy1, fx2, fy2 = 132, 536, 1620, 774
    draw.rounded_rectangle([fx1, fy1, fx2, fy2], radius=18, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=3)
    draw_centered_text(draw, 876, 574, "Frozen Transformer Loop Core (9 层 SUBLEQ / 13 层 FLEQ · 手工静态权重)", FONT_H2, C_ACCENT)

    layer_groups = [
        (164, 510, "L1 - L2: 取指与标志", "Attention 按 PC 对齐指令列", C_BLUE),
        (530, 876, "L3 - L4: 读双操作数", "Attention 复制 mem[a], mem[b]", C_BLUE),
        (896, 1242, "L5 - L7: 算术与分支", "ReLU FFN 减法、判断并更新 PC", C_ACCENT),
        (1262, 1588, "L8 - L9(13): 写回内存", "Attention 掩码写回 mem[b] 与状态", C_GREEN),
    ]
    for gx1, gx2, gt, gd, gcol in layer_groups:
        draw.rounded_rectangle([gx1, 614, gx2, 748], radius=12, fill=C_SURFACE, outline=gcol, width=2)
        draw_centered_text(draw, (gx1 + gx2) / 2, 650, gt, FONT_H3, gcol)
        draw_centered_text(draw, (gx1 + gx2) / 2, 694, gd, FONT_SMALL, C_INK_SEC)

    # Loopback channel on right side
    draw.line([(1620, 655), (1716, 655), (1716, 335)], fill=C_ACCENT, width=5)
    draw_arrow(draw, 1716, 335, 1624, 335, C_ACCENT, width=5)

    loop_frac = (p * 3.8) % 1.0
    if loop_frac < 0.2:
        lx = 1620 + 96 * (loop_frac / 0.2)
        ly = 655
    elif loop_frac < 0.8:
        lx = 1716
        ly = 655 - 320 * ((loop_frac - 0.2) / 0.6)
    else:
        lx = 1716 - 92 * ((loop_frac - 0.8) / 0.2)
        ly = 335
    draw.ellipse([lx - 11, ly - 11, lx + 11, ly + 11], fill=C_WARN, outline=C_INK, width=2)

    draw.rounded_rectangle([1634, 434, 1802, 560], radius=14, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw_centered_text(draw, 1718, 466, "状态回环", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 1718, 502, "X_(t+1)=F(X_t)", FONT_MONO, C_INK)
    draw_centered_text(draw, 1718, 534, "1 循环 = 1 时钟", FONT_SMALL, C_GREEN)

    # Bottom takeaway strip
    draw.rounded_rectangle([132, 800, 1790, 862], radius=12, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(
        draw,
        961,
        831,
        "与传统程序的映射：Commands = ROM 代码段 | Memory = RAM 变量区 | Scratchpad = CPU 寄存器组",
        FONT_BODY,
        C_INK_SEC,
    )


def render_scene_3(draw: ImageDraw.ImageDraw, p: float):
    # Concrete 4-stage SUBLEQ internal execution flowchart (Lemma 1: 9 layers, 2 heads) + Live trace
    draw.rounded_rectangle([96, 138, 1824, 888], radius=22, fill=C_SURFACE, outline=C_BORDER, width=2)

    stage = min(3, int(p * 4.0))
    draw.text((132, 162), "9 层 2 头网络内部执行流程图：单周期跑通 OISC 通用指令 SUBLEQ (Lemma 1)", font=FONT_H2, fill=C_INK)

    # Instruction definition bar
    draw.rounded_rectangle([132, 212, 1788, 280], radius=14, fill=C_MUTED_BG, outline=C_BLUE, width=2)
    draw_centered_text(
        draw,
        960,
        246,
        "指令语义：mem[b] <- mem[b] - mem[a] ；若结果 <= 0 则 PC <- c（跳转），宽度仅需 O(log n + N)",
        FONT_H3,
        C_BLUE,
    )

    # Horizontal 4-Stage Pipeline Flowchart
    cards = [
        ("Stage 1 · L1 - L2", "指令取指 & Flag 检测", "2-Head Attention 寻址", "对比列地址 == PC\n从指令区读取 (a, b, c)\n检测 Halt / Flag 标志位", "输入: PC -> 指令 (a,b,c)", C_BLUE, C_BLUE_SOFT),
        ("Stage 2 · L3 - L4", "读取双操作数到草稿区", "Attention 并行读内存", "分别匹配内存地址 a 与 b\n将 mem[a] 与 mem[b] 数值\n拷贝进 Scratchpad 暂存列", "读入: mem[a]=3, mem[b]=8", C_BLUE, C_BLUE_SOFT),
        ("Stage 3 · L5 - L7", "算术计算 & 分支判断", "ReLU FFN 非线性执行", "FFN 计算新值 v = mem[b]-mem[a]\n用阶跃阈值检验 v <= 0 ?\n决定 PC' = c 或 PC + 1", "算出: v=5 (>0), PC'=PC+1", C_ACCENT, C_ACCENT_SOFT),
        ("Stage 4 · L8 - L9", "结果写回 & 清空草稿", "Attention 掩码写回", "仅匹配目标列地址 b\n把计算结果 v 覆盖写入 mem[b]\n重置临时列，输出 X_(t+1)", "写回: mem[b] <- 5", C_GREEN, C_GREEN_SOFT),
    ]

    for i, (sbadge, stitle, srole, sdesc, strace, scol, sbg) in enumerate(cards):
        cx1 = 132 + i * 422
        cx2 = cx1 + 378
        cy1, cy2 = 312, 650
        is_act = i == stage
        done = i < stage
        border_c = scol if is_act else (C_GREEN if done else C_BORDER)
        fill_c = sbg if is_act else C_MUTED_BG

        draw.rounded_rectangle([cx1, cy1, cx2, cy2], radius=16, fill=fill_c, outline=border_c, width=3 if is_act else 2)
        draw.rounded_rectangle([cx1 + 20, cy1 + 18, cx2 - 20, cy1 + 54], radius=10, fill=C_SURFACE, outline=border_c, width=1)
        draw_centered_text(draw, (cx1 + cx2) / 2, cy1 + 36, sbadge, FONT_MONO, scol if (is_act or done) else C_INK_MUTED)

        draw_centered_text(draw, (cx1 + cx2) / 2, cy1 + 88, stitle, FONT_H3, C_INK if (is_act or done) else C_INK_MUTED)
        draw.rounded_rectangle([cx1 + 42, cy1 + 114, cx2 - 42, cy1 + 146], radius=8, fill=C_SURFACE)
        draw_centered_text(draw, (cx1 + cx2) / 2, cy1 + 130, srole, FONT_SMALL, scol)

        for li, ln in enumerate(sdesc.split("\n")):
            draw_centered_text(draw, (cx1 + cx2) / 2, cy1 + 188 + li * 34, ln, FONT_BODY, C_INK if is_act else C_INK_SEC)

        draw.rounded_rectangle([cx1 + 20, cy2 - 54, cx2 - 20, cy2 - 16], radius=8, fill=C_SURFACE, outline=scol if is_act else C_BORDER, width=1)
        draw_centered_text(draw, (cx1 + cx2) / 2, cy2 - 35, strace, FONT_SMALL, scol if is_act else C_INK_SEC)

        if i < 3:
            draw_arrow(draw, cx2 + 4, 480, cx2 + 40, 480, C_ACCENT if is_act else C_INK_MUTED, width=4)

    # Bottom Live CPU Cycle Trace + Loopback bar
    draw.rounded_rectangle([132, 682, 1788, 860], radius=16, fill=C_MUTED_BG, outline=C_ACCENT, width=2)
    trace_msgs = [
        "当前执行 [Stage 1 · L1-L2]：2-Head Attention 检索 PC=0 -> 取出指令 SUBLEQ(a=1, b=0, c=2)",
        "当前执行 [Stage 2 · L3-L4]：Attention 把内存 mem[1]=3 与 mem[0]=8 并行拉进 Scratchpad 操作数列",
        "当前执行 [Stage 3 · L5-L7]：ReLU FFN 计算 mem[0] - mem[1] = 5；判断 5 > 0 不跳转，设新 PC = 1",
        "当前执行 [Stage 4 · L8-L9]：Attention 将 5 写回 mem[0]，X_(t+1) 经外部自环开启下一周期！",
    ]
    draw_centered_text(draw, 960, 736, trace_msgs[stage], FONT_H3, C_INK)

    reg_pills = [
        ("PC 计数器", "0 -> 1" if stage >= 2 else "0", C_BLUE),
        ("读入 mem[a]", "3" if stage >= 1 else "--", C_BLUE),
        ("读取/更新 mem[b]", "8 -> 5" if stage >= 3 else ("8" if stage >= 1 else "--"), C_GREEN),
        ("FFN 算术结果", "5 (> 0)" if stage >= 2 else "待计算", C_ACCENT),
        ("模型硬件预算", "9 层 · 2 头 · O(1)", C_WARN),
    ]
    for ri, (rk, rv, rcol) in enumerate(reg_pills):
        rx1 = 160 + ri * 324
        rx2 = rx1 + 300
        draw.rounded_rectangle([rx1, 774, rx2, 842], radius=10, fill=C_SURFACE, outline=rcol, width=1)
        draw.text((rx1 + 16, 784), rk, font=FONT_SMALL, fill=C_INK_SEC)
        draw.text((rx1 + 16, 810), rv, font=FONT_MONO, fill=rcol)


def render_scene_4(draw: ImageDraw.ImageDraw, p: float):
    # Left Panel: Verbatim Table 1 Hardware Budget + Error Guarantees
    draw.rounded_rectangle([96, 146, 1004, 880], radius=20, fill=C_SURFACE, outline=C_BLUE, width=2)
    draw.rounded_rectangle([130, 176, 510, 218], radius=12, fill=C_BLUE_SOFT, outline=C_BLUE, width=1)
    draw_centered_text(draw, 320, 197, "原论文 Table 1 精确硬件规格指标", FONT_H3, C_BLUE)
    draw.text((130, 238), "每种程序需要多少层、多少头、误差多大？", font=FONT_H2, fill=C_INK)

    draw.rounded_rectangle([130, 294, 970, 344], radius=10, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw.text((152, 309), "模拟程序 / 算子", font=FONT_H3, fill=C_INK_SEC)
    draw.text((494, 309), "层数 & 头数", font=FONT_H3, fill=C_ACCENT)
    draw.text((696, 309), "理论误差 / 宽度界", font=FONT_H3, fill=C_GREEN)

    specs = [
        ("SUBLEQ 通用单指令 CPU", "图灵完备基准 (Lemma 1)", "9 层 · 2 头", "宽度 O(log n + N)", 0.05),
        ("矩阵乘法 / 转置算子", "数值线性代数基本积木", "2 层 / 4 层 · 1 头", "误差 <= eps, 宽 O(d)", 0.22),
        ("科学计算器 (+ - x / sqrt %)", "基于 FLEQ + Barron 逼近", "FLEQ 架构 (m 头)", "误差 O(1/sqrt(m))~O(1/m)", 0.40),
        ("矩阵求逆 / 幂迭代 / SGD", "推理期跑上下文反向传播", "13 层 · 1 头", "固定 13 层逼近迭代收敛", 0.58),
    ]
    for si, (sname, ssub, slayers, serr, thresh) in enumerate(specs):
        ry1 = 358 + si * 124
        ry2 = ry1 + 108
        vis = p >= thresh
        draw.rounded_rectangle([130, ry1, 970, ry2], radius=14, fill=C_MUTED_BG, outline=C_BLUE if vis else C_BORDER, width=2)
        draw.text((152, ry1 + 20), sname, font=FONT_H3, fill=C_INK if vis else C_INK_MUTED)
        draw.text((152, ry1 + 58), ssub, font=FONT_SMALL, fill=C_INK_SEC if vis else C_INK_MUTED)
        draw.text((494, ry1 + 38), slayers, font=FONT_MONO, fill=C_ACCENT if vis else C_INK_MUTED)
        draw.text((696, ry1 + 38), serr, font=FONT_MONO, fill=C_GREEN if vis else C_INK_MUTED)

    # Right Panel: O(T) vs O(1) Complexity + Honest Limitations
    draw.rounded_rectangle([1034, 146, 1824, 880], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=2)
    draw.rounded_rectangle([1068, 176, 1410, 218], radius=12, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=1)
    draw_centered_text(draw, 1239, 197, "深度复杂度对比 & 诚实局限", FONT_H3, C_ACCENT)
    draw.text((1068, 238), "层数 O(1) 解耦 vs 手工构造限制", font=FONT_H2, fill=C_INK)

    # Unrolled vs Looped subcard
    draw.rounded_rectangle([1068, 294, 1790, 566], radius=16, fill=C_MUTED_BG, outline=C_GREEN, width=2)
    draw.text((1094, 314), "物理深度与程序步数 T 的复杂度对比", font=FONT_H3, fill=C_GREEN)

    draw.rounded_rectangle([1094, 358, 1764, 444], radius=12, fill=C_RED_SOFT, outline=C_RED, width=1)
    draw.text((1114, 372), "非循环硬展开 (如标准 SGD 展开): 需要 O(T) 层物理深度", font=FONT_BODY, fill=C_RED)
    draw.text((1114, 404), "每多迭代 1 步就必须多堆 1 块权重 -> 显存爆炸、无法外推", font=FONT_SMALL, fill=C_INK_SEC)

    t_dyn = 10 + int(ease_out(min(1.0, p * 1.4)) * 990)
    draw.rounded_rectangle([1094, 460, 1764, 548], radius=12, fill=C_GREEN_SOFT, outline=C_GREEN, width=2)
    draw.text((1114, 474), f"EP.02 循环引擎: 恒定 O(1) = 9~13 层 x 时间循环 T = {t_dyn}", font=FONT_BODY, fill=C_GREEN)
    draw.text((1114, 506), "权重大小彻底与步数 T 解耦，程序想跑多少周期只取决于输入！", font=FONT_SMALL, fill=C_INK)

    # Honest Limitations subcard
    draw.rounded_rectangle([1068, 590, 1790, 848], radius=16, fill=C_ACCENT_SOFT, outline=C_ACCENT, width=2)
    draw.text((1094, 614), "读论文必看的诚实局限性 (Limitations)", font=FONT_H3, fill=C_ACCENT)
    draw.text((1094, 658), "- 局限 1：权重为数学人工解析构造，不是从数据端到端学出的", font=FONT_BODY, fill=C_INK)
    draw.text((1094, 700), "- 局限 2：数值算法依赖头数 m 与位宽 N，超长循环会累积截断误差", font=FONT_BODY, fill=C_INK)
    draw.text((1094, 742), "-> 核心悬念：不写死权重、全靠梯度端到端训练，能学会超长外推吗？", font=FONT_H3, fill=C_WARN)
    draw.text((1094, 788), "（这就是下一集 EP.03 要解决的核心问题！）", font=FONT_BODY, fill=C_BLUE)


def render_scene_5(draw: ImageDraw.ImageDraw, p: float):
    # Top Compact Summary
    draw.rounded_rectangle([110, 146, 1810, 294], radius=20, fill=C_SURFACE, outline=C_ACCENT, width=3)
    draw_centered_text(draw, 960, 184, "EP.02 小结 · Looped Transformers as Programmable Computers (ICML 2023)", FONT_H3, C_ACCENT)
    draw_centered_text(draw, 960, 238, "打孔卡内存 X  ×  9–13 层冻结循环  ×  Attention(读写) + FFN(计算分支)", FONT_TITLE, C_INK)

    # 4-Column Comparison Matrix bridging Standard TF -> EP.01 UT -> EP.02 Programmable Computers
    tx1, ty1, tx2, ty2 = 110, 320, 1810, 786
    draw.rounded_rectangle([tx1, ty1, tx2, ty2], radius=18, fill=C_SURFACE, outline=C_BORDER, width=2)

    cols = [
        (110, 340, "核心维度", C_MUTED_BG, C_INK_SEC),
        (340, 810, "标准 Transformer (2017)", C_MUTED_BG, C_WARN),
        (810, 1300, "EP.01 Universal TF (2018)", C_BLUE_SOFT, C_BLUE),
        (1300, 1810, "EP.02 Programmable (2023)", C_ACCENT_SOFT, C_ACCENT),
    ]
    hy1, hy2 = 320, 392
    for cx1, cx2, title, bg, col in cols:
        draw.rectangle([cx1 + 1, hy1 + 1, cx2 - 1, hy2], fill=bg)
        draw_centered_text(draw, (cx1 + cx2) / 2, (hy1 + hy2) / 2, title, FONT_H3, col)
    draw.line([(tx1, hy2), (tx2, hy2)], fill=C_BORDER, width=2)

    rows = [
        ("角色与隐喻", "固定深度前向特征提取器", "按题难度循环思考的解题者", "把输入序列当软件的通用 CPU", 0.05),
        ("层数与头数", "L 个独立层，深度被参数锁死", "1 共享块循环 (bAbI 0.29% 错)", "9 层 2 头 SUBLEQ / 13 层 1 头 SGD", 0.22),
        ("算力与误差界", "固定跑完 L 层，无状态回写", "ACT 早退 LAMBADA PPL=142", "O(1) 构造，计算器误差 O(1/sqrt(m))", 0.40),
        ("启发与接力", "确立横向自注意力并行范式", "首证循环架构具备图灵完备性", "人工证明上限 -> EP.03 探索端到端学", 0.58),
    ]

    row_h = (ty2 - hy2) / len(rows)
    for ri, (dim, c1, c2, c3, thresh) in enumerate(rows):
        ry1 = int(hy2 + ri * row_h)
        ry2 = int(hy2 + (ri + 1) * row_h)
        if ri > 0:
            draw.line([(tx1, ry1), (tx2, ry1)], fill=C_BORDER, width=1)
        vis = p >= thresh
        draw.rectangle([1301, ry1 + 1, 1808, ry2 - 1], fill=(34, 29, 32) if vis else C_SURFACE)
        draw_centered_text(draw, (110 + 340) / 2, (ry1 + ry2) / 2, dim, FONT_H3, C_INK if vis else C_INK_MUTED)
        for cx1, cx2, txt, col in [
            (340, 810, c1, C_INK_SEC if vis else C_INK_MUTED),
            (810, 1300, c2, C_INK if vis else C_INK_MUTED),
            (1300, 1810, c3, C_GREEN if (vis and ri >= 2) else (C_INK if vis else C_INK_MUTED)),
        ]:
            draw_centered_text(draw, (cx1 + cx2) / 2, (ry1 + ry2) / 2, txt, FONT_BODY, col)

    for cx1, _, _, _, _ in cols[1:]:
        draw.line([(cx1, ty1), (cx1, ty2)], fill=C_BORDER, width=2)
    draw.rounded_rectangle([1300, ty1, 1810, ty2], radius=12, fill=None, outline=C_ACCENT, width=3)

    draw.rounded_rectangle([110, 808, 1810, 876], radius=14, fill=C_MUTED_BG, outline=C_BORDER, width=1)
    draw_centered_text(
        draw,
        960,
        842,
        "思考连接：EP.02 靠手工权重证明了可编程极限 -> 下一集 EP.03 看如何靠梯度训练自己学会长度外推！",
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
    out_mp4 = MEDIA_DIR / "ep02_programmable_computer.mp4"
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
                qc_img.save(f"/tmp/ep02_qc_scene{cid}.png")

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="ignore")
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}): {stderr_out}")
    return out_mp4


def main():
    chapters_json = MEDIA_DIR / "ep02_chapters.json"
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
