#!/usr/bin/env python3
"""
Synchronize all 82 Loop Language Model episodes (EP.01 - EP.82) into
index.html.
100% file:// offline compatible (embeds trimmed chapter metadata & Mode B specs).
"""

import json
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"
MEDIA_DIR = BASE_DIR / "media"
INDEX_HTML = BASE_DIR / "index.html"

sys.path.insert(0, str(SCRIPTS_DIR))
from ep05_08_specs import EPISODES_A
from ep09_12_specs import EPISODES_B
from ep13_16_specs import EPISODES_C
from ep17_23_specs import EPISODES_17_23
from ep24_29_specs import EPISODES_24_29
from ep30_36_specs import EPISODES_30_36
from ep37_43_specs import EPISODES_37_43
from ep44_49_specs import EPISODES_44_49
from ep50_54_specs import EPISODES_50_54
from ep55_61_specs import EPISODES_55_61
from ep62_67_specs import EPISODES_62_67
from ep68_73_specs import EPISODES_68_73
from ep74_78_specs import EPISODES_74_78
from ep79_82_specs import EPISODES_79_82


ALL_SPEC_LISTS = [
    EPISODES_A,
    EPISODES_B,
    EPISODES_C,
    EPISODES_17_23,
    EPISODES_24_29,
    EPISODES_30_36,
    EPISODES_37_43,
    EPISODES_44_49,
    EPISODES_50_54,
    EPISODES_55_61,
    EPISODES_62_67,
    EPISODES_68_73,
    EPISODES_74_78,
    EPISODES_79_82,
]

# Clean non-truncated short titles for legacy EP.01-EP.04 chapters
EP01_04_SHORT_TITLES = {
    "chapters.json": [
        "RNN vs Transformer",
        "横向并行×纵向循环",
        "ACT 动态早退",
        "WMT / bAbI / LAMBADA",
        "EP.01 三词小结",
    ],
    "ep02_chapters.json": [
        "循环→可编程计算机",
        "打孔卡内存+冻结核",
        "9层2头跑 SUBLEQ",
        "硬件账单与误差界",
        "Attention/FFN 分工",
    ],
    "ep03_chapters.json": [
        "端到端超长外推",
        "n-RASP-L+NoPE+注入",
        "课程 FOP vs 自动停机",
        "六大外推实测+局限",
        "奠基三部曲总对比",
    ],
    "ep04_chapters.json": [
        "从玩具迈向 800B",
        "2+4r+2 三明治架构",
        "T-BPTT 与 KL 早退",
        "Huginn 越级战绩",
        "P-R-C 范式开启",
    ],
}


def _make_catalog():
    spec_map = {}
    for lst in ALL_SPEC_LISTS:
        for sp in lst:
            spec_map[sp["id"]] = sp

    # Legacy EP.01-EP.16 mapped to Zotero-aligned 9-track taxonomy (preserving exact media filenames)
    catalog = [
        # t1: 01 综述与理论奠基 (10 eps: ep01-03 + ep17-23)
        ("ep01", "ep01", "t1", "EP.01 · Universal TF (2018)", "chapters.json", "universal_transformer_explainer.mp4",
         "1807.03819 · Dehghani et al. (ICLR 2019)：Weight-sharing 循环深度 + ACT 动态停机开山之作，bAbI 错误率 0.29%，LAMBADA PPL 降至 142。"),
        ("ep02", "ep02", "t1", "EP.02 · 图灵可编程机 (2023)", "ep02_chapters.json", "ep02_programmable_computer.mp4",
         "2301.13196 · Giannou et al. (ICML 2023)：9 层 2 头 SUBLEQ 通用计算机与 13 层 1 头 SGD/幂迭代构造证明，揭示循环 O(1) 物理层图灵完备性。"),
        ("ep03", "ep03", "t1", "EP.03 · 长度外推 (2025.01)", "ep03_chapters.json", "ep03_length_generalization.mp4",
         "2409.15647 · Fan et al. (ICLR 2025)：NoPE + Input Injection + FOP 课程，1-4 层浅核用 n<=20 短样本训练，端到端外推至 40-100 长度。"),
        ("ep17", "ep17", "t1", "EP.17 · Internalizing CoT (2026.10)", "ep17_chapters.json", spec_map["ep17"]["mp4_name"],
         "2610.25998 · Kehang Zhou & Lu：O(1) 常数比特循环解码器同余队列 + KV 缓存，从形式理论连续插值显式 CoT 与隐式 Loop。"),
        ("ep18", "ep18", "t1", "EP.18 · Log-Depth TF (2025.03)", "ep18_chapters.json", spec_map["ep18"]["mp4_name"],
         "2503.03961 · Merrill & Sabharwal：证明 O(log n) 深度一致性 UT 突破常深度 TC⁰，精确刻画 NC¹ / NL 表达边界。"),
        ("ep19", "ep19", "t1", "EP.19 · Latent Thoughts (2025.02)", "ep19_chapters.json", spec_map["ep19"]["mp4_name"],
         "2502.17416 · Saunshi et al.：电路复杂度与 1.5B/250B 预训练实证 Loop 在数学推理与多跳原语相对深层基线的表达红利。"),
        ("ep20", "ep20", "t1", "EP.20 · Serial Scaling (2025.07)", "ep20_chapters.json", spec_map["ep20"]["mp4_name"],
         "2507.12549 · Yuxi Liu et al.：提出串行扩展假说 (TC < P)，证明并行的横向宽度与固定维度扩散无法替代串行思维深度。"),
        ("ep21", "ep21", "t1", "EP.21 · Layers as Painters (2024.07)", "ep21_chapters.json", spec_map["ep21"]["mp4_name"],
         "2407.09298 · Qi Sun et al.：中间层同表征空间连续“上色”实证，Looped Parallel 3X 最优且发现数学对层序高度敏感。"),
        ("ep22", "ep22", "t1", "EP.22 · Hopping Too Late (2024.06)", "ep22_chapters.json", spec_map["ep22"]["mp4_name"],
         "2406.12775 · Eden Biran et al.：8.2 万两跳实体测试定位早层解桥接→中层传信天花板，Back-patching 无训练救回 32%–66% 错题。"),
        ("ep23", "ep23", "t1", "EP.23 · LoopLM 全景综述 (2026.10)", "ep23_chapters.json", spec_map["ep23"]["mp4_name"],
         "Preprints 202610.1404 · Azizi et al.：梳理 557 篇论文与 822 条对比，建立 N_eff 统一账本与 r^0.46 等效参量律。"),

        # t2: 02 稠密预训练与配方 (11 eps: ep04,05,06,08,10,12,14,15,16,24,25)
        ("ep04", "ep04", "t2", "EP.04 · Huginn-3.5B (2025.02)", "ep04_chapters.json", "ep04_huginn_latent_reasoning.mp4",
         "2502.05171 · Geiping et al. (NeurIPS 2025)：2+4r+2 三明治架构 800B Token 预训练，r=32 等效 132 层，GSM8K 42.08% / MATH 12.58% 越级挑战 7B。"),
        ("ep05", "ep05", "t2", "EP.05 · Ouro LoopLM (2025.10)", "ep05_chapters.json", "ep05_ouro_looplm.mp4",
         "2510.25741 · Rui-Jie Zhu et al. (ByteDance Seed)：7.7T Token 预训练 + 熵正则早退门控，1.4B/2.6B 追平甚至反超 4B-12B 旗舰，解码末步 KV 省 4x。"),
        ("ep06", "ep06", "t2", "EP.06 · Loop-μP (2026.06)", "ep06_chapters.json", "ep06_loop_mup.mp4",
         "2606.18524 · Shaowen Wang et al.：无限宽极限推导共享层残差必须按 Θ(1/N) 缩放，实现学习率跨循环次数 N=2..32 零样本迁移。"),
        ("ep08", "ep08", "t2", "EP.08 · DeepLoop (2026.07)", "ep08_chapters.json", "ep08_deeploop.mp4",
         "2607.13491 · Shuzhen Li et al.：Unified Post-LN + Sandwich 稳定配方 + 指数翻倍 (1/4→1/2)，稳控深轮梯度爆并补齐标准 Pre-LN 对照。"),
        ("ep10", "ep10", "t2", "EP.10 · 有效循环解剖 (2026.09)", "ep10_chapters.json", "ep10_effective_recurrence.mp4",
         "2609.36636 · Zhuang et al.：揭示 2x 外推知识腰斩坑，用 Muon + History Window w=1/4 + 重缩放时间步长破局。"),
        ("ep12", "ep12", "t2", "EP.12 · Closing the Loop (2026.10)", "ep12_chapters.json", "ep12_closing_loop.mp4",
         "2610.00673 · Marchenko et al.：将 Ouro 5 阶段 7.7T 砍成 2 阶段 310B（仅 3% 算力），单标量转 Qwen3-1.7B + 自投机提速 1.65x。"),
        ("ep14", "ep14", "t2", "EP.14 · Done Right Part I (2026.10)", "ep14_chapters.json", "ep14_done_right_part1.mp4",
         "2610.23036 · Benhao Huang et al.：730M & 8B-A0.8B 受控对决，三明治拓扑 MATH500 胜 +12 分，8B MoE 以 1/4 参数击败 32B 基线。"),
        ("ep15", "ep15", "t2", "EP.15 · Done Right Part II (2026.10)", "ep15_chapters.json", "ep15_done_right_part2.mp4",
         "2610.06833 · Benhao Huang et al.：OrthoInj 正交注入 + 熵正则深度先验守住 3x KV 共享 + 蒸馏 Prefill 快 1.79x + RL 复用快 2.02x。"),
        ("ep16", "ep16", "t2", "EP.16 · How to Loop (2026.10)", "ep16_chapters.json", "ep16_how_to_loop.mp4",
         "2610.40325 · Ekbote et al. (Meta FAIR & MIT)：70M-1B/155B Tok 实战指南，省参选 Full-Stack，省算力选 Middle-Stack + Loop-LoRA。"),
        ("ep24", "ep24", "t2", "EP.24 · Parcae 稳定缩放律 (2026.04)", "ep24_chapters.json", spec_map["ep24"]["mp4_name"],
         "2604.12946 · Hayden Prairie et al.：负对角 ZOH 离散化根治 ρ(A)≥1 残差爆炸，拟合 IsoFLOP 最优循环幂律与指数衰减律。"),
        ("ep25", "ep25", "t2", "EP.25 · 模型生长×循环 (2026.09)", "ep25_chapters.json", spec_map["ep25"]["mp4_name"],
         "2609.19107 · Zixi Chen et al.：P-C-D 边界算子 + K=2→4 中途生长，受限多 Epoch 语料下最优循环乘数跃升并省算力 2.2x。"),

        # t3: 03 Looped MoE 与扩展律 (8 eps: ep07,09,11,13,26,27,28,29)
        ("ep07", "ep07", "t3", "EP.07 · Loopie MoE (2026.07)", "ep07_chapters.json", "ep07_loopie.mp4",
         "2607.16051 · Zitian Gao et al.：逐层连续循环 r=2 省下 50% 层参投给更宽维度，20B-A2B 等墙钟超越 30B-A3B，BBH +3.9 / GSM8K +3.6。"),
        ("ep09", "ep09", "t3", "EP.09 · SMELT MoE (2026.09)", "ep09_chapters.json", "ep09_smelt_moe.mp4",
         "2609.01343 · Shaowen Wang et al.：严守 FLOPs/参/KV 三对齐，0.1B-54B 144 组实验实测同损失省 6.8%-18.0% 训练算力。"),
        ("ep11", "ep11", "t3", "EP.11 · Loop MoE 扩展律 (2026.09)", "ep11_chapters.json", "ep11_loop_moe_laws.mp4",
         "2609.40316 · Yanbei Chen et al.：首个 (N_act, D, R, E) 联合缩放律 (RMSE 0.0037)，稀疏赚 ~3x 参效、循环赚 ~2x 推理参效。"),
        ("ep13", "ep13", "t3", "EP.13 · LOOM 9-12轮 MoE (2026.10)", "ep13_chapters.json", "ep13_loom_moe.mp4",
         "2610.01153 · Di He et al.：1/(H√M) + Per-Loop 路由 + EMA Looping Residual + K=3 分段反传，1.7B/60B 扩至 H=9 (135L) 均分涨 +5.3%。"),
        ("ep26", "ep26", "t3", "EP.26 · Sparse UT (2023.10)", "ep26_chapters.json", spec_map["ep26"]["mp4_name"],
         "2310.07096 · Shawn Tan et al.：SMoE + MoMHA 路由 Q 共享 KV + Stick-Breaking 早退，66M 少半算力击败 210M Transformer Big。"),
        ("ep27", "ep27", "t3", "EP.27 · Foil-1 打平 MoE (2026.09)", "ep27_chapters.json", spec_map["ep27"]["mp4_name"],
         "2609.35751 · Shouren Wang et al.：打破跨轮专家锁死！展平专家全池 + 每轮解绑注意力，100BT 验证损失稳定胜出并提 MMR 判据。"),
        ("ep28", "ep28", "t3", "EP.28 · HRM-Text 文本预训 (2026.05)", "ep28_chapters.json", spec_map["ep28"]["mp4_name"],
         "2605.20613 · Guan Wang et al.：H2L3 等效 128 层 + MagicNorm + 截断反传，$1,472 训 1B 刷爆 MATH/GSM8K 并剖析 PrefixLM 控制变量。"),
        ("ep29", "ep29", "t3", "EP.29 · ParScale 并行律 (2025.05)", "ep29_chapters.json", spec_map["ep29"]["mp4_name"],
         "2505.10475 · Mouxiang Chen et al.：P 路软前缀横向并行流缩放律 (R²=0.9987)，仅 +0.2% 参数/路，1.8B GSM8K +34% 相对提升。"),

        # t4: 04 深度残差与跨层连接 (7 eps: ep30-36)
        ("ep30", "ep30", "t4", "EP.30 · DepthBench (2026.09)", "ep30_chapters.json", spec_map["ep30"]["mp4_name"],
         "2609.32534 · Keyu Wang et al.：证明 Pre-LN 深窄必退化，Full AttnRes 与 mHC 才能把物理深层真正转化为有效串行推理深度。"),
        ("ep31", "ep31", "t4", "EP.31 · InfiLoop 两万轮 (2026.10)", "ep31_chapters.json", spec_map["ep31"]["mp4_name"],
         "2610.11570 · Pengxiang Li et al.：O(d) 恒定显存流式 Loop-Native Attention Residuals，7M 稳扩 24,960 层并终结 Latent Overthinking。"),
        ("ep32", "ep32", "t4", "EP.32 · ARLoop 全开源 (2026.11)", "ep32_chapters.json", spec_map["ep32"]["mp4_name"],
         "2611.05234 · Yuekun Yao et al. (OSU-NLP)：滑窗深度 AttnRes (W=3+b0) 守住 PreNorm 显存，1.2B R=3 全面反超 Huginn-3.5B。"),
        ("ep33", "ep33", "t4", "EP.33 · Hyperloop 砍半参 (2026.04)", "ep33_chapters.json", spec_map["ep33"]["mp4_name"],
         "2604.21254 · Abbas Zeitoun et al. (MIT)：4 流矩阵 Hyper-Connections × 三明治循环，参数减半、跑速与基线齐平且耐 INT4 量化。"),
        ("ep34", "ep34", "t4", "EP.34 · SGT 稀疏深生长 (2026.03)", "ep34_chapters.json", spec_map["ep34"]["mp4_name"],
         "2603.23998 · Yao Chen et al.：仅对高熵注意力头做 D2S 渐进稀疏循环，训练额外 FLOPs 压至 1%–3% 并大幅改善 4x 长度外推。"),
        ("ep35", "ep35", "t4", "EP.35 · Full-Bandwidth TF (2026.08)", "ep35_chapters.json", spec_map["ep35"]["mp4_name"],
         "2608.08888 · Xi Wang et al.：非对称 GLU 垂直跨步带宽通道 + 1/2/3-Pass 并行调度 + KV 复现，1B 400BT 逆袭 1T 基线。"),
        ("ep36", "ep36", "t4", "EP.36 · Recirculation 再循环 (2026.08)", "ep36_chapters.json", spec_map["ep36"]["mp4_name"],
         "2608.17981 · Michael C. Mozer et al.：对冻结权重施加对角“深度+步数”特征泄漏，无重训显著拉低长文本与无 BOS 困惑度。"),

        # t5: 05 动态深度、早退与强化学习 (7 eps: ep37-43)
        ("ep37", "ep37", "t5", "EP.37 · MoR 递归混合 (2025.07)", "ep37_chapters.json", spec_map["ep37"]["mp4_name"],
         "2507.10524 · Sangmin Bae et al. (NeurIPS 2025)：Token 级动态递归路由 + 递归 KV 缓存，同算力赢 Vanilla 且 B=Max 吞吐 2.06x。"),
        ("ep38", "ep38", "t5", "EP.38 · Think-at-Hard (2025.11)", "ep38_chapters.json", spec_map["ep38"]["mp4_name"],
         "2511.08577 · Tianyu Fu et al.：跳过 ~93% 简单词、仅对难题开 Loop-LoRA + 双因果 2D 注意力，1.7B 均分超 Ouro 且快 2.48x。"),
        ("ep39", "ep39", "t5", "EP.39 · LoopFormer 弹性深度 (2026.02)", "ep39_chapters.json", spec_map["ep39"]["mp4_name"],
         "2602.11451 · Ahmadreza Jeddi et al. (ICLR 2026)：(t,Δt) AdaLN 门控 + 快捷一致性自蒸馏，单模型任意切 6x/12x/24x 推理预算。"),
        ("ep40", "ep40", "t5", "EP.40 · ITT 内思考 Transformer (2025.02)", "ep40_chapters.json", spec_map["ep40"]["mp4_name"],
         "2502.13842 · Yilong Chen et al.：从难样本梯度尖峰出发提出 ATR + RTC 残差思考连接，162M×4 省 43.2% 数据达 466M 96.5% 性能。"),
        ("ep41", "ep41", "t5", "EP.41 · CoLa Skip or Loop? (2025.07)", "ep41_chapters.json", spec_map["ep41"]["mp4_name"],
         "2507.07996 · Ziyue Li et al.：MCTS 探测冻结 LLaMA-3 联合 Skip+Repeat 存在性上界（揭示简单题可减深，同时注明测试真值盲测边界）。"),
        ("ep42", "ep42", "t5", "EP.42 · LOTUS 隐显桥接 (2026.06)", "ep42_chapters.json", spec_map["ep42"]["mp4_name"],
         "2606.31779 · Ying Fan et al. (MSR)：并行词汇覆盖损失约束循环工作区，3B OOD 均分反超显式 CoT (63.9% vs 60.8%) 并快 6.9x。"),
        ("ep43", "ep43", "t5", "EP.43 · RLTT 潜轨迹归因 (2026.02)", "ep43_chapters.json", spec_map["ep43"]["mp4_name"],
         "2602.10520 · Jonathan Williams et al.：复共享 LM Head 对内部循环轨迹做多步奖惩加权，Ouro 140 步即令 AIME24 翻倍至 33.3%。"),

        # t6: 06 隐式思维链、隐态解码与反馈 (11 eps: ep44-54)
        ("ep44", "ep44", "t6", "EP.44 · HRM 分层推理 (2025.06)", "ep44_chapters.json", spec_map["ep44"]["mp4_name"],
         "2506.21734 · Guan Wang et al.：27M 双时间尺度 H/L 耦合递归 + 深监督 + Q-ACT，Sudoku 55.0% / ARC-1 40.3% 并复盘外层循环消融。"),
        ("ep45", "ep45", "t6", "EP.45 · TRM 极简递归 (2025.10)", "ep45_chapters.json", spec_map["ep45"]["mp4_name"],
         "2510.04871 · Alexia Jolicoeur-Martineau：推翻 IFT/H-L 复杂叙事，单个 2 层 7M Tiny 网络完整 BPTT + 1-pass ACT 飙到 Sudoku 87.4%。"),
        ("ep46", "ep46", "t6", "EP.46 · Coconut 连续隐链 (2024.12)", "ep46_chapters.json", spec_map["ep46"]["mp4_name"],
         "2412.06769 · Shibo Hao et al. (COLM 2025)：隐藏态直接回喂输入嵌入 + 渐进课表实现潜在 BFS，ProsQA 97.0% 大胜纯文本 CoT。"),
        ("ep47", "ep47", "t6", "EP.47 · CODI 自蒸馏压缩 (2025.02)", "ep47_chapters.json", spec_map["ep47"]["mp4_name"],
         "2502.21074 · Zhenyi Shen et al.：单阶段教师/学生共用主干 L1 激活蒸馏，GPT-2 GSM8K 99% 追平 CoT 同时推理提速 2.7x–5.9x。"),
        ("ep48", "ep48", "t6", "EP.48 · Do Latent Tokens Think? (2025.12)", "ep48_chapters.json", spec_map["ep48"]["mp4_name"],
         "2512.21711 · Yuyi Zhang et al.：因果微扰与跨样本替换冷峻审计，揭露连贯隐向量易滑向非因果捷径与选项偏差。"),
        ("ep49", "ep49", "t6", "EP.49 · 隐链叠加态涌现 (2025.09)", "ep49_chapters.json", spec_map["ep49"]["mp4_name"],
         "2509.23365 · Hanlin Zhu et al. (ICLR 2026)：证明无监督阶段即可通过索引内积在浅层 2L 中自发并行编码叠加前沿。"),
        ("ep50", "ep50", "t6", "EP.50 · PHD 并行隐态解码 (2025.04)", "ep50_chapters.json", spec_map["ep50"]["mp4_name"],
         "2504.14992 · Bohong Wu et al.：PHD-CSWA 把 O(K) 隐态 KV 重用与丢弃解耦，1x 持久化 KV 下预填充压缩至 1.08x 并涨 OLMo2 均分。"),
        ("ep51", "ep51", "t6", "EP.51 · WeLM-HD4 80B/617B (2026.07)", "ep51_chapters.json", spec_map["ep51"]["mp4_name"],
         "2607.08186 · Aiwei Liu et al.：保留中间隐流 KV 的序列并行扩展，在 80B/617B MoE 仅 ~5.3% 续训预算下显著推高科数竞赛分数。"),
        ("ep52", "ep52", "t6", "EP.52 · PCCoT Jacobi 并行 (2025.06)", "ep52_chapters.json", spec_map["ep52"]["mp4_name"],
         "2506.18582 · Haoyi Wu et al.：Theorem 1 统一 iCoT/Pause/Coconut，Jacobi 并行迭代令 GPT-2 / Llama3.2-1B 训练快 44.9% 推理快 55.1%。"),
        ("ep53", "ep53", "t6", "EP.53 · Dual-Slot 并行双槽 (2026.10)", "ep53_chapters.json", spec_map["ep53"]["mp4_name"],
         "2610.25086 · Yiqin Hao et al.：零增参将两轮串行循环转化为中间 1/3 的 [隐槽, 预测槽] Jacobi 并行更新，保留 98%+ 解码吞吐。"),
        ("ep54", "ep54", "t6", "EP.54 · TeaForN 时间轴前瞻 (2020.10)", "ep54_chapters.json", spec_map["ep54"]["mp4_name"],
         "2010.03494 · Sebastian Goodman et al.：时间维度 N-gram 串联教学前瞻，PEGASUS 贪心提速追平 Beam@8，也是 FBT/Recycler 考古源头。"),

        # t7: 07 动力学机理、不动点与跨模态 (13 eps: ep55-67)
        ("ep55", "ep55", "t7", "EP.55 · Loop, Think & Gen (2026.04)", "ep55_chapters.json", spec_map["ep55"]["mp4_name"],
         "2604.07822 · Harsh Kohli et al. (COLM 2026)：Permutation KG 堵死后缀捷径，定位三阶段 Grokking 与 KL<0.01+H<3 双阈值早退。"),
        ("ep56", "ep56", "t7", "EP.56 · LoopLM 机制解剖 (2026.04)", "ep56_chapters.json", spec_map["ep56"]["mp4_name"],
         "2604.11791 · Hugh Blayney et al. (NeurIPS 2026)：横评 6 款开源模型收敛不动点轨迹，并用 FFT 捕捉循环中的 Orbit 与 Slider 动力模式。"),
        ("ep57", "ep57", "t7", "EP.57 · 稳定性与泛化三轴 (2026.04)", "ep57_chapters.json", spec_map["ep57"]["mp4_name"],
         "2604.15259 · Asher Labovich (NeurIPS 2026)：提出局部吸引性×输入依赖×几何特征三轴，加外部 Norm 后解锁 Sudoku/Prefix-Sums 外推。"),
        ("ep58", "ep58", "t7", "EP.58 · EqR 吸引子推理 (2026.05)", "ep58_chapters.json", spec_map["ep58"]["mp4_name"],
         "2605.21488 · Benhao Huang et al. (ICML 2026)：RI+NI 能量地形塑形 + 双轴采样 + ACT 队列省 17.4x NFE，Sudoku-Extreme 冲至 99.8%。"),
        ("ep59", "ep59", "t7", "EP.59 · Reversible DEQ (2025.09)", "ep59_chapters.json", spec_map["ep59"]["mp4_name"],
         "2509.12917 · Sam McCallum et al.：可逆双态求解器消除 IFT 雅可比求逆与激活爆，WikiText-103 8 NFE 击败 110M TF-XL 与 30 NFE DEQ。"),
        ("ep60", "ep60", "t7", "EP.60 · OperLoop 快权重优化 (2026.09)", "ep60_chapters.json", spec_map["ep60"]["mp4_name"],
         "2609.37379 · Yulong Huang et al.：把每轮循环严谨推导出快权重梯度下降（Delta+权重衰减+递减步长），10B 0.48x 参数击败 32L 基线。"),
        ("ep61", "ep61", "t7", "EP.61 · Depth for Time (2026.09)", "ep61_chapters.json", spec_map["ep61"]["mp4_name"],
         "2609.21605 · Zeyi Huang et al.：MoE + LRT 连续思考步仅用半数独特 Token 即可靠 ~48% 参数找回 89% 双倍物理深度收益。"),
        ("ep62", "ep62", "t7", "EP.62 · 状态预测零开销分离 (2026.09)", "ep62_chapters.json", spec_map["ep62"]["mp4_name"],
         "2609.03807 · John Langford et al.：w=0 免费暂停流 + Shared Gated FFN + 尾部调相，1.09x 训练开销即回收 94% 多流思考收益。"),
        ("ep63", "ep63", "t7", "EP.63 · RLT 编解码外推 (2026.10)", "ep63_chapters.json", spec_map["ep63"]["mp4_name"],
         "2610.07591 · Yifan Zhang et al.：并行编码共享记忆 M + 滑窗递归解码交叉注意，在 256 位奇偶与 S5 群置换实现完美长度外推。"),
        ("ep64", "ep64", "t7", "EP.64 · LT2 线性时循环 (2026.05)", "ep64_chapters.json", spec_map["ep64"]["mp4_name"],
         "2605.20670 · Chunyuan Deng et al.：用 Gated DeltaNet 1:4 混合线性注意套 Loop 把 Rank-1 变 Rank-T，NIAH-4K 93.5% 且解码提速 5.7x。"),
        ("ep65", "ep65", "t7", "EP.65 · Looped-DiT 像素生成 (2026.09)", "ep65_chapters.json", spec_map["ep65"]["mp4_name"],
         "2609.40305 · Yong Xien Chng et al.：260M [6,5,6] 循环像素扩散 + XSA 正交调制修空间失真，6.5x 小体积击败 1.7B InternVL-U。"),
        ("ep66", "ep66", "t7", "EP.66 · LoopViT 视觉推理 (2026.02)", "ep66_chapters.json", spec_map["ep66"]["mp4_name"],
         "2602.02156 · Wen-Jie Shu et al.：3×3 深度可分离 ConvGLU 混频 + 零参数熵结晶早退，18M 参数 ARC-AGI-1 65.8% 反超 73M 集成模型。"),
        ("ep67", "ep67", "t7", "EP.67 · ELT 弹性视觉生成 (2026.04)", "ep67_chapters.json", spec_map["ep67"]["mp4_name"],
         "2604.09168 · Sahil Goyal et al.：ILSD 环内自蒸馏 + S³ 前缀对齐采样，111M 拿 ImageNet FID 2.0 且在 TPU v6e 获最高 3.5x 吞吐。"),

        # t8: 08 推理加速、并行解码与 KV 压缩 (11 eps: ep68-78)
        ("ep68", "ep68", "t8", "EP.68 · PLT 并行循环 TF (2025.10)", "ep68_chapters.json", spec_map["ep68"]["mp4_name"],
         "2510.24824 · Bohong Wu et al. (ByteDance Seed)：跨循环右移流水并行 + 首轮 KV 共享 + G-SWA，1.7B/40B 降循环延迟 47%。"),
        ("ep69", "ep69", "t8", "EP.69 · InfuseLoop 跨轨注入 (2026.11)", "ep69_chapters.json", spec_map["ep69"]["mp4_name"],
         "2611.22426 · Zhaofeng Sun et al.：跨轨迹因果显式 AttnRes 注入 + O(Rd) 滚动槽消除 PLT R=8 尖峰，较 PLT-8 降 PPL 3.4%–17.1%。"),
        ("ep70", "ep70", "t8", "EP.70 · MELT 存算解耦 (2026.05)", "ep70_chapters.json", spec_map["ep70"]["mp4_name"],
         "2605.07721 · Victor Conchello Vendrell et al.：门控动量隐状态 + 分块插值 + 注意力对齐蒸馏，Ouro 32K 显存大砍 2.95x (KV 省 4x)。"),
        ("ep71", "ep71", "t8", "EP.71 · BeNice! KV 末轮共享 (2026.10)", "ep71_chapters.json", spec_map["ep71"]["mp4_name"],
         "2610.31633 · Hayden Prairie et al.：随机深度预训练 + (1←T) 末轮 KV 广播对齐，SGLang+Mooncake 省 66.2% HBM 且降 p90 TTFT 83.6%。"),
        ("ep72", "ep72", "t8", "EP.72 · Universal YOCO (2026.04)", "ep72_chapters.json", spec_map["ep72"]["mp4_name"],
         "2604.01220 · Yutao Sun et al.：仅在局部 SWA Self-Decoder 内循环产出单份全局 KV，256K 显存较 RINS 省 37.8x 且 Prefill 快 20.4x。"),
        ("ep73", "ep73", "t8", "EP.73 · LLA 跨轮低秩 KV (2026.07)", "ep73_chapters.json", spec_map["ep73"]["mp4_name"],
         "2607.15456 · O'Neill & Reid：利用跨轮 KV 轨迹低秩谱做 Pre-RoPE SVD 编解码（rv>rk），H200 Batch 从 32 狂扩到 768 (21.3x)。"),
        ("ep74", "ep74", "t8", "EP.74 · HLA 混合潜在 KV (2026.10)", "ep74_chapters.json", spec_map["ep74"]["mp4_name"],
         "2610.07940 · Yuhan Chen et al.：W=128 精确滑窗 + 跨轮潜空间直算不重建物化，Ouro-1.4B 压缩单 token KV 10.7x 且数学无损。"),
        ("ep75", "ep75", "t8", "EP.75 · FlashLoop 惰性更新 (2026.09)", "ep75_chapters.json", spec_map["ep75"]["mp4_name"],
         "2609.29812 · Wanqi Yang et al.：免训练嵌套 Token 稀疏更新 + 4-bit 跨轮 KV 残差量化，最高提速 1.64x / 省 6x 显存并附 Sink 警示。"),
        ("ep76", "ep76", "t8", "EP.76 · LoopKV 单元格 DP (2026.11)", "ep76_chapters.json", spec_map["ep76"]["mp4_name"],
         "2611.04137 · Tianle Zhou et al.：离线背包标定 (loop,layer) 敏感度分配 4/2-bit 与第 4 轮共享，16K 好吞吐是 KIVI-4 的 2.2x（8x BF16）。"),
        ("ep77", "ep77", "t8", "EP.77 · LoopVQ Sub-1-bit (2026.11)", "ep77_chapters.json", spec_map["ep77"]["mp4_name"],
         "2611.05304 · Cheong & Yoo：抓住 |r|=0.85 跨轮强相关沿循环轴联合向量量化，0.5-bit 追平 BF16、0.25-bit 64x 压缩防 32K 死循环。"),
        ("ep78", "ep78", "t8", "EP.78 · LoopCache 自投机 (2026.11)", "ep78_chapters.json", spec_map["ep78"]["mp4_name"],
         "2611.24301 · Zizhuo Fu et al.：单轨迹置信动态草稿 + 周期轮转 KV（读显存降 R 倍）+ 浅层解耦，比 AR 快 5.12x、比 LoopSpec 快 14.56x。"),

        # t9: 09 工业发布与核心技术博客 (4 eps: ep79-82)
        ("ep79", "ep79", "t9", "EP.79 · Inkling 2 Mini & Varloop", "ep79_chapters.json", spec_map["ep79"]["mp4_name"],
         "Thinking Machines (2026.11)：26.4B 总参 6+(12×3)+6 Looped MoE，NVFP4 跑上 32GB Mac，并披露训推计算剪刀差与损失/通过率讨论。"),
        ("ep80", "ep80", "t9", "EP.80 · Goodfire 解剖 Inkling", "ep80_chapters.json", spec_map["ep80"]["mp4_name"],
         "Goodfire (2026.11)：机理解剖 48 次层应用如何通过 Block AttnRes 读取上轮“未来层”输出、自我写回与 MoE 跨轮路由迁移。"),
        ("ep81", "ep81", "t9", "EP.81 · 智谱 GLM-5.4 旗舰 Loop", "ep81_chapters.json", spec_map["ep81"]["mp4_name"],
         "智谱 Z.ai (2026.11)：首个旗舰级 Loop (~750B GLM-5 转 28 层×2 + 门控更新 + 混合 KV/索引复用)，1M 上下文泛 Coding 对标 2T–3T。"),
        ("ep82", "ep82", "t9", "EP.82 · AttnRes 回忆录 (苏剑林)", "ep82_chapters.json", spec_map["ep82"]["mp4_name"],
         "科学空间 (2026.03)：从 Pre-Norm √l 稀释推导出 Softmax AttnRes / Block AttnRes，是读懂 ARLoop 与 Inkling 2 残差底座的必读前传。"),
    ]
    return catalog, spec_map


TRACKS = [
    ("all", "全部 82"),
    ("t1", "01 综述 (10)"),
    ("t2", "02 稠密 (11)"),
    ("t3", "03 MoE (8)"),
    ("t4", "04 残差 (7)"),
    ("t5", "05 早退RL (7)"),
    ("t6", "06 隐式CoT (11)"),
    ("t7", "07 机理 (13)"),
    ("t8", "08 推理KV (11)"),
    ("t9", "09 博客 (4)"),
]


def load_ep_chapters(filename: str):
    data = json.loads((MEDIA_DIR / filename).read_text(encoding="utf-8"))
    shorts_override = EP01_04_SHORT_TITLES.get(filename)
    out = []
    for idx, ch in enumerate(data["chapters"]):
        short_label = ch.get("short")
        if not short_label:
            short_label = shorts_override[idx] if (shorts_override and idx < len(shorts_override)) else ch["title"][:12]
        out.append({
            "id": ch["id"],
            "badge": ch["badge"],
            "short": short_label,
            "title": ch["title"],
            "audio": ch["audioFile"],
            "start": ch["start"],
            "duration": ch["duration"],
            "lines": ch["lines"],
        })
    return data["totalDuration"], out


def _trim_deck(sp: dict) -> dict:
    """Keep only fields actively rendered by Mode B to minimize inline HTML payload while preserving full clarity."""
    s1, s2, s3, s4, s5 = sp["s1"], sp["s2"], sp["s3"], sp["s4"], sp["s5"]
    return {
        "s1": {
            "nodes": s1["nodes"],
            "right_tag": s1.get("right_tag", ""),
            "old_title": s1["old_title"],
            "old_points": s1["old_points"],
            "new_title": s1["new_title"],
            "new_points": s1["new_points"],
            "pills": s1.get("pills", []),
        },
        "s2": {
            "right_tag": s2.get("right_tag", ""),
            "core_title": s2["core_title"],
            "core_blocks": s2["core_blocks"],
            "input_title": s2.get("input_title", ""),
            "input_sub": s2.get("input_sub", ""),
            "inject_title": s2.get("inject_title", ""),
            "inject_sub": s2.get("inject_sub", ""),
            "loop_badge": s2["loop_badge"],
            "output_title": s2["output_title"],
            "output_sub": s2.get("output_sub", ""),
            "cards": s2["cards"],
            "bottom_formula": s2.get("bottom_formula", ""),
        },
        "s3": {
            "train_steps": s3["train_steps"],
            "pitfall_title": s3["pitfall_title"],
            "pitfall_lines": s3["pitfall_lines"],
            "right_title": s3["right_title"],
            "inf_step1": s3["inf_step1"],
            "inf_step2_title": s3["inf_step2_title"],
            "inf_step2_sub": s3["inf_step2_sub"],
            "diamond_title": s3["diamond_title"],
            "diamond_cond": s3["diamond_cond"],
            "no_label": s3["no_label"],
            "no_sub": s3["no_sub"],
            "yes_label": s3["yes_label"],
            "inf_card_title": s3["inf_card_title"],
            "inf_card_line1": s3["inf_card_line1"],
            "inf_card_line2": s3["inf_card_line2"],
        },
        "s4": {
            "headers": s4["headers"],
            "rows": s4["rows"],
            "ablations": s4["ablations"],
            "lim_title": s4["lim_title"],
            "lim_lines": s4["lim_lines"],
        },
        "s5": {
            "banner_title": s5["banner_title"],
            "cols": s5["cols"],
            "rows": s5["rows"],
            "footer_title": s5["footer_title"],
            "footer_sub": s5["footer_sub"],
        },
    }


def build_course_episodes():
    catalog, spec_map = _make_catalog()
    episodes = {}
    ep_order = []
    for ep_id, _short_id, track, pill_label, ch_file, mp4_file, desc in catalog:
        ep_order.append(ep_id)
        total_dur, chapters = load_ep_chapters(ch_file)
        m_min = int(total_dur // 60)
        m_sec = int(round(total_dur % 60))
        if m_sec == 60:
            m_min += 1
            m_sec = 0
        dur_str = f"{m_min:02d}:{m_sec:02d}"
        entry = {
            "id": ep_id,
            "track": track,
            "pill": f"{pill_label} ({dur_str})",
            "badge": f"1080p 高清MP4 · 中文语音 · {dur_str} · {len(chapters)} 幕",
            "title": f"{pill_label} — 原文机制与实验精讲",
            "desc": desc,
            "videoSrc": f"./media/{mp4_file}",
            "downloadName": mp4_file,
            "chapters": chapters,
        }
        if ep_id in spec_map:
            entry["deck"] = _trim_deck(spec_map[ep_id])
        episodes[ep_id] = entry
    return episodes, ep_order


# Compact, theme-aware, XSS-safe Mode B renderer for EP.04-82
MODE_B_EXTENSION_JS = """
    const DECK_TINTS = {
      blue: "deck-tint-blue",
      accent: "deck-tint-accent",
      green: "deck-tint-green",
      warn: "deck-tint-warn",
      red: "deck-tint-red",
      pink: "deck-tint-accent",
      muted: "deck-panel",
    };

    function renderEp04Stage(ch) {
      if (ch.id === 1) {
        const nodes = [
          { t: "2018 Universal TF", d: "权重共享 + ACT" },
          { t: "2023 Giannou 图灵机", d: "O(1)物理层等价深程序" },
          { t: "2025.01 Fan 外推", d: "NoPE + 注入外推" },
          { t: "2025.02 Huginn-3.5B", d: "首次 800B 大规模验证" },
        ];
        const act = courseState.ep4NodeIdx ?? 3;
        return `
          <div class="deck-head-row">
            <strong>${escHtml(ch.title)}</strong>
            <span class="pill pill-accent">点击里程碑节点查看演进脉络</span>
          </div>
          <div class="deck-grid-4">
            ${nodes.map((n, i) => `
              <button class="seg-btn ${act === i ? "active" : ""}" data-ep4-node="${i}" style="padding:10px; text-align:left; border-radius:10px;">
                <div style="font-weight:700; font-size:12.5px;">${escHtml(n.t)}</div>
                <div style="font-size:11.5px; opacity:0.85; margin-top:3px;">${escHtml(n.d)}</div>
              </button>
            `).join("")}
          </div>
          <div class="deck-panel">
            ${act === 0 ? "<b>2018 Universal Transformer：</b>首次把纵向深度改为参数共享循环并配 ACT 早退，仅验证于 bAbI 与翻译小规模任务。" :
              act === 1 ? "<b>2023 Giannou 等人：</b>用 9-13 层手工构造出可编程序，证明固定物理深度加循环具备通用计算能力。" :
              act === 2 ? "<b>2025.01 Fan 等人：</b>用 NoPE + Input Injection 打通长度外推，仍集中在奇偶校验等算法合成基准。" :
              "<b>2025.02 Huginn-3.5B：</b>2-Prelude + 4-Recurrent Core + 2-Coda，在 800B 真实预训练语料上首次把循环推向 3.5B 实战规模！"}
          </div>
        `;
      }
      if (ch.id === 2) {
        const r = courseState.ep4R ?? 32;
        const eff = 2 + 4 * r + 2;
        return `
          <div class="deck-head-row">
            <strong>${escHtml(ch.title)}</strong>
            <div class="seg-group">
              ${[1, 8, 16, 32].map(v => `<button class="seg-btn ${r === v ? "active" : ""}" data-ep4-r="${v}">r = ${v} (${2+4*v+2}层)</button>`).join("")}
            </div>
          </div>
          <div class="deck-grid-arch">
            <div class="deck-card deck-tint-blue">
              <div class="deck-card-title">Prelude P (2L)</div>
              <div style="font-size:12px; margin-top:6px;">固定编码词元语义基准状态 <code>e</code></div>
            </div>
            <div class="deck-card deck-tint-accent">
              <div class="deck-card-title">Recurrent Core R (4L × ${r} = ${4*r}L)</div>
              <div style="font-size:12px; margin-top:6px;">每步随机状态注入 Adapter <code>[s_i ; e]</code> + 独立 KV 缓存，当前有效总深度：<b>${eff} 层</b></div>
            </div>
            <div class="deck-card deck-tint-green">
              <div class="deck-card-title">Coda C (2L)</div>
              <div style="font-size:12px; margin-top:6px;">稳定解码输出下一个词元概率</div>
            </div>
          </div>
        `;
      }
      if (ch.id === 3) {
        return `
          <strong>${escHtml(ch.title)}</strong>
          <div class="deck-grid-2">
            <div class="deck-card deck-tint-warn">
              <div class="deck-card-title">截断 T-BPTT（k=8 / r_train ~ Pois(32)）</div>
              <div style="font-size:12.5px; margin-top:6px;">先免梯度前向跑 n ~ Pois(32) 步推演，再仅保留最后 k&lt;=8 步反向传播梯度，解决 132 层显存爆炸。</div>
            </div>
            <div class="deck-card deck-tint-green">
              <div class="deck-card-title">Per-Token KL 动态早退（省 40-50% 步数）</div>
              <div style="font-size:12.5px; margin-top:6px;">每步监测连续两次输出分布 KL 散度，低于阈值 tau=5e-4 立刻早退停机。</div>
            </div>
          </div>
        `;
      }
      if (ch.id === 4) {
        return `
          <strong>${escHtml(ch.title)}</strong>
          <div class="deck-table-wrap">
            <table class="deck-table">
              <thead><tr>
                <th>评测基准</th><th>非循环基线 / 竞品</th><th>Huginn-3.5B (r=32)</th>
              </tr></thead>
              <tbody>
                <tr><td>GSM8K (0-shot CoT)</td><td class="deck-col-warn">OLMo-7B 27.6% / Pythia 4.1%</td><td class="deck-col-good">42.08%</td></tr>
                <tr><td>MATH (4-shot)</td><td class="deck-col-warn">1B~7B 同级基线</td><td class="deck-col-good">12.58%</td></tr>
                <tr><td>ARC-Challenge / MMLU</td><td class="deck-col-warn">OLMo-2-7B 56.6 / 54.0</td><td class="deck-col-good">59.4 / 45.7 (1.8B非嵌参)</td></tr>
              </tbody>
            </table>
          </div>
        `;
      }
      return `
        <strong>${escHtml(ch.title)}</strong>
        <div class="deck-card deck-tint-accent">
          Huginn-3.5B 把 Recurrent Depth 从玩具算例推进到 800B 大语言模型工程落地：后续 Ouro、Loop-μP、SMELT、ArLoop 与 Done Right 全系列皆在其三明治范式上演进！
        </div>
      `;
    }

    function renderGenericLoopStage(ep, ch) {
      const dk = ep.deck;
      if (!dk) return `<div><strong>${escHtml(ch.title)}</strong></div>`;
      if (ch.id === 1) {
        const s = dk.s1;
        const nodes = s.nodes || [];
        const act = Math.max(0, Math.min(nodes.length - 1, courseState.genNodeIdx ?? (nodes.length - 1)));
        const curNode = nodes[act] || ["", "", "blue"];
        return `
          <div class="deck-head-row">
            <strong>${escHtml(ch.title)}</strong>
            <span class="pill pill-accent">${escHtml(s.right_tag || "")}</span>
          </div>
          <div class="deck-grid-4">
            ${nodes.map((n, i) => `
              <button class="seg-btn ${act === i ? "active" : ""}" data-gen-node="${i}" style="padding:9px; text-align:left; border-radius:10px;">
                <div style="font-weight:700; font-size:12px;">${escHtml(n[0])}</div>
                <div style="font-size:11px; opacity:0.85; margin-top:2px;">${escHtml(n[1])}</div>
              </button>
            `).join("")}
          </div>
          <div class="deck-detail-bar">
            <strong>当前节点脉络 · ${escHtml(curNode[0])}：</strong>${escHtml(curNode[1])}
          </div>
          <div class="deck-grid-2">
            <div class="deck-card deck-tint-red">
              <div class="deck-card-title">${escHtml(s.old_title)}</div>
              ${(s.old_points || []).map(x => `<div style="margin-top:4px;">- ${escHtml(x)}</div>`).join("")}
            </div>
            <div class="deck-card deck-tint-green">
              <div class="deck-card-title">${escHtml(s.new_title)}</div>
              ${(s.new_points || []).map(x => `<div style="margin-top:4px;">+ ${escHtml(x)}</div>`).join("")}
            </div>
          </div>
          ${(s.pills || []).length ? `<div style="display:flex; gap:6px; flex-wrap:wrap;">${s.pills.map(p => `<span class="pill pill-blue">${escHtml(p[0])}</span>`).join("")}</div>` : ""}
        `;
      }
      if (ch.id === 2) {
        const s = dk.s2;
        const blocks = s.core_blocks || [];
        const actB = Math.max(0, Math.min(blocks.length - 1, courseState.genBlockIdx ?? 0));
        const curB = blocks[actB] || ["", ""];
        return `
          <div class="deck-head-row">
            <strong>${escHtml(ch.title)}</strong>
            <span class="pill pill-blue">${escHtml(s.right_tag || "")}</span>
          </div>
          <div class="deck-grid-2">
            <div class="deck-panel">
              <div style="font-weight:700; font-size:13px; color:var(--accent); margin-bottom:6px;">${escHtml(s.core_title)}</div>
              <div style="font-size:11.5px; color:var(--ink-secondary); margin-bottom:8px;">
                输入：${escHtml(s.input_title || "")} (${escHtml(s.input_sub || "")}) · 注入：${escHtml(s.inject_title || "")}
              </div>
              <div style="display:flex; flex-direction:column; gap:6px;">
                ${blocks.map((b, i) => `
                  <button class="seg-btn ${actB === i ? "active" : ""}" data-gen-blk="${i}" style="padding:8px 10px; text-align:left; border-radius:9px;">
                    <div style="font-weight:700; font-size:12.5px;">${escHtml(b[0])}</div>
                    <div style="font-size:11.5px; opacity:0.88;">${escHtml(b[1])}</div>
                  </button>
                `).join("")}
              </div>
              <div class="deck-detail-bar" style="margin-top:8px;">
                <strong>当前模块 [${actB + 1}/${blocks.length}] · ${escHtml(curB[0])}：</strong>${escHtml(curB[1])}
              </div>
              <div style="margin-top:8px; font-size:11.5px; color:var(--ink-muted);">🔁 ${escHtml(s.loop_badge)} · Output: ${escHtml(s.output_title || "")}${s.output_sub ? ` (${escHtml(s.output_sub)})` : ""}</div>
            </div>
            <div style="display:flex; flex-direction:column; gap:8px;">
              ${(s.cards || []).map(c => {
                const isArr = Array.isArray(c);
                const cTitle = isArr ? c[0] : (c.title || "");
                const cBadge = isArr ? (c[1] || "") : "";
                const cDesc = isArr ? (c[2] || "") : ((c.lines || []).join(" "));
                const cKey = isArr ? (c[3] || "blue") : (c.color || "blue");
                const tint = DECK_TINTS[cKey] || "deck-tint-blue";
                return `<div class="deck-card ${tint}">
                  <div style="display:flex; justify-content:space-between; align-items:center; gap:6px; flex-wrap:wrap;">
                    <span class="deck-card-title">${escHtml(cTitle)}</span>
                    ${cBadge ? `<span class="pill mono">${escHtml(cBadge)}</span>` : ""}
                  </div>
                  <div style="margin-top:4px;">${escHtml(cDesc)}</div>
                </div>`;
              }).join("")}
              ${s.bottom_formula ? `<div class="deck-panel mono" style="font-size:11.5px; color:var(--warn);">${escHtml(s.bottom_formula)}</div>` : ""}
            </div>
          </div>
        `;
      }
      if (ch.id === 3) {
        const s = dk.s3;
        const steps = s.train_steps || [];
        const actT = Math.max(0, Math.min(steps.length - 1, courseState.genTrainIdx ?? 0));
        const curStep = steps[actT] || ["", ""];
        const branch = courseState.genBranch || "yes";
        return `
          <div class="deck-head-row">
            <strong>${escHtml(ch.title)}</strong>
            <div class="seg-group">
              <button class="seg-btn ${branch === "no" ? "active" : ""}" data-gen-branch="no">${escHtml(s.no_label)}</button>
              <button class="seg-btn ${branch === "yes" ? "active" : ""}" data-gen-branch="yes">${escHtml(s.yes_label)}</button>
            </div>
          </div>
          <div class="deck-grid-2">
            <div style="display:flex; flex-direction:column; gap:6px;">
              ${steps.map((st, i) => `
                <button class="seg-btn ${actT === i ? "active" : ""}" data-gen-train="${i}" style="padding:8px 10px; text-align:left; border-radius:9px;">
                  <div style="font-weight:700; font-size:12.5px;">${escHtml(st[0])}</div>
                  <div style="font-size:11.5px; opacity:0.88;">${escHtml(st[1])}</div>
                </button>
              `).join("")}
              <div class="deck-detail-bar">
                <strong>流程要点 [${actT + 1}/${Math.max(1, steps.length)}]：</strong>${escHtml(curStep[0])} — ${escHtml(curStep[1])}
              </div>
              <div class="deck-card deck-tint-warn">
                <div class="deck-card-title">${escHtml(s.pitfall_title)}</div>
                ${(s.pitfall_lines || []).map(l => `<div style="margin-top:2px;">${escHtml(l)}</div>`).join("")}
              </div>
            </div>
            <div class="deck-panel">
              <div style="font-weight:700; color:var(--accent);">${escHtml(s.right_title)}</div>
              <div style="margin-top:8px;">1. ${escHtml(s.inf_step1)}</div>
              <div style="margin-top:6px;">2. <b>${escHtml(s.inf_step2_title)}</b> (${escHtml(s.inf_step2_sub)})</div>
              <div class="deck-card ${branch === "yes" ? "deck-tint-green" : "deck-tint-accent"}" style="margin-top:8px;">
                <b>${escHtml(s.diamond_title)} [${escHtml(s.diamond_cond)}] → ${escHtml(branch === "yes" ? s.yes_label : (s.no_label + " " + s.no_sub))}</b>
              </div>
              <div style="margin-top:8px; font-size:12px;"><b>${escHtml(s.inf_card_title)}:</b> ${escHtml(s.inf_card_line1)} · <span style="color:var(--warn);">${escHtml(s.inf_card_line2)}</span></div>
            </div>
          </div>
        `;
      }
      if (ch.id === 4) {
        const s = dk.s4;
        const headers = s.headers || ["评测任务", "基线 / 对比组", "本文核心结果"];
        return `
          <strong>${escHtml(ch.title)}</strong>
          <div class="deck-table-wrap">
            <table class="deck-table">
              <thead><tr>
                <th>${escHtml(headers[0])}</th><th>${escHtml(headers[1])}</th><th>${escHtml(headers[2])}</th>
              </tr></thead>
              <tbody>
                ${(s.rows || []).map(r => `
                  <tr>
                    <td><b>${escHtml(r[0])}</b> <span style="font-size:11px; color:var(--ink-muted);">(${escHtml(r[3])})</span></td>
                    <td class="deck-col-warn">${escHtml(r[1])}</td>
                    <td class="deck-col-good">${escHtml(r[2])}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
          <div class="deck-grid-2">
            <div class="deck-panel" style="font-size:12px;">
              ${(s.ablations || []).map(a => `<div style="margin-bottom:5px;"><b>${escHtml(a[0])}：</b>${escHtml(a[1])}</div>`).join("")}
            </div>
            <div class="deck-card deck-tint-red">
              <div class="deck-card-title">${escHtml(s.lim_title)}</div>
              ${(s.lim_lines || []).map(l => `<div style="margin-top:2px;">• ${escHtml(l)}</div>`).join("")}
            </div>
          </div>
        `;
      }
      const s = dk.s5;
      const cols = s.cols || ["维度", "主要设计", "典型指标", "适用与结论"];
      return `
        <strong>${escHtml(s.banner_title)}</strong>
        <div class="deck-table-wrap">
          <table class="deck-table">
            <thead><tr>
              ${cols.map(c => `<th>${escHtml(c)}</th>`).join("")}
            </tr></thead>
            <tbody>
              ${(s.rows || []).map(r => `
                <tr>${r.map((cell, ci) => `<td class="${ci === r.length - 1 || ci === 3 ? "deck-col-accent" : ""}">${escHtml(cell)}</td>`).join("")}</tr>
              `).join("")}
            </tbody>
          </table>
        </div>
        <div class="deck-card deck-tint-accent">
          <b>${escHtml(s.footer_title)}</b> — ${escHtml(s.footer_sub)}
        </div>
      `;
    }
"""


def replace_marked_block(html: str, start_marker: str, end_marker: str, new_inner: str) -> str:
    pattern = re.compile(
        re.escape(start_marker) + r".*?" + re.escape(end_marker),
        flags=re.DOTALL,
    )
    assert pattern.search(html), f"Missing markers: {start_marker} .. {end_marker}"
    replacement = f"{start_marker}\n{new_inner}\n{end_marker}"
    return pattern.sub(lambda _: replacement, html, count=1)


def main():
    html = INDEX_HTML.read_text(encoding="utf-8")
    episodes, ep_order = build_course_episodes()

    # 1. Build Track + Search + Unread Filters + Scrollable Cinema Playlist
    track_bar_html = (
        '          <div class="playlist-header">\n'
        '            <div class="playlist-top-row">\n'
        '              <span class="playlist-heading">课程目录</span>\n'
        f'              <span id="course-ep-count" class="playlist-count">显示 {len(ep_order)} / {len(ep_order)} 集 · 已看 0</span>\n'
        '            </div>\n'
        '            <div class="playlist-toolbar">\n'
        '              <input id="course-ep-search" class="playlist-search" aria-label="搜索课程集数" type="search" placeholder="搜索 ep32 / 论文 / 作者 / 章节..." />\n'
        '              <button class="btn btn-sm" id="course-unread-btn" type="button">未看</button>\n'
        '              <button class="btn btn-sm playlist-expand-btn" id="course-expand-btn" type="button">展开</button>\n'
        '            </div>\n'
        '            <div id="track-switcher" class="track-switcher">\n'
        + "\n".join(
            f'              <button class="filter-pill {"active" if tid == "all" else ""}" data-track-id="{tid}">{tlabel}</button>'
            for tid, tlabel in TRACKS
        )
        + '\n            </div>\n'
        '          </div>\n'
        '          <div id="episode-switcher" class="episode-list">\n'
        + "\n".join(
            f'            <button class="course-tab-btn ep-row-btn" data-ep-id="{ep_id}" data-ep-track="{episodes[ep_id]["track"]}"><span class="ep-track-badge">{episodes[ep_id]["track"].upper()}</span><span class="ep-row-title">{episodes[ep_id]["pill"]}</span><span class="ep-done-mark" aria-hidden="true"></span></button>'
            for ep_id in ep_order
        )
        + '\n            <div id="course-ep-empty" class="playlist-empty" style="display:none;">没有匹配的精讲集数，试试清空搜索或关闭「未看」。</div>\n'
        + '          </div>'
    )
    html_new = replace_marked_block(
        html,
        "<!-- SYNC:TRACK_SWITCHER:START -->",
        "<!-- SYNC:TRACK_SWITCHER:END -->",
        track_bar_html,
    )

    # 2. Replace COURSE_EPISODES block (bounded markers)
    ep_json = json.dumps(episodes, ensure_ascii=False).replace("</", "<\\/")
    ep_order_json = json.dumps(ep_order, ensure_ascii=False)
    replacement_episodes_js = (
        f"    const EP_ORDER = {ep_order_json};\n"
        f"    const COURSE_EPISODES = {ep_json};"
    )
    html_new = replace_marked_block(
        html_new,
        "// SYNC:EP_DATA:START",
        "// SYNC:EP_DATA:END",
        replacement_episodes_js,
    )

    # 3. Update Mode B extension renderers + applyTrackFilter + renderDeckStage
    render_deck_js = (
        MODE_B_EXTENSION_JS.strip("\n")
        + "\n    function applyTrackFilter() {\n"
        + '      document.querySelectorAll("[data-track-id]").forEach(btn => {\n'
        + '        const act = btn.getAttribute("data-track-id") === courseState.trackFilter;\n'
        + '        btn.classList.toggle("active", act);\n'
        + '        btn.setAttribute("aria-pressed", act ? "true" : "false");\n'
        + '      });\n'
        + '      const q = (document.getElementById("course-ep-search")?.value || "").trim().toLowerCase();\n'
        + '      let shown = 0;\n'
        + '      let watchedCnt = 0;\n'
        + '      const epBtns = getEpButtons();\n'
        + '      epBtns.forEach(btn => {\n'
        + '        const tr = btn.getAttribute("data-ep-track");\n'
        + '        const eid = btn.getAttribute("data-ep-id");\n'
        + '        const isW = isEpisodeWatched(eid);\n'
        + '        if (isW) watchedCnt++;\n'
        + '        btn.classList.toggle("watched", isW);\n'
        + '        const mark = btn.querySelector(".ep-done-mark");\n'
        + '        if (mark) mark.textContent = isW ? " ✓" : "";\n'
        + '        const matchTrack = courseState.trackFilter === "all" || tr === courseState.trackFilter;\n'
        + '        const matchUnread = !courseState.unreadOnly || !isW;\n'
        + '        const hay = EP_SEARCH_HAY[eid] || eid;\n'
        + '        const matchQ = !q || hay.includes(q);\n'
        + '        const vis = matchTrack && matchUnread && matchQ;\n'
        + '        btn.style.display = vis ? "" : "none";\n'
        + '        if (vis) shown++;\n'
        + '      });\n'
        + '      const emptyEl = document.getElementById("course-ep-empty");\n'
        + '      if (emptyEl) emptyEl.style.display = shown === 0 ? "block" : "none";\n'
        + '      const cntEl = document.getElementById("course-ep-count");\n'
        + '      if (cntEl) cntEl.textContent = `显示 ${shown} / ${EP_ORDER.length} 集 · 已看 ${watchedCnt}`;\n'
        + '      const navCntEl = document.getElementById("nav-course-cnt");\n'
        + '      if (navCntEl) navCntEl.textContent = `${watchedCnt}/${EP_ORDER.length}`;\n'
        + "    }\n\n"
        + "    function renderDeckStage() {\n"
        + "      const ep = getActiveEpisode();\n"
        + "      const deckIdx = courseState.activeDeckChapIdx ?? courseState.activeChapIdx;\n"
        + "      const ch = getActiveChapters()[deckIdx];\n"
        + '      let html = "";\n'
        + '      if (courseState.epId === "ep01") html = renderEp01Stage(ch);\n'
        + '      else if (courseState.epId === "ep02") html = renderEp02Stage(ch);\n'
        + '      else if (courseState.epId === "ep03") html = renderEp03Stage(ch);\n'
        + '      else if (courseState.epId === "ep04") html = renderEp04Stage(ch);\n'
        + "      else html = renderGenericLoopStage(ep, ch);\n"
        + '      document.getElementById("deck-stage").innerHTML = html;\n'
        + "    }"
    )
    html_new = replace_marked_block(
        html_new,
        "// SYNC:MODE_B_EXT:START",
        "// SYNC:MODE_B_EXT:END",
        render_deck_js,
    )

    # 4. Click + search + filter handlers (bounded markers)
    new_ep_click = """    document.addEventListener("click", (e) => {
      const jumpBtn = e.target.closest("[data-jump-ep]");
      if (jumpBtn) {
        const eid = jumpBtn.getAttribute("data-jump-ep");
        const searchEl = document.getElementById("course-ep-search");
        if (searchEl) searchEl.value = "";
        courseState.unreadOnly = false;
        const uBtn = document.getElementById("course-unread-btn");
        if (uBtn) { uBtn.classList.remove("btn-accent", "active"); }
        switchEpisode(eid);
        applyTrackFilter();
        document.getElementById("course")?.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }
      const trBtn = e.target.closest("[data-track-id]");
      if (trBtn) {
        courseState.trackFilter = trBtn.getAttribute("data-track-id");
        applyTrackFilter();
        return;
      }
      const epBtn = e.target.closest("[data-ep-id]");
      if (epBtn) switchEpisode(epBtn.getAttribute("data-ep-id"));
    });
    document.addEventListener("input", (e) => {
      if (e.target && e.target.id === "course-ep-search") applyTrackFilter();
    });
    document.getElementById("course-unread-btn")?.addEventListener("click", (e) => {
      courseState.unreadOnly = !courseState.unreadOnly;
      e.currentTarget.classList.toggle("btn-accent", courseState.unreadOnly);
      e.currentTarget.classList.toggle("active", courseState.unreadOnly);
      applyTrackFilter();
    });
    document.getElementById("course-expand-btn")?.addEventListener("click", (e) => {
      courseState.epExpanded = !courseState.epExpanded;
      const sw = document.getElementById("episode-switcher");
      if (sw) sw.classList.toggle("is-expanded", courseState.epExpanded);
      e.currentTarget.textContent = courseState.epExpanded ? "收起" : "展开";
      e.currentTarget.classList.toggle("active", courseState.epExpanded);
    });"""
    html_new = replace_marked_block(
        html_new,
        "// SYNC:CLICK_HANDLERS:START",
        "// SYNC:CLICK_HANDLERS:END",
        new_ep_click,
    )

    # 5. Boot sequence (bounded markers)
    boot_block = "    initCourseEnhancements();\n    applyTrackFilter();\n    renderEpisodeMeta();"
    html_new = replace_marked_block(html_new, "// SYNC:BOOT:START", "// SYNC:BOOT:END", boot_block)

    INDEX_HTML.write_text(html_new, encoding="utf-8")
    print(f"Synced {len(episodes)} episodes into {INDEX_HTML} ({len(html_new):,} bytes)")


if __name__ == "__main__":
    main()
