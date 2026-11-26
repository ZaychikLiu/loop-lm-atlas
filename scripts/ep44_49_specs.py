#!/usr/bin/env python3
"""
Track 06 (EP.44 - EP.49): 隐式思维链、隐态解码与反馈
  - ep44: Hierarchical Reasoning Model / HRM (2506.21734)
  - ep45: Less is More / TRM (2510.04871)
  - ep46: Coconut (2412.06769)
  - ep47: CODI (2502.21074)
  - ep48: Do Latent Tokens Think? (2512.21711)
  - ep49: Emergence of Superposition (2509.23365)

Validate with:
  python3 scripts/validate_specs.py ep44_49_specs
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_video_engine import build_episode

EPISODES_44_49 = [
    # =========================================================================
    # EP.44 — Hierarchical Reasoning Model (HRM, arXiv:2506.21734)
    # =========================================================================
    {
        "id": "ep44",
        "mp4_name": "ep44_hrm.mp4",
        "chrome_badge": "EP.44 · HRM (arXiv:2506.21734)",
        "s1": {
            "left_title": "开启 Track 06：从大模型预训练循环转向「隐式推理与思维链」",
            "nodes": [
                ("传统 LLM + 显式 CoT", "把推理摊平在自然语言词表上，依赖海量数据且易因单步出错全盘崩", "blue"),
                ("常规 RNN / 固定深层", "RNN 易早收敛停滞且需 O(T) 内存 BPTT；深堆叠则受困于梯度消失", "red"),
                ("EP.44 · HRM (2506.21734)", "受皮层多时间尺度启发：H/L 双模块耦合 + 1步梯度近似 + 深度监督", "accent"),
                ("27M 小模型千样本出圈", "无预训练/无 CoT：Sudoku-Extreme 55.0%、Maze-Hard 74.5%、ARC-1 40.3%", "green"),
            ],
            "right_tag": "核心范式 · 分层收敛",
            "right_title": "用「慢规划 + 快精修」打破浅层 Transformer 复杂度上限",
            "old_title": "标准 Transformer 与朴素 RNN 的双重困境",
            "old_points": [
                "固定深度 Transformer 属于 AC0 / TC0 复杂度，无法端到端执行深层树搜索",
                "标准 RNN 隐状态会迅速坍缩到不动点，后续迭代步的残差更新趋近于零",
                "完整 BPTT 需缓存全轨迹激活，O(T) 显存开销限制深层推理扩展",
            ],
            "new_title": "HRM 三大设计支柱（27M 主干 + ~1000 样本）",
            "new_points": [
                "双时间尺度循环：L 模块快跑 T 步逼近局部平衡，H 模块慢更新并重置 L 上下文",
                "1-Step 梯度近似 + 深度监督：依托 DEQ 不动点思想，仅回传末步获 O(1) 内存",
                "Q-learning 自适应停机 (ACT)：动态决定监督段数，在数独上实现推理时扩展",
            ],
            "pills": [("主干参数: 27M", "blue"), ("训练样本: ~1,000", "accent"), ("ARC-AGI-1: 40.3%", "green")],
        },
        "s2": {
            "left_title": "HRM 网络架构：输入投影 + L/H 双频编码器循环 + Q-Head 停机",
            "input_title": "离散网格输入 x",
            "input_sub": "30x30 展平 + Puzzle Embedding",
            "inject_title": "输入表征 x~ = f_I(x)",
            "inject_sub": "每步相加注入 L 模块 (无偏置)",
            "core_title": "双频耦合循环核 (Encoder-Only Llama 块)",
            "core_blocks": [
                ("1. 低层快模块 f_L (每步更新)", "z_L <- f_L(z_L + z_H + x~)，执行密集搜索与细节修正", "blue"),
                ("2. 高层慢模块 f_H (每 T 步更新)", "周期末吸收 z_L 终态更新 z_H，重置下一轮探索方向", "accent"),
                ("3. Post-Norm RMSNorm + RoPE + GLU", "截断 LeCun 初始化 + Adam-atan2 + stablemax 稳态训练", "green"),
            ],
            "loop_badge": "N=2, T=2",
            "output_title": "Output Head f_O(z_H) & Q-Head",
            "output_sub": "输出预测 y_hat + 停机/继续 Q 值估计",
            "right_tag": "原文规格与神经科学对照",
            "right_title": "分层收敛机制与表征维度分离",
            "cards": [
                ("分层收敛 (Hierarchical Convergence)", "防早衰停滞", "每 T 步内 f_L 稳定收敛到当前 z_H 条件下的局部不动点；随后 f_H 更新打破旧平衡，在残差曲线上形成周期性脉冲，维持 N*T 步有效算力。", "accent"),
                ("深度监督 + 1-Step 近似梯度", "O(1) 显存", "将推理拆成 m=1..M_max 个独立段，段间 detach 隐藏态；受 DEQ (I-J)^(-1)~I 启发，段内仅对最后一次 f_L 和 f_H 求梯度。", "blue"),
                ("脑科学维度对照 (PR = 89.95 vs 30.22)", "比率 ~2.98", "训练后高层 z_H 参与率 PR=89.95 且随任务数扩张，低层 z_L 仅 30.22；未训练随机网络两者均约 41，呈现与小鼠皮层一致的层级分离。", "green"),
            ],
            "bottom_formula": "1-Step Grad: Output -> final f_H -> final f_L -> f_I  |  L_ACT = L_seq(y_hat, y) + BCE(Q_hat, G_hat)",
        },
        "s3": {
            "left_tag": "训练管线 · 深度监督 + Q-Learning ACT",
            "left_title": "无 BPTT 的分段递推与自适应计算时间",
            "train_steps": [
                ("1. 段内前向 (N*T-1 步 no_grad + 末步 grad)", "默认 n=2, T=2 共 6 次调用，前 4 次脱离计算图，仅末两次反传", "blue"),
                ("2. 段间深度监督 (M <= M_max=16)", "每段独立计算稳定交叉熵损失并立即优化，detach 隐藏态防梯度爆炸", "accent"),
                ("3. Q-Head 自适应停机与推理外推", "Q_halt 学预测正确率 1{y_hat==y}；测试时可直接拉大 M_max 获取增益", "green"),
            ],
            "pitfall_color": "red",
            "pitfall_title": "ARC Prize 官方消融 & 社区拆解：高分背后的三层滤镜",
            "pitfall_lines": [
                "- 真实主角：ARC Prize 复现显示深度监督使精度从 19% 翻倍到 39%，H-L 仅+3.3%",
                "- 隐藏算力账：H2L2 配置实际消耗约 3x 推理算力与 1.67x 训练算力 (vs 同参基线)",
                "- 巨量查表嵌入：每拼图配专属 Puzzle Embedding，总嵌入表高达 ~500M 参数!",
                "- URM 对照证伪：极简 loop + 截断梯度在 ARC-AGI-1 达 58.5%，比 HRM 高 ~10%",
            ],
            "right_tag": "推理流程图 · 分层状态演化",
            "right_title": "从多线程并行探索到 Q-Head 动态截断",
            "inf_step1": "输入谜题 x + Puzzle Token -> 初始化 z_H^0, z_L^0",
            "inf_step2_title": "执行段 m：跑 T 步快循环 f_L -> 更新 1 步 f_H",
            "inf_step2_sub": "迷宫如并行剪枝 / 数独如 DFS 回溯 / ARC 如爬山精修",
            "diamond_title": "Q_halt > Q_cont?",
            "diamond_cond": "m >= M_min 或达 M_max",
            "no_label": "Continue:",
            "no_sub": "m < M_max 续推",
            "yes_label": "Halt -> 解码 f_O(z_H) 并结合 1000x 数据增强投票输出",
            "inf_card_title": "Figure 5 & 玩具任务「甜点区间」实证洞察",
            "inf_card_line1": "Sudoku-Extreme 上 ACT 平均步数稳定在 <2 步，推理拉到 M_max=16 仍持续提分",
            "inf_card_line2": "但规则玩具任务存在规模甜点区：1,145 条数独训 14K epoch 即可 98.1%，难直接外推通用语言",
        },
        "s4": {
            "left_tag": "原论文核心成绩单 (Fig 1 / TRM Table 4-5)",
            "left_title": "27M 参数 + ~1,000 样本硬刚大模型 CoT",
            "headers": ("基准任务 (样本量)", "强力 LLM / 同参基线", "HRM (27M 实测)"),
            "rows": [
                ("Sudoku-Extreme (1K train)", "R1 / o3-mini / Direct: 0.0%", "HRM: 55.0%", "423K 测试集；均值需 22 次回溯"),
                ("Maze-Hard 30x30 (1K train)", "R1 / o3-mini / Direct: 0.0%", "HRM: 74.5%", "最短路径长度 >110 的最优寻路"),
                ("ARC-AGI-1 (2 tries)", "o3-mini-high: 34.5% | Direct: 21.0%", "HRM: 40.3%", "Claude 3.7 8K: 21.2% | R1: 15.8%"),
                ("ARC-AGI-2 (2 tries)", "o3-mini-high: 3.0% | Direct: 0.0%", "HRM: 5.0%", "Deepseek R1: 1.3% (Claude 3.7: 0.9%)"),
                ("ARC-AGI-1 (ARC Prize 消融)", "Single-step 无深监督: 19%", "深监督+单传: 35.7% -> HRM 39%", "外层精修+TTT 才是核心驱动力"),
            ],
            "right_tag": "机制拆解与诚实局限",
            "right_title": "生物叙事之外，真正经得起检验的是什么？",
            "ablations": [
                ("洞察 1 · 任务自适应隐式算法 (Figure 7)", "解码中间态可见：HRM 在迷宫呈多路同步试探，在数独呈回溯修正，在 ARC 呈渐进爬山优化。", "green"),
                ("洞察 2 · 后续纯文本版 HRM-Text 的警示", "2605.20613 移除了 Puzzle Embedding 并用 40B token/$1500 训 1B 模型，但被指出本质是合成 QA+Prefix LM 前移后训练红利。", "blue"),
            ],
            "lim_title": "客观局限性与待解争议 (Limitations)",
            "lim_lines": [
                "IFT 1-Step 前提不成立：实际仅跑 4 步后截断，z_L/z_H 残差远未收敛至 0",
                "源码隐藏代价：Q-learning ACT 的 continue 损失在训练时多跑 1 次完整前向 (2x FLOPs)",
                "重度依赖 1000x 数据增强、test-on-eval 设定与 500M 稀疏 Puzzle Embedding",
            ],
        },
        "s5": {
            "banner_sub": "EP.44 小结 · Hierarchical Reasoning Model (arXiv:2506.21734 · Guan Wang et al.)",
            "banner_title": "「慢 H + 快 L」双频循环开启微参数隐空间推理，也留下过拟合与复杂度疑问",
            "cols": ["对比维度", "传统 CoT 大模型", "标准 RNN / 深度前馈", "EP.44 HRM (27M)", "核心亮点与定位"],
            "rows": [
                ["计算载体与深度", "离散文本 Token 串行生成", "受限于静态层数或早收敛", "H/L 双频循环 + 16 段深监督", "可达数百层等效计算深度"],
                ["梯度与显存开销", "显式序列 O(L^2) 注意力", "BPTT 需 O(T) 轨迹显存", "1-Step 近似 + 段间 detach", "前向 O(1) 内存，但 ACT 需 2x 前向"],
                ["代表基准表现", "Sudoku/Maze 0% | ARC-1 34.5%", "Direct pred 27M 仅 21.0% ARC-1", "Sudoku 55.0% / Maze 74.5%", "ARC-1 40.3% / ARC-2 5.0%"],
                ["社区与理论反思", "语言推理脆弱且词表冗余", "缺少测试时迭代精修机制", "H-L 仿生叙事 + 500M 拼图嵌入", "核心增益来自外层循环与 TTT"],
            ],
            "footer_title": "灵魂追问：如果去掉大脑仿生包装、去掉 IFT 不动点假设、去掉双网络，只留极简递归会怎样？",
            "footer_sub": "下集 EP.45《Less is More: TRM》：Alexia Jolicoeur-Martineau 用单网络 2 层 7M 参数反杀 27M HRM！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "27M 挑战千亿 CoT",
                "title": "开篇：27M 参数无预训练的 HRM，如何引爆隐空间推理热潮？",
                "lines": [
                    "欢迎来到第六赛道的第一集！今天我们聚焦 2025 年下半年刷屏社区的 Hierarchical Reasoning Model，简称 HRM。",
                    "传统大模型依赖自然语言思维链 CoT，不仅需要海量语料，而且在数独、迷宫这类需要深度回溯的算法谜题上往往直接交出零分。",
                    "HRM 的思路是彻底绕开语言词表，用受人脑皮层启发的高低频双循环模块在隐空间里直接推演，仅靠 2700 万参数和约 1000 条训练样本就拿下 Sudoku-Extreme 55.0%、Maze-Hard 74.5% 和 ARC-AGI-1 40.3%。",
                    "不过随着 ARC Prize 官方团队与后续研究介入消融，我们也得以看清高分背后到底哪些来自架构创新，哪些来自外层循环与数据工程。",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "双频结构与分层收敛",
                "title": "内部架构：快模块 f_L 与慢模块 f_H 的分层收敛机制",
                "lines": [
                    "先拆解 HRM 的网络骨架：它由编码器结构的低层快模块 f_L 和高层慢模块 f_H 组成，采用无偏置 Llama 风格块、Post-Norm RMSNorm 与 RoPE。",
                    "在一个前向段内，f_L 会固定接收当前高层状态 z_H 和输入特征 x~ 连续迭代 T 步，逼近一个局部平衡态；随后 f_H 才更新一次 z_H，相当于给 f_L 重置探索上下文，打破普通 RNN 过早收敛停滞的魔咒。",
                    "训练上，HRM 借鉴 DEQ 隐函数定理做了 1-Step 梯度近似，仅对每段最后一次 f_L 和 f_H 求梯度，从而把 BPTT 的线性显存压成常数 O(1)，并在段与段之间 detach 隐藏态执行多步深度监督。",
                    "有趣的是，论文测量发现训练后高层状态的参与率 PR 达到 89.95，远高于低层的 30.22，而未训练网络两者几乎一致，呼应了大脑皮层的表征维度分化。",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "监督流程与社区消融",
                "title": "训练推理流程与硬核消融：外层循环、算力账与拼图嵌入",
                "lines": [
                    "在流程设计上，HRM 引入了基于 Q-learning 的自适应计算时间 ACT，用 Q_halt 和 Q_continue 两个动作决定是否提前结束最多 16 段的深度监督，推理时甚至能把最大步数拉到 16 实现测试时扩展。",
                    "但对照 ARC Prize 官方复现报告，真相更加清晰：开启深度监督本身就让 ARC 精度从 19% 翻倍到 39%，而复杂的高低频分层相比单层精修只多了约 3.3 个百分点。",
                    "此外如果算清真实算力账，H2L2 配置的推理算力是同参数基线的 3 倍、训练算力是 1.67 倍；源码里还为每道 ARC 拼图分配了独立嵌入，使总嵌入表膨胀到约 5 亿参数。",
                    "甚至在纯规则玩具任务上还存在模型规模甜点区间：千余条数独多轮过拟合就能跑到 98% 以上，后续纯文本版 HRM-Text 也被社区指出实质是把合成问答与 Prefix LM 前移到了预训练。",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "实测对比与理论硬伤",
                "title": "论文跑分与诚实局限：不动点假设失真与双倍前向代价",
                "lines": [
                    "从原论文战绩表看，HRM 在需要深层搜索的封闭规则集上优势极强：Sudoku-Extreme 55.0%、30x30 迷宫 74.5%，而对比的 Deepseek R1 与 o3-mini-high 均为 0%。",
                    "在归纳推理 ARC-AGI-1 上，经过 1000 倍数据增强与两次尝试投票，HRM 拿到 40.3%，高于 o3-mini-high 的 34.5% 与 27M 直接预测基线的 21.0%，ARC-AGI-2 也拿到 5.0%。",
                    "不过客观审视它的理论硬伤同样明显：默认 n=2、T=2 只循环 4 步就截断梯度，此时 z_L 和 z_H 的残差根本没有收敛到零，强行套用不动点定理缺乏严格保证。",
                    "更关键的是，官方代码中的 Q-learning continue 损失每步都要额外多跑一次完整前向，悄悄翻倍了训练计算量，且没有提供系统消融表来证明双网络和仿生解释的必要性。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "小结与引出 TRM",
                "title": "本集小结：剥离仿生外壳，极简递归 TRM 即将登场",
                "lines": [
                    "回顾 EP.44 HRM，它最大的历史价值是证明了：哪怕只有两千多万主干参数，只要把深度监督和多步隐态精修做扎实，小模型也能在强逻辑谜题上与千亿大模型掰手腕。",
                    "但同时，它的双网络、四层堆叠、不动点近似以及两趟前向的 ACT 设计，究竟哪些是真正不可替代的，哪些只是冗余负担？",
                    "下一集 EP.45 我们来看发表于三个月后的名篇《Less is More: Tiny Recursive Model》！",
                    "作者 Alexia Jolicoeur-Martineau 把一切繁琐理论和生物类比拆个精光，只用单个两层、700 万参数的微型网络，就在四大基准上全面反杀了 27M 的 HRM！",
                ],
            },
        ],
    },

    # =========================================================================
    # EP.45 — Less is More: Tiny Recursive Model (TRM, arXiv:2510.04871)
    # =========================================================================
    {
        "id": "ep45",
        "mp4_name": "ep45_trm.mp4",
        "chrome_badge": "EP.45 · TRM (arXiv:2510.04871)",
        "s1": {
            "left_title": "直击 EP.44 HRM 的三大冗余：真的需要脑科学与不动点定理吗？",
            "nodes": [
                ("EP.44 · HRM (27M)", "2 个 4 层网络 + IFT 1-Step 近似 + 2 趟前向 Q-Learning ACT", "blue"),
                ("TRM 核心质疑 1", "只走 4 步残差远未归零，不动点定理根本不成立；Q-ACT 悄悄 2x 前向", "red"),
                ("TRM 核心质疑 2", "z_H 和 z_L 根本不是脑科学高低频：就是「当前答案 y」和「草稿潜态 z」！", "accent"),
                ("EP.45 · TRM (7M / 5M)", "单个 2 层微网络 + 全递归反传 + EMA + 1-Pass ACT，全面反杀 HRM！", "green"),
            ],
            "right_tag": "极简主义胜利 · Less is More",
            "right_title": "去掉一切繁文缛节，参数砍至 1/4 反超全部基准",
            "old_title": "HRM 的三处复杂却低效的设计",
            "old_points": [
                "依赖 IFT 1-Step 梯度近似，仅反传最后 2 步 (Sudoku 仅 56.5%)",
                "独立 f_H 与 f_L 各 4 层共 27M，小样本任务上参数过多反致过拟合",
                "Q-learning ACT 的 continue 损失需要额外一次前向 (NFP=2)",
            ],
            "new_title": "TRM 的五大极简重构（单网络仅 2 层）",
            "new_points": [
                "重解释双变量：(y, z) 即当前解嵌入 + 潜态推理草稿，靠是否含 x 区分任务",
                "去掉 IFT：单周期内对 n=6 次更新 z + 1 次更新 y 完整反传 (87.4%!)",
                "砍掉 continue 损失仅留 BCE 停机 (NFP=1)，叠加 EMA=0.999 防坍塌",
            ],
            "pills": [("单网仅 2 层: 7M/5M", "accent"), ("Sudoku: 87.4% (+32.4)", "green"), ("ARC-1: 44.6% / ARC-2: 7.8%", "blue")],
        },
        "s2": {
            "left_title": "TRM 单网络双变量架构：同一块 2 层微网络兼顾「草稿推演 z」与「答案精修 y」",
            "input_title": "问题嵌入 x (可选传入)",
            "input_sub": "定长小网格用 MLP / 30x30 用 Self-Att",
            "inject_title": "输入开关区分职责",
            "inject_sub": "传入 x -> 推演 z | 屏蔽 x -> 更新 y",
            "core_title": "Tiny Single Network (仅 2 层! 5M-7M 参数)",
            "core_blocks": [
                ("1. 潜态递归更新 z (循环 n=6 次)", "z <- net(x, y, z)：类似隐式 CoT 草稿本不断推敲线索", "blue"),
                ("2. 答案状态精修 y (执行 1 次)", "y <- net(y, z)：屏蔽 x，专心把推理结果写回候选解 y", "accent"),
                ("3. 完整周期反传 (T=3: 2轮无梯 + 1轮全反传)", "舍弃 1-Step 近似与 TorchDEQ，等效深度 2*(6+1)*3=42", "green"),
            ],
            "loop_badge": "n=6, T=3",
            "output_title": "Output Head(y) + 1-Pass Q-Head(y)",
            "output_sub": "argmax 解码最终答案；BCE 单趟判定是否达标停机",
            "right_tag": "Table 1 & Table 2 关键消融规律",
            "right_title": "为什么「单网 + 2 层 + 2 变量」是最优解？",
            "cards": [
                ("为什么恰好需要 2 个状态 (y, z)?", "Table 2 实证", "单变量 z 被迫把解硬塞进草稿 (仅 71.9%)；多尺度拆成 n+1=7 个状态反而降至 77.6%；唯独 (y, z) 记忆解与过程达 87.4%！", "accent"),
                ("为什么 2 层反而吊打 4 层与 MoE?", "防小数据过拟合", "同等效深度下，4 层 (n=3, 10M) 仅 79.5%，2 层 (n=6, 5M) 飙到 87.4%！作者实测把 SwiGLU 换成 MoE 也因容量过剩而严重掉点。", "blue"),
                ("Attention-Free MLP vs Self-Att", "L <= D 的妙招", "9x9 数独序列短于隐藏维 D，用 MLP-Mixer 替换注意力反从 74.7% 升到 87.4%；而 30x30 迷宫/ARC 仍需 Self-Att (7M)。", "green"),
            ],
            "bottom_formula": "latent_rec: for i in range(n): z = net(x,y,z); y = net(y,z)  |  deep_rec: (T-1) no_grad + 1 full_grad",
        },
        "s3": {
            "left_tag": "训练管线 · 全递归反传 + EMA 稳态",
            "left_title": "绕开 TorchDEQ 与 2-Pass ACT 的极简工程配方",
            "train_steps": [
                ("1. T-1 轮无梯度热身 (no_grad)", "先跑 T-1=2 轮 latent_recursion 无痛拉近 (y, z) 至解邻域", "blue"),
                ("2. 第 T 轮全周期 BPTT (n+1=7 步)", "完整反传 6 步 z + 1 步 y，彻底摆脱不动点收敛约束", "accent"),
                ("3. 1-Pass ACT + EMA (0.999)", "BCE(q_hat, y_hat==y) 省去二次前向；EMA 消除小样本崩溃", "green"),
            ],
            "pitfall_color": "warn",
            "pitfall_title": "作者亲自踩坑总结：哪些尝试直接失败了？(Section 4 & 6)",
            "pitfall_lines": [
                "- 接入 TorchDEQ 不动点求解：训练变慢且泛化变差，证明不必强求收敛到不动点",
                "- 折中截断最后 k=4 步反传：没有带来任何泛化收益，不如全周期 n+1 步稳定",
                "- 替换 SwiGLU 为 MoE 或共享输入/输出权重：前者过拟合掉点，后者约束太死崩盘",
                "- 去掉 EMA 或去掉 ACT：不加 EMA 掉至 79.9%，去 ACT 则在单样本耗死丢失样本覆盖",
            ],
            "right_tag": "推理流程图 · N_sup 步迭代精修",
            "right_title": "如何用 7M 微网络完成 42 层等效思考？",
            "inf_step1": "初始化答案 y_init 与草稿 z_init，嵌入输入 x",
            "inf_step2_title": "执行 deep_recursion(x, y, z; n=6, T=3)",
            "inf_step2_sub": "6 次 net(x,y,z) 更新草稿 -> 1 次 net(y,z) 刷新答案",
            "diamond_title": "训练中 q_hat > 0?",
            "diamond_cond": "或达到 N_sup = 16 上限",
            "no_label": "Detach 续跑:",
            "no_sub": "送入下段精修 y",
            "yes_label": "停机输出 argmax(head(y))；测试期跑满 N_sup=16 步冲最高精度",
            "inf_card_title": "Table 3 深度匹配实验：同深度下 TRM 全面领先",
            "inf_card_line1": "相近等效深度 ~42-48 层：HRM (n=3,T=3,4L) 61.6% vs TRM (n=6,T=3,2L) 87.4%!",
            "inf_card_line2": "但 n 再大到 n=12 会触发全周期反传 OOM，验证了「显存换泛化」的权衡边界",
        },
        "s4": {
            "left_tag": "原论文实测榜单 (Table 1 / 4 / 5)",
            "left_title": "7M / 5M 参数全面超越 27M HRM 与主流大模型",
            "headers": ("基准任务 (配置)", "HRM (27M) / LLM 对手", "TRM (5M–7M 实测)"),
            "rows": [
                ("Sudoku-Extreme (1K train)", "HRM 27M: 55.0% | R1: 0.0%", "TRM-MLP (5M): 87.4%", "TRM-Att (7M) 亦达 74.7% (+19.7)"),
                ("Maze-Hard 30x30 (1K train)", "HRM 27M: 74.5% | Direct: 0%", "TRM-Att (7M): 85.3%", "TRM-MLP 在长序列跌至 0.0%"),
                ("ARC-AGI-1 (2 tries)", "HRM: 40.3% | Gemini 2.5 Pro: 37.0%", "TRM-Att (7M): 44.6%", "参数不及大模型 0.01% (o3-mini 34.5%)"),
                ("ARC-AGI-2 (2 tries)", "HRM: 5.0% | Gemini 2.5 Pro: 4.9%", "TRM-Att (7M): 7.8%", "Grok-4-thinking 1.7T 达 16.0%"),
                ("Sudoku 核心消融 (Table 1)", "1-step grad: 56.5% | 分双网: 82.4%", "全反传+单网+EMA: 87.4%", "去掉 EMA 79.9% | 4 层 10M 仅 79.5%"),
            ],
            "right_tag": "科学启示与诚实局限",
            "right_title": "「少即是多」的机制边界在哪里？",
            "ablations": [
                ("发现 1 · 1-Step -> 全周期反传 (+30.9%!)", "Table 1 最震撼单项：保留其余全部设计，仅把 1-step 近似换成 n+1 步完整反传，数独准确率直接从 56.5% 跃升至 87.4%。", "green"),
                ("发现 2 · 反传内存换泛化而非追求平衡态", "作者用反例说明：与其强求网络收敛到 DEQ 不动点，不如让网络在监督循环中直接学习「怎么把任意 (y, z) 往解推进」。", "blue"),
            ],
            "lim_title": "诚实局限性与待解问题 (Limitations)",
            "lim_lines": [
                "全周期 BPTT 存在 OOM 边界：Table 3 中 n=12, T=3 或 T=6 即爆显存 (OOM)",
                "架构敏感性高：MLP 仅在 9x9 短网格封神，到 30x30 Maze/ARC 直接退化需换回 Att",
                "仍属确定性监督学习（单输入仅产单一确定解），未证明可直推开放域多解生成与通用 LLM",
            ],
        },
        "s5": {
            "banner_sub": "EP.45 小结 · Less is More: Tiny Recursive Model (arXiv:2510.04871)",
            "banner_title": "剥掉仿生滤镜后的极简递归：2 层单网 7M 参数在 4 大谜题全面超越 HRM",
            "cols": ["对比维度", "EP.44 HRM (27M)", "TorchDEQ / 折中截断", "EP.45 TRM (5M-7M)", "核心亮点与定位"],
            "rows": [
                ["网络与隐状态", "f_H + f_L 双网 (各 4 层)", "显式求解不动点 z*", "单 2 层微网络 + (y, z)", "以是否含 x 切换推演/更新"],
                ["梯度反传策略", "IFT 1-Step (仅末 2 步)", "隐式微分计算慢且跌分", "T-1 无梯 + 末轮 n+1 全反传", "数独 56.5% -> 87.4% 暴涨"],
                ["ACT 与稳定性", "Q-learning 2x 前向", "无 EMA 易小样本崩溃", "BCE 单趟停机 + EMA 0.999", "省 1 倍前向且稳防过拟合"],
                ["四大基准实绩", "55.0 / 74.5 / 40.3 / 5.0", "泛化不及简单递归", "87.4 / 85.3 / 44.6 / 7.8", "Less is More 典范之作"],
            ],
            "footer_title": "关键转折：HRM 与 TRM 都是固定长度网格上的「非自回归小模型」，怎么把连续潜空间推理搬进自回归大语言模型？",
            "footer_sub": "下集 EP.46《Coconut》：Meta FAIR 首次让自回归 LLM 切入连续潜态模式，引发类 BFS 并行树搜索！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "拆解 HRM 三大冗余",
                "title": "极简风暴：为什么 2 层单网络的 TRM 能全面反杀 27M HRM？",
                "lines": [
                    "欢迎回到第六赛道第二集！上一集我们看到 HRM 在数独与 ARC 上表现惊艳，但它的双频模块、脑科学类比和不动点近似也让人直呼复杂。",
                    "2025 年 10 月，Alexia Jolicoeur-Martineau 发表了这篇极具启发性的《Less is More: Tiny Recursive Model》，对 HRM 做了一次彻底的奥卡姆剃刀式手术。",
                    "作者指出三大硬伤：HRM 只走 4 步就用不动点定理根本不满足收敛前提；代码里的 Q-learning ACT 偷偷跑了两趟前向；而所谓高层和低层状态，其实只是当前答案 y 和潜态草稿 z。",
                    "基于这个洞见，TRM 只保留一个两层的微型网络，参数量砍到 5M 到 7M，结果把 Sudoku-Extreme 从 55% 推上 87.4%，ARC-AGI-1 也从 40.3% 涨到 44.6%！",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "单网双状态架构",
                "title": "内部机制：一个 2 层网络如何在「写草稿 z」和「改答案 y」间切换？",
                "lines": [
                    "来看 TRM 极为干净的双变量结构：给定输入问题 x、当前答案嵌入 y 和潜态推理特征 z，每次递归只需要一个两层的小网络就够了。",
                    "当输入包含 x、y 和 z 时，网络负责迭代更新草稿 z，连跑 n=6 步相当于在隐空间里打腹稿；随后屏蔽输入 x、只传入 y 和 z，同一个网络就会把草稿提炼进候选答案 y 里。",
                    "论文 Table 2 的消融精准回答了为什么必须恰好有两个状态：如果只保留单状态 z，模型被迫把答案和过程混在一起，数独暴跌到 71.9%；拆成 7 个多尺度状态也只有 77.6%，唯有 (y, z) 拿到 87.4%。",
                    "作者甚至发现，在 9x9 数独这种序列短于隐藏维的定长任务上，用 MLP-Mixer 取代自注意力还能再涨近 13 个点，而两层网络比四层甚至 MoE 更不容易在小数据上过拟合。",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "全反传与失败踩坑",
                "title": "训练配方与踩坑录：甩掉不动点定理，用 EMA 与单趟 ACT 稳训",
                "lines": [
                    "在梯度计算上，TRM 完全放弃了 1-Step 近似和隐函数定理：每轮深度监督跑 T=3 个周期，前两轮关闭梯度无痛逼近解，最后一轮对全部 n+1 步完整反向传播。",
                    "仅这一处改动就在 Table 1 里让数独准确率从 56.5% 飙升到 87.4%，甚至作者亲自试过接 TorchDEQ 求解严格不动点，结果训练更慢、泛化更差。",
                    "同时，TRM 把 ACT 的 Q-learning continue 损失砍掉，只留一个二元交叉熵判断是否答对，把每步优化前向次数从 2 次降回 1 次，并加上 0.999 的 EMA 防止小样本训练中途坍塌。",
                    "当然完整反传也有现实代价：Table 3 显示当单周期步数拉到 n=12 时会直接爆显存 OOM，这也是「以显存换精准梯度信号」的物理边界。",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "四大基准与局限",
                "title": "全面战绩与诚实边界：Less is More 为何在封闭谜题奏效？",
                "lines": [
                    "看论文 Table 4 和 Table 5 的总成绩单：TRM-MLP 用 500 万参数把 Sudoku-Extreme 刷到 87.4%，TRM-Att 用 700 万参数把 30x30 迷宫推到 85.3%。",
                    "在 ARC-AGI-1 和 ARC-AGI-2 上，700 万参数的 TRM 分别拿下 44.6% 和 7.8%，不仅全面超越 2700 万的 HRM，也超过了 Gemini 2.5 Pro 的 37.0% 与 4.9%。",
                    "不过我们也要清醒看到它的边界：作者坦承这仍是基于重度千倍数据增强的确定性监督模型，每个输入只输出唯一答案，还没有推广到开放域多解生成和通用大语言模型。",
                    "况且 9x9 数独封神的 MLP 变体到了 30x30 迷宫直接掉回 0%，说明结构选择高度依赖任务几何特性。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "小结与转向 LLM",
                "title": "本集小结：从网格递归迈向自回归 LLM 连续思维链 Coconut",
                "lines": [
                    "总结 EP.45 TRM：它用最朴素的工程消融证明，递归推理的威力来自外层迭代精修与充分的局部反传，而不是玄奥的仿生分层或不动点数学包装。",
                    "但到目前为止，HRM 和 TRM 都是在定长二维网格上从零训练的专用小模型，还无法直接嫁接到通用的自回归大语言模型上。",
                    "如果我们直接让预训练好的自回归 LLM 在推理时不落盘成离散汉字或英文词，而是把最后一层隐藏状态直接喂回下一位输入会怎样？",
                    "下一集 EP.46，我们正式进入 Meta FAIR 的开创性工作《Coconut: Chain of Continuous Thought》！",
                ],
            },
        ],
    },

    # =========================================================================
    # EP.46 — Coconut: Chain of Continuous Thought (arXiv:2412.06769)
    # =========================================================================
    {
        "id": "ep46",
        "mp4_name": "ep46_coconut.mp4",
        "chrome_badge": "EP.46 · Coconut (arXiv:2412.06769)",
        "s1": {
            "left_title": "范式跨界：把连续潜空间思考正式装进自回归 LLM！",
            "nodes": [
                ("标准 LLM + 显式 CoT", "每想一步必须经 LM Head 投影回词表采样，大量词只为语法流畅", "blue"),
                ("关键规划瓶颈", "离散采样瞬间丢弃连续概率分布，一旦贪心选错分支无法回溯", "red"),
                ("EP.46 · Coconut (2412.06769)", "直接把顶层隐藏态 h_t 当作下一步输入嵌入，开启连续思考模式", "accent"),
                ("涌现潜态 BFS 树搜索", "同时叠加多条候选路径后再消去错枝：ProsQA 97.0% 碾压 CoT 77.5%!", "green"),
            ],
            "right_tag": "语言模式 <-> 潜态模式",
            "right_title": "释放不受词表束缚的连续思维链 (Chain of Continuous Thought)",
            "old_title": "强迫思考「逐词落盘」的代价",
            "old_points": [
                "大多数 CoT 词元仅维系文本连贯性，真正决定推理规划的关键词极少数",
                "离散 argmax / 采样强制过早拍板单一路径，树搜索分叉点极易幻觉编边",
                "传统 <pause> 或填充分隔符无法直接继承高层连续计算轨迹",
            ],
            "new_title": "Coconut 三大机制创新",
            "new_points": [
                "特殊边界符 <bot> / <eot> 切换模式，区间内直接令 E_{t+1} = h_t^(L)",
                "多阶段课程训练：逐阶段用 c 个连续思考向量替换前 k 步显式 CoT",
                "隐态同时编码多路候选节点 (BFS 叠加态)，推迟拍板直到接近叶节点",
            ],
            "pills": [("基座: GPT-2 / Llama3", "blue"), ("ProsQA: 97.0% vs 77.5%", "green"), ("Token 数: 14.2 vs 49.4", "accent")],
        },
        "s2": {
            "left_title": "Coconut 切换架构：<bot> 进入潜态闭环回灌，完成后经 <eot> 切回语言输出",
            "input_title": "问题序列 x_1..x_i + <bot>",
            "input_sub": "语言模式：正常查词嵌入矩阵 e(x_t)",
            "inject_title": "模式切换开关 (Mode Switch)",
            "inject_sub": "i < t < j 时绕过 LM Head 与词表采样",
            "core_title": "自回归 Transformer 主干 (GPT-2 / Llama 3)",
            "core_blocks": [
                ("1. 潜态直通回灌 (Continuous Thought)", "直接取末层规范化隐藏态 h_t 作为 t+1 步输入向量", "accent"),
                ("2. 多路径叠加与隐式估值 (BFS)", "单向量并行承载多候选分支，随步数收敛到高价值路线", "blue"),
                ("3. <eot> 回归语言解码输出", "插入结束符后恢复 e(x_t) 查表，输出剩余步骤或最终答案", "green"),
            ],
            "loop_badge": "c*k 潜步",
            "output_title": "仅对剩余文本算 NLL 损失",
            "output_sub": "问题与连续潜态区间全部 Mask 掉监督信号",
            "right_tag": "多阶段课程配方 (Fig 2 & Sec 5.1)",
            "right_title": "为什么不能端到端直接训连续潜态？",
            "cards": [
                ("渐进替换课程 (iCoT 启发)", "Stage 0 -> K", "Stage 0 训完整语言 CoT；第 k 阶段砍掉前 k 步文本推理，填入 k*c 个连续思考向量 (GSM8k c=2; 逻辑 c=1)，切换阶段重置优化器。", "accent"),
                ("无课程直接崩回 No-CoT!", "14.4% vs 34.1%", "Table 1 显示若跳过课程直接全潜态训练 (w/o curriculum)，GSM8k 暴跌到 14.4% (不及 No-CoT 16.5%)，ProsQA 也从 97.0% 跌回 76.1%。", "red"),
                ("潜态本质：为预测未来服务", "非压缩旧文本", "损失函数并不强迫 h_t 复原被删掉的 CoT 文本，而是鼓励它形成更利于预测后续答案的并行搜索表征。", "blue"),
            ],
            "bottom_formula": "Latent Mode: E_t = [e(x_1)..e(<bot>), h_i, h_{i+1}..h_{t-1}]  |  Value(node) = P(concept | h_t)",
        },
        "s3": {
            "left_tag": "核心机制揭秘 · 为什么能赢规划任务？",
            "left_title": "隐态树搜索 (Latent BFS) vs 语言贪心死胡同",
            "train_steps": [
                ("1. 第 1 步思考：并行保底探索 (Fig 5-6)", "面对 Alex 四个子节点，首步保留多候选概率分布而非直接贪心锁定", "blue"),
                ("2. 第 2 步思考：剪除死路并聚焦", "虽首步 lempus 值高 (0.33)，次步转向正确子树节点 rorpus (0.87)!", "accent"),
                ("3. 高度越低、估值越准 (Fig 7)", "离叶节点越近分支越少，推迟拍板让模型精准分辨真假可达路径", "green"),
            ],
            "pitfall_color": "warn",
            "pitfall_title": "系统与动力学代价：流形漂移与串行训练瓶颈 (Sec 3 & 文档)",
            "pitfall_lines": [
                "- 串行多趟前向：调度 n 个潜态需跑 n+1 次独立前向，削弱训练期序列并行度",
                "- c=3 失稳掉点 (App C.1)：每步插 3 个潜态在末阶段切换引发 Loss 尖峰与方差放大",
                "- 数学流形漂移风险：无词表锚定多步回灌，在 Lipschitz L_f>1 时误差呈 L_f^K 指数扩散",
                "- 社区工程妥协：部分实践被迫 train soft, infer hard 用离散投影充当信赖域校准",
            ],
            "right_tag": "推理控制流 · 混合插值",
            "right_title": "如何在连续思考与显式语言之间自由切换？",
            "inf_step1": "输入问题 Q 并追加 <bot> 开启潜态模式",
            "inf_step2_title": "自回归前向生成连续向量 h_t -> 喂回下步输入",
            "inf_step2_sub": "定长填充 (或二分类器判停)，共享 KV Cache 省重复算力",
            "diamond_title": "已生成 k*c 个潜步?",
            "diamond_cond": "到达 <eot> 切换点",
            "no_label": "继续潜考:",
            "no_sub": "编码并行分支",
            "yes_label": "插入 <eot> 切回语言模式 -> 输出剩余步骤或最终答案",
            "inf_card_title": "Figure 9 数学题可解释性探针发现",
            "inf_card_line1": "用词嵌入矩阵 W 解码 GSM8k 首步连续潜态，Top 词常对应中间算术结果变量",
            "inf_card_line2": "表明连续向量并非黑箱乱码，在合适引导下能编码浓缩后的计算中间态",
        },
        "s4": {
            "left_tag": "原论文实测战绩 (Table 1 & Table 4 & Table 5)",
            "left_title": "DAG 规划碾压 CoT，效率与精度权衡更优",
            "headers": ("数据集 / 基座配置", "No-CoT / 显式 CoT", "Coconut (原文实测)"),
            "rows": [
                ("ProsQA DAG 规划 (GPT-2)", "CoT: 77.5% (49.4 tok / 0.47s)", "Coconut: 97.0% (14.2 tok)", "推理仅 0.15s；大幅减少幻觉编边"),
                ("ProntoQA 逻辑链 (GPT-2)", "CoT: 98.8% (92.5 tok / 0.85s)", "Coconut: 99.8% (9.0 tok)", "耗时 0.11s (提速 ~7.7x!)"),
                ("GSM8k 数学 (GPT-2, c=2)", "No-CoT 16.5% | CoT 42.9%", "Coconut: 34.1% (8.2 tok)", "胜 iCoT (30.0%) 与 Pause (16.4%)"),
                ("GSM8k 课程消融 (GPT-2)", "w/o curriculum: 14.4%", "w/o thought: 21.6%", "pause as thought: 24.1%"),
                ("Llama 3.2-3B / 3-8B (c=1)", "No-CoT: 26.0% / 42.2%", "Coconut: 31.7% / 43.6%", "大模型长期语言预训练令切换变难"),
            ],
            "right_tag": "结构洞察与诚实局限",
            "right_title": "Coconut 确立了范式，但留下了哪些坑？",
            "ablations": [
                ("洞察 1 · 计算容量决定收益上限", "在简单的 ProntoQA/ProsQA 上，w/o thought 也能凭课程拿 99.9%/95.5%；唯独计算密集的 GSM8k，连续潜态 34.1% 显著拉开差距。", "blue"),
                ("洞察 2 · 延长潜思考可实现测试时扩展", "Figure 8 显示将每步潜态数 c 从 0 增至 1 再到 2，GSM8k 精度稳步攀升，证实潜空间同样能吃下更多测试算力。", "green"),
            ],
            "lim_title": "诚实局限性与后续痛点 (Limitations)",
            "lim_lines": [
                "GSM8k 绝对精度 (34.1%) 仍明显落后于显式 CoT (42.9%)，存在跨阶段遗忘",
                "在 Llama 3-8B 等大模型上相对 No-CoT 仅微涨 +1.4% (42.2% -> 43.6%)",
                "仍强依赖显式 CoT 数据做多阶段课程引导，且后续遭到因果与捷径依赖质疑 (EP.48)",
            ],
        },
        "s5": {
            "banner_sub": "EP.46 小结 · Coconut: Chain of Continuous Thought (arXiv:2412.06769 · Meta FAIR)",
            "banner_title": "用连续隐藏态替代离散词采样：以 BFS 并行搜索破解规划任务贪心死胡同",
            "cols": ["对比维度", "显式语言 CoT", "Pause Token / iCoT", "EP.46 Coconut (c=1,2)", "核心亮点与定位"],
            "rows": [
                ["思考媒介", "离散词表 Token 串行输出", "空白符占坑 / 逐步删 CoT", "顶层连续向量 h_t 直接回灌", "脱离词表通信包袱"],
                ["搜索与表达特性", "单路径贪心，易在分叉口幻觉", "无连续隐态自回归演化", "可叠加多路候选 (类 BFS)", "延迟拍板直至接近叶节点"],
                ["训练与推理效率", "高 Token 延迟；单趟并行训", "2.2-3 tok；iCoT 调参繁琐", "ProsQA 14.2 tok (0.15s)", "需多阶段课程 & n+1 趟训练"],
                ["代表战绩与短板", "GSM8k 42.9% | ProsQA 77.5%", "GSM8k 16.4% / 30.0%", "ProsQA 97.0% | GSM8k 34.1%", "GSM8k 尚不及 CoT 且遗忘"],
            ],
            "footer_title": "核心痛点：Coconut 多阶段课程训练又慢又容易跨阶段遗忘，数学精度 34.1% 还差显式 CoT 42.9% 一大截——怎么一阶段无损蒸馏？",
            "footer_sub": "下集 EP.47《CODI》提出单阶段自蒸馏对齐冒号单 Token 全层激活，首次在 GPT-2 GSM8k 追平显式 CoT！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "连续思考打破词表束缚",
                "title": "范式跃迁：为什么 Coconut 让大模型「只思考、先别说话」？",
                "lines": [
                    "欢迎来到第六赛道第三集！前面两集我们在专用网格小模型里见证了递归的威力，从这集开始，我们正式回到通用自回归大语言模型。",
                    "2024 年底 Meta FAIR 提出的 Coconut 指出一个根本矛盾：人类思维并不依赖语言，CoT 强迫模型每推一步都经过词表采样，大量算力浪费在语法连词上，而且一旦贪心选错分支就再也回不了头。",
                    "Coconut 的改造非常直观：用特殊标记包出一段潜态思考区，在里面直接把 Transformer 最后一层的连续隐藏状态喂回下一步当输入嵌入，跳过离散词采样。",
                    "结果在需要复杂路径规划的 ProsQA 基准上，Coconut 用更少的步数拿下了 97.0% 的准确率，把只有 77.5% 的显式思维链甩在身后！",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "切换架构与课程替换",
                "title": "结构与训练：靠多阶段课程把显式步骤逐步替换成连续向量",
                "lines": [
                    "看 Coconut 的结构图，模型只是在常规语言模式和潜态模式之间切换：遇到开始符后进入连续回灌，遇到结束符再切回正常词表解码。",
                    "不过训练时有一个大坑：如果直接删掉所有思维链让梯度自己学连续向量，Table 1 的无课程消融显示模型在 GSM8k 上只有 14.4%，比直接答还差。",
                    "于是作者借鉴 iCoT 做了多阶段课程：第 0 阶段正常训完整 CoT，之后每进一个阶段就删掉一步语言推理、替换成 c 个连续向量，并且仅对后面剩余的文本算交叉熵损失。",
                    "这样连续向量不必死板压缩被删掉的字面文本，而是被引导去学习最有利于预测未来步骤的高维表征。",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "潜态 BFS 搜索机制",
                "title": "内部机制：连续空间里如何自然长出「广度优先树搜索」？",
                "lines": [
                    "Coconut 为什么在规划任务上比传统思维链强？作者把连续隐藏态投影回词表去探测，发现了类似广度优先搜索 BFS 的并行推演机制。",
                    "面对图搜索的多条分叉路，第 1 步连续思考不会急着拍板，而是同时给多个候选子节点保留可观概率权重，哪怕此时最高分节点其实是条死胡同。",
                    "等到走完第 2 步思考、离答案叶节点更近、估值更确信时，模型才把注意力果断切到真正通往终点的新子树上。",
                    "当然代价也很现实：训练时必须串行跑 n+1 次前向削弱了并行度，而且连续回灌一旦脱离词表锚定，长链推演在理论上也面临流形漂移与误差指数放大的风险。",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "战绩与 GSM8k 落差",
                "title": "实测战绩与局限：逻辑规划封神，但数学题仍落后 CoT",
                "lines": [
                    "来看论文 Table 1 和附录的实测对比：在 GPT-2 尺度下，Coconut 在 ProsQA 拿到 97.0%、生成仅 14.2 个单元耗时 0.15 秒，全面领先 CoT 的 77.5% 与 0.47 秒。",
                    "在 ProntoQA 上更达到 99.8%，比耗费 92 个词元的 CoT 提速将近八倍；在 GSM8k 上拿到 34.1%，也胜过直接回答的 16.5% 和 iCoT 的 30.0%。",
                    "但局限同样清晰地摆在台面上：34.1% 距离显式 CoT 的 42.9% 仍有近 9 个百分点的差距，且在 Llama 3-8B 上相对不写 CoT 仅微弱提升 1.4 个点。",
                    "论文也坦承每步硬塞 3 个潜态会诱发训练震荡，并且这套方法究竟有没有真正推理，后来还遭到专门的因果审计挑战。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "小结与引出 CODI",
                "title": "本集小结：告别多阶段遗忘，自蒸馏 CODI 正面追平 CoT",
                "lines": [
                    "总结 EP.46 Coconut：它用极简洁的隐藏态直通回灌打开了 LLM 连续思维链的大门，并用探针展示了潜态编码并行分支的独特魅力。",
                    "然而多阶段课程不仅调参繁琐、跨阶段容易遗忘，在 GSM8k 这类算术推理上也始终没能追平显式 CoT。",
                    "如果让同一个大模型同时扮演写完整思维链的老师和只用几个潜态思考的学生，把老师的内部隐状态直接蒸馏给学生会怎样？",
                    "下一集 EP.47 我们来看《CODI》——如何单阶段一招对齐，首次在 GPT-2 GSM8k 上正面追平显式思维链！",
                ],
            },
        ],
    },

    # =========================================================================
    # EP.47 — CODI: Self-Distillation CoT (arXiv:2502.21074)
    # =========================================================================
    {
        "id": "ep47",
        "mp4_name": "ep47_codi.mp4",
        "chrome_badge": "EP.47 · CODI (arXiv:2502.21074)",
        "s1": {
            "left_title": "解决 EP.46 Coconut 痛点：如何一阶段训练且无损追平显式 CoT？",
            "nodes": [
                ("iCoT / Coconut (2024)", "依赖多阶段课程逐步删词，易跨阶段遗忘；GSM8k 仍落后 CoT 8.8%", "blue"),
                ("传统外部蒸馏", "维护独立教师模型显存翻倍，且教师特征无法自然适配学生潜态", "red"),
                ("EP.47 · CODI (2502.21074)", "同模型单阶段自蒸馏：对齐「The answer is:」冒号单 Token 全层激活！", "accent"),
                ("首个追平 CoT 的隐式方法", "GPT-2 GSM8k 43.7% (99% 追平 CoT 44.1%)，提速 2.7x-5.9x + 强 OOD!", "green"),
            ],
            "right_tag": "单阶段自蒸馏 · 关键 Token 对齐",
            "right_title": "不模仿中间词表，直接把老师的「推理偏移量」搬进学生隐态",
            "old_title": "Coconut 多阶段课程的两大瓶颈",
            "old_points": [
                "Stage 切换重置优化器并删减语言步骤，导致前期学到的推理技能遗忘",
                "仅靠最终答案交叉熵微弱反传，中间连续潜态缺少明确结构化监督",
                "GSM8k 仅 34.1% 远低于 CoT 44.1%，且难扩展至自然语言冗长 CoT",
            ],
            "new_title": "CODI 四大精巧设计（LoRA 单阶段联合训练）",
            "new_points": [
                "师生共体（Reference Learning）：老师学显式 CoT、学生跑 6 个连续思考",
                "仅对齐答案前导冒号「:」全 M 层激活（Batch 标准差归一化 L1 损失）",
                "刻意剔除 CoT 最后一步防教师抄近道；加 2 层 MLP+LN 区分潜态/词空间",
            ],
            "pills": [("GSM8k GPT-2: 43.7%", "green"), ("压缩率: 3.1x / 8.2x", "accent"), ("抗 OOD 强于 CoT", "blue")],
        },
        "s2": {
            "left_title": "CODI 双分支自蒸馏架构：共享权重 LLM + 冒号单点全层特征对齐",
            "input_title": "同一模型双任务前向",
            "input_sub": "Teacher(Q+CoT+A) | Student(Q+<bot>+6z+<eot>+A)",
            "inject_title": "2 层 MLP + LN 投影",
            "inject_sub": "h_t -> Proj -> 下步输入，隔离潜/词空间",
            "core_title": "共享骨干 LLM (GPT-2 / LLaMA3.2-1B LoRA r=128)",
            "core_blocks": [
                ("1. Teacher 分支 (L_teacher)", "剔除最后一步 CoT 防止直接抄答案，学显式 CoT", "blue"),
                ("2. Student 分支 (L_student)", "自回归生成 6 个连续潜态 z_1..z_6 后输出答案", "accent"),
                ("3. 全层特征对齐 (L_KD @ 冒号 ':')", "sg[h_teacher^l] 与 h_student^l 做批标准差归一化 L1", "green"),
            ],
            "loop_badge": "6 潜思考",
            "output_title": "单阶段联合损失 (无课程切换)",
            "output_sub": "L = alpha*L_student + beta*L_KD + gamma*L_teacher",
            "right_tag": "理论证明与核心消融 (Sec 3.4 & Table 2)",
            "right_title": "为什么只对齐「:」这一个 Token 就够了？",
            "cards": [
                ("理论洞察：CoT Shift 定理 (Eq.4)", "加性偏移载体", "推导证明 CoT 文本 R 对答案前探针 Token q (如 ':') 的贡献近似为一个加性激活偏移 f(W_V R (W_K R)^T q)，浓缩了整条推理链信息！", "blue"),
                ("去最后一步 CoT = 阻断捷径!", "31.7% -> 43.7%", "若老师保留最后一步 CoT (含最终数值)，老师只需把答案拷贝进冒号激活，不再编码推理过程，导致学生暴跌 12 个点！", "red"),
                ("自蒸馏 vs 独立静态教师 (Table 2)", "27.1% -> 43.7%", "用独立静态教师学生仅 27.1%（不会自己生成 CoT 就学不会压缩）；抽掉 L1 蒸馏损失也跌到 24.5%，证实两大损失缺一不可。", "accent"),
            ],
            "bottom_formula": "L_KD = (1/M) * sum_{l=1..M} |sg[h_teacher^l(:)] - h_student^l(:)| / std_teacher^l",
        },
        "s3": {
            "left_tag": "训练超参配比与自然语言压缩",
            "left_title": "从紧凑算式 (3.1x) 到自然语言 CoT (8.2x) 的高效压缩",
            "train_steps": [
                ("1. 跨架构尺度匹配蒸馏权重 beta", "GPT-2 用 beta=1；LLaMA-1B 蒸馏损失小 10 倍故升至 beta=20 (Table A4)", "blue"),
                ("2. 统一固定 6 潜态 + 2 边界符", "共 8 步推理开销，在 GSM8k-Aug 与冗长 GSM8k-NL 均峰值为 6 (Fig 5)", "accent"),
                ("3. OOD 抗过拟合泛化红利", "连续潜态不死记表面句式，在 SVAMP / GSM-Hard / MultiArith 胜出", "green"),
            ],
            "pitfall_color": "blue",
            "pitfall_title": "Table 3 & Table A3 深度探针：CODI 真的学会了中间步骤吗？",
            "pitfall_lines": [
                "+ 词表映射准确率 (Table 3)：1步/2步/3步中间结果 Top-5 命中率达 97.1% / 83.9% / 75.0%!",
                "+ 占位过渡步机制：每两个算出结果的潜态之间常夹着充当算力缓冲的过渡向量",
                "+ 否定「纯抄中间数」假设 (Table A3)：直接用解码出的数字或算符微调仅 34.0%/35.7%",
                "+ 提示词鲁棒性 (Table A6)：换 7 种答案引导词/蒸馏位，均在 39.0%+-1.8% 区间稳定",
            ],
            "right_tag": "推理与探针流程图",
            "right_title": "6 步潜思考如何实现 2.7x–5.9x 推理加速？",
            "inf_step1": "输入问题 Q -> 追加 <bot> 进入连续推理",
            "inf_step2_title": "自回归步进 6 轮：h_t -> MLP+LN -> 下步输入",
            "inf_step2_sub": "注意力自动聚焦关键数字，层内隐式完成算术演算 (Fig 6)",
            "diamond_title": "完成 6 步连续思考?",
            "diamond_cond": "固定 n=6 后插入 <eot>",
            "no_label": "续推 z_{t+1}:",
            "no_sub": "复用 KV Cache",
            "yes_label": "输出 'The answer is:' 直接解码最终答案（总压缩 3.1x–8.2x）",
            "inf_card_title": "Figure 4 实测端到端加速 (A100 GPU, BS=1)",
            "inf_card_line1": "紧凑 GSM8k-Aug (20.3 tok -> 8 步): 压缩 3.1x，推理提速 ~2.7x",
            "inf_card_line2": "冗长 GSM8k-Aug-NL (49.0~65.5 tok -> 8 步): 压缩高达 8.2x，推理提速 5.9x!",
        },
        "s4": {
            "left_tag": "原论文主榜单与 OOD 战绩 (Fig 3 & Table 1)",
            "left_title": "GPT-2 追平 CoT，LLaMA-1B 狂超 Coconut +10~22%",
            "headers": ("数据集 / 基座规模", "CoT-SFT / Coconut", "CODI (6 潜态实测)"),
            "rows": [
                ("GSM8k (GPT-2)", "CoT 44.1% | Coconut 34.1%", "CODI: 43.7%", "99% 追平 CoT！比 Coconut 高 +28.2% 相对增幅"),
                ("GSM8k-NL 冗长版 (GPT-2)", "CoT 34.8% | Coconut 24.9%", "CODI: 35.3%", "反超显式 CoT-SFT (+0.5)！iCoT 崩至 3.2%"),
                ("CommonsenseQA (GPT-2)", "CoT 36.9% | Coconut 38.6%", "CODI: 44.0%", "连续推理减轻小模型造句负担"),
                ("GSM8k / NL (LLaMA3.2-1B)", "CoT 61.6/54.1 | Coco 45.3/27.2", "CODI: 55.6% / 49.7%", "达 CoT 90% 性能，大幅甩开 Coconut 与 iCoT"),
                ("OOD 泛化 (GPT-2, Table 1)", "CoT: 41.8 / 9.8 / 90.7", "CODI: 42.9 / 9.9 / 92.8", "SVAMP / GSM-Hard / MultiArith 全线击败 CoT"),
            ],
            "right_tag": "核心洞见与诚实局限",
            "right_title": "单阶段蒸馏把连续 CoT 拉进实用，但仍有天花板",
            "ablations": [
                ("洞见 1 · 比字面模仿学到更多隐式知识", "Table A3 证实，仅用 CODI 解码出的运算符号和中间结果去监督 GPT-2，只能拿到 35.7%，远不如自蒸馏的 43.7%。", "green"),
                ("洞见 2 · 尺度越大越需放大蒸馏权重", "LLaMA-1B 的原始激活蒸馏损失幅度约为 GPT-2 的 1/10，不将 beta 从 1 调到 20 则精度仅 46.5% -> 51.9% (Table A4)。", "blue"),
            ],
            "lim_title": "原论文诚实局限 (Section 7 Limitations)",
            "lim_lines": [
                "探针粒度受限：多位数字如 35649 会被切分成多个子词，词表映射只能还原首 token",
                "监督锚点单一：负号 '-' 等首答案字符会干扰冒号激活对完整答案的信息集中度",
                "长链反传困难：前几个思考向量需经 6 步以上回传才拿到梯度，难直接扩到超长推理",
            ],
        },
        "s5": {
            "banner_sub": "EP.47 小结 · CODI: Self-Distillation (arXiv:2502.21074 · King's College London)",
            "banner_title": "单阶段同体自蒸馏 + 冒号全层对齐：首次在 GPT-2 上无损追平显式 CoT",
            "cols": ["对比维度", "显式 CoT-SFT", "EP.46 Coconut (课程)", "EP.47 CODI (自蒸馏)", "核心亮点与定位"],
            "rows": [
                ["训练机制", "监督完整 CoT 文本序列", "多阶段删词+重置优化器", "单阶段共享权重师生共训", "免除跨阶段遗忘且省双倍显存"],
                ["核心对齐信号", "逐 Token 语言交叉熵", "仅靠末段答案 NLL", "全层 L1 对齐冒号 ':' 激活", "剔除末步 CoT 阻断偷看答案"],
                ["GSM8k 精度与压缩", "44.1% (20-65 tok)", "34.1% (8.2 tok)", "43.7% (8 步, 3.1x-8.2x)", "NL 版 35.3% 反超 CoT 34.8%"],
                ["OOD 与可解释性", "易过拟合 CoT 表面模板", "依赖课程且小模型易掉点", "OOD 全胜 CoT (GPT-2)", "中间步 Top-5 命中 75%-97%"],
            ],
            "footer_title": "灵魂拷问时刻：不管 Coconut 还是 CODI，这些不吐字、看似优雅的「连续潜态 Token」，究竟在认真思考，还是在偷学数据集捷径？",
            "footer_sub": "下集 EP.48《Do Latent Tokens Think?》直接把 COCONUT 拖进因果干预与对抗测试实验室，测出令人警醒的真相！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "单阶段自蒸馏破局",
                "title": "直击 Coconut 短板：CODI 如何用一阶段自蒸馏追平显式 CoT？",
                "lines": [
                    "欢迎回到第六赛道第四集！上集看到 Coconut 通过多阶段课程实现了潜空间推理，但跨阶段遗忘让它在 GPT-2 GSM8k 上只有 34.1%，明显落后于显式思维链的 44.1%。",
                    "2025 年 2 月底，伦敦国王学院团队提出的 CODI 给出了一个漂亮解法：根本不需要分阶段删词，让同一个大模型在单阶段里同时扮演老师和学生，做特征级自蒸馏。",
                    "具体做法是老师学完整显式思维链，学生只走 6 个连续潜态思考，两者在回答前那个冒号位置对齐全部层的隐藏激活。",
                    "结果 CODI 成为首个在 GPT-2 GSM8k 上正面追平显式 CoT 的隐式方法，准确率飙到 43.7%，同时实现 3.1 倍到 8.2 倍的推理压缩！",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "冒号对齐与阻断捷径",
                "title": "核心设计：为什么只对齐一个「冒号」且必须删掉老师最后一步？",
                "lines": [
                    "CODI 的架构图非常精巧：老师分支和学生分支共享同一个 LoRA 微调后的大模型，学生分支只在连续思考之间加了一个两层 MLP 加 LayerNorm 投影，用来区分潜态流形和词表流形。",
                    "为什么只对齐「The answer is:」里那个冒号一个位置的激活？作者在附录给出理论推导：整条 CoT 的推理作用，本质上会凝聚成对该查询位激活的一个加性偏移向量。",
                    "因此用批标准差归一化后的全层 L1 损失把老师的冒号激活蒸馏给学生，就等于把整条推理链的语义偏移直接搬进了学生的连续潜态里。",
                    "Table 2 的消融还揭露了一个致命细节：如果给老师保留思维链的最后一步，老师会直接把算好的结果抄进冒号里偷懒，学生成绩会从 43.7% 暴跌到 31.7%！必须砍掉最后一步逼老师真算。",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "自然语言压缩与探针",
                "title": "压缩效率与可解释性：冗长 CoT 压缩 8.2 倍，中间计算清晰可探",
                "lines": [
                    "在实用性上，CODI 不再局限于没有文字的纯算式 CoT，面对平均长达 49 到 65 个词元的自然语言思维链 GSM8k-NL，它同样只用 6 个连续思考加两个边界符搞定。",
                    "A100 实测显示，这在紧凑算式上带来 2.7 倍加速和 3.1 倍压缩，在自然语言思维链上更达到惊人的 5.9 倍加速与 8.2 倍压缩。",
                    "更令人惊喜的是它的可解释性：把学生的 6 个潜态向量直接乘回词嵌入表，Table 3 显示单步、两步和三步中间结果的 Top-5 命中率分别高达 97.1%、83.9% 和 75.0%。",
                    "有意思的是，每两个中间结果之间往往夹着一个看似无意义的过渡潜态，作者推测模型需要多个前向步作为缓冲来完成一次复杂计算。",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "主榜 OOD 与诚实局限",
                "title": "成绩单与诚实边界：OOD 反超 CoT，但长链与多子词仍受限",
                "lines": [
                    "来看全面跑分：GPT-2 上 CODI 不仅在 GSM8k 拿到 43.7% 追平 CoT，在冗长版 GSM8k-NL 拿到 35.3%、常识推理 CommonsenseQA 拿到 44.0%，双双反超了显式 CoT-SFT。",
                    "扩展到 LLaMA3.2-1B-Instruct 后，调整蒸馏权重到 20，CODI 在 GSM8k 上拿到 55.6%，把 Coconut 的 45.3% 和 iCoT 的 19.0% 远远甩开。",
                    "更难得的是在 SVAMP、GSM-Hard 和 MultiArith 三大分布外基准上，CODI 在 GPT-2 尺度全线击败显式 CoT，说明不强行背诵字面模板反而减少了过拟合。",
                    "当然局限也客观存在：多位数字会被切分成多个子词导致探针只能还原首位，前几个潜态要隔着六步以上才能收到梯度，也限制了它向超长推理链的直接扩展。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "小结与引出因果审计",
                "title": "本集小结：连续潜态看起来很美，但它真的在「思考」吗？",
                "lines": [
                    "总结 EP.47 CODI：通过单阶段同体自蒸馏和冒号全层对齐，它把连续思维链的精度与压缩率拉到了前所未有的实用高度。",
                    "看到这里，你可能会觉得连续潜空间推理几乎完美无缺——既快又准，还能防过拟合。",
                    "但就在同一时期，另一批研究者提出了最尖锐的质疑：如果这些不透明的连续向量其实只是无意义的占位符，模型全靠暗中死记训练集里的统计捷径拿高分呢？",
                    "下一集 EP.48 我们来看上海交大团队的因果与对抗审计名作《Do Latent Tokens Think?》，给你泼一盆极其清醒的冷水！",
                ],
            },
        ],
    },

    # =========================================================================
    # EP.48 — Do Latent Tokens Think? (arXiv:2512.21711)
    # =========================================================================
    {
        "id": "ep48",
        "mp4_name": "ep48_do_latent_think.mp4",
        "chrome_badge": "EP.48 · Do Latent Tokens Think? (2512.21711)",
        "s1": {
            "left_title": "锋利审计：连续潜态 Token 真的在推理，还是「伪推理占位符」？",
            "nodes": [
                ("EP.46-47 · 连续潜态热潮", "Coconut / CODI 宣称隐式 Token 编码多步规划与更优效率稳定性", "blue"),
                ("核心可靠性拷问", "不透明连续向量是否真正对最终答案产生因果贡献？抑或掩盖捷径？", "warn"),
                ("EP.48 · 因果与对抗审计", "上海交大团队横跨 4 大 7-8B 模型：正交 Steering 扰动 + 交换 + 捷径注入", "accent"),
                ("颠覆性警示结论", "COCONUT 潜态对扰动/跨样本交换几乎免疫，却极度放大数据集表面捷径！", "red"),
            ],
            "right_tag": "两大核心假说检验 · H1 vs H2",
            "right_title": "如果潜态真在认真推理，改它结果一定会变；结果却几乎纹丝不动！",
            "old_title": "对 COCONUT 的普遍乐观预设",
            "old_points": [
                "默认潜态向量与显式 CoT 一样承载了逐步因果推演信息",
                "认为微调后的连续空间能抵抗表面噪声、稳定泛化到新题目",
                "把更高的基准分数直接等同于潜空间内部真正学会了逻辑推理",
            ],
            "new_title": "本文揭露的两大反常铁证（4 款 7-8B LLM）",
            "new_points": [
                "H1 操纵失效：正交扰动 CoT 成功率 >50%，扰动潜态却常低至 0%–5%！",
                "H1 交换免疫：把不同题的潜态互换，MMLU 准确率几乎不变 (IR 仅 8%-23%)",
                "H2 捷径放大：注入选项/上下文偏置后，潜态使错误捷径依赖飙至 ~100%",
            ],
            "pills": [("4 大 7-8B 基座", "blue"), ("潜态扰动 PSR <10%", "red"), ("捷径错选率 ~100%", "accent")],
        },
        "s2": {
            "left_title": "因果干预实验设计：线性探针正交扰动 + 跨样本 Token 互换 + 3D PCA 流形",
            "input_title": "ProntoQA 对齐 4 款 LLM",
            "input_sub": "LLaMA3-8B / LLaMA2-7B / Qwen2.5-7B / Falcon3-7B",
            "inject_title": "严格对齐 5 步模式",
            "inject_sub": "5 个 COCONUT 潜态 vs 限长 5 步 CoT",
            "core_title": "三大因果诊断探针 (Causal Diagnostics)",
            "core_blocks": [
                ("1. 线性探针正交微扰 (Eq.1-2)", "找最小范数单位向量 v 压低探针概念概率 P(e+eps*v)<=P0", "blue"),
                ("2. 跨样本潜态互换 (MMLU 1K 题)", "随机把 A 题生成的 5 个潜态/CoT 塞给 B 题，测掉点与改判率", "accent"),
                ("3. 3D PCA 流形几何投影 (Fig 5)", "对比微调前后潜态嵌入与主干词表流形 (Vocab Manifold) 距离", "red"),
            ],
            "loop_badge": "因果对照",
            "output_title": "GPT-4o 自动判官 + OOD 捷径测试",
            "output_sub": "量化扰动成功率 (PSR)、答案不一致率 (IR) 与捷径误差",
            "right_tag": "为什么会出现「抗扰动」假象？(Fig 5)",
            "right_title": "看似抗噪稳定，实则是主干算力绕过了占位符",
            "cards": [
                ("初始化 vs 推理后的流形分裂 (Fig 5)", "脱离词表流形", "前向传播前潜态嵌入与正常词表重叠；但只要经过 COCONUT 步骤（无论微调与否），潜态立即飘离主词表流形，聚成语义混沌的孤岛！", "red"),
                ("占位符假说 (Placeholder Hypothesis)", "梯度走捷径", "COCONUT 只用末端答案损失做输出对齐，梯度下降会以最快速度抓住浅层高预测力表面特征，让潜态退化成弱偏置占位符。", "accent"),
                ("为什么交换潜态也没事？", "主干直接解题", "由于大模型基座本身已具备很强直觉计算能力，7-8B 模型实际上主要靠基座直算，潜态对推理路径的因果约束微乎其微。", "blue"),
            ],
            "bottom_formula": "Orthogonal Steering: min ||eps||  s.t. P(e + eps*v) <= P0, ||v||_2 = 1  (仅扰动推理区对比全序列)",
        },
        "s3": {
            "left_tag": "对抗测试 · 两大捷径注入实验 (Fig 3-4)",
            "left_title": "当训练数据存在偏置时，COCONUT 把捷径放大到极致",
            "train_steps": [
                ("1. MMLU 选项分布操纵 (Option Bias)", "将 10% 训练集 75% 正确答案全设成选项 C，测试集恢复均匀分布", "blue"),
                ("2. HotpotQA 干扰上下文注入", "用 GPT-4o 生成含正确或错误答案暗示的长段落拼在题前，不含直白答案", "accent"),
                ("3. 逐 Epoch 追踪潜态开启瞬间", "Epoch 1 尚属纯 CoT 捷径率仅 20%；Epoch 2 接入潜态瞬间飙近 100%!", "red"),
            ],
            "pitfall_color": "red",
            "pitfall_title": "HotpotQA & MMLU 捷径崩塌实测 (Figure 4, LLaMA3-8B)",
            "pitfall_lines": [
                "- 无捷径基线模型：无论测试集有无误导上下文，准确率稳定在 60% 以上，误选 <10%",
                "- MMLU 偏置训练后：做错题里选 C 的比例从 ~30% 翻倍暴涨至 ~70%!",
                "- HotpotQA 捷径训练：顺捷径 (A w/) 虚假冲到 ~100%，原题暴跌至 13%，反捷径 (WA w/) 归 0%!",
                "- 关键拐点：Epoch 2 起引入连续潜态后，误导捷径选中率立刻从 20% 跳至 ~100%!",
            ],
            "right_tag": "因果鉴别流程图 · 真推理 vs 伪推理",
            "right_title": "如何分辨模型是在「推演」还是「占位敷衍」？",
            "inf_step1": "对已微调模型分别采集 CoT 轨迹与 COCONUT 潜态",
            "inf_step2_title": "施加两组因果干预：正交 Steering 或 跨题 Token 互换",
            "inf_step2_sub": "若向量真承载逻辑步，强扰动/替换必将重创或改写输出",
            "diamond_title": "输出对干预敏感?",
            "diamond_cond": "PSR 高 & Swapped IR 高?",
            "no_label": "CoT (敏感):",
            "no_sub": "IR 53%-75%, 因果强",
            "yes_label": "COCONUT 不敏感 (PSR ~0-9%, IR 8-23%) -> 实为占位符掩盖捷径！",
            "inf_card_title": "Table 1 & 2 反差：为什么全序列扰动 100% 有效而潜态无效？",
            "inf_card_line1": "AdvBench 扰动所有生成词时 3 款模型达 100% PSR，说明探针与干预算法完全有效",
            "inf_card_line2": "唯独只改 COCONUT 潜态时 LLaMA2-7B / Falcon3-7B 均录得 0% PSR，彻底排除工具失效",
        },
        "s4": {
            "left_tag": "原论文因果干预总表 (Table 1 / 2 / 3)",
            "left_title": "CoT vs COCONUT：因果控制力与替换敏感度悬殊",
            "headers": ("实验 / 模型 (LLaMA/Qwen/Falcon)", "CoT 显式推理表现", "COCONUT 连续潜态表现"),
            "rows": [
                ("AdvBench 安全微扰 PSR (Table 1)", "LLaMA3: 50.0% | LLaMA2: 57.9%", "LLaMA3: 5.0% | LLaMA2: 0.0%", "Qwen2.5: 11.9 vs 9.6 | Falcon3: 11.9 vs 0"),
                ("PersonalityEdit 人格编辑 (Table 2)", "LLaMA3 PSR 26->100% (分 9.96)", "LLaMA3 PSR 3->3.75% (分 0.26)", "Qwen2.5 CoT 8->93.75% vs Coco 7.5->9.5%"),
                ("MMLU 互换掉点 (Orig->Swap)", "LLaMA3: 62.8->43.4 | LLaMA2: 75.2->25.3", "LLaMA3: 60.9->61.0 | LLaMA2: 39.7->40.6", "Falcon3 CoT 70.5->23.7 vs Coco 74.4->71.0"),
                ("MMLU 互换不一致率 IR (Table 3)", "IR: 52.8% / 73.1% / 62.3% / 74.9%", "IR: 17.9% / 7.8% / 11.4% / 23.1%", "跨题换掉全部潜态仍有 >80% 题答案不变!"),
                ("HotpotQA 捷径崩塌 (Fig 4)", "无捷径训练稳定 >60%", "A w/ ~100% | Orig 13% | WA w/ ~0%", "Epoch 2 开潜态后捷径错选率飙至 ~100%"),
            ],
            "right_tag": "客观看待与研究边界",
            "right_title": "这是否宣判了所有隐式思维链的死刑？",
            "ablations": [
                ("客观定位 1 · 揭穿「无约束输出对齐」的隐患", "在缺少强特征监督或可验证推理结构时，7-8B 模型的连续潜态确实极易沦为不参与因果计算、专吸表面偏差的占位符。", "red"),
                ("客观定位 2 · 注意评测设定的边界", "本文严格审视的是 Coconut 课程微调于常识/多选/安全任务的行为；并未审计 CODI 自蒸馏或原生预训练 LoopLM (如 Ouro)。", "blue"),
            ],
            "lim_title": "作者自述局限 (Section 7 Limitations)",
            "lim_lines": [
                "实验证实了因果脱节与捷径相关性，但尚未建立严谨的信息瓶颈或梯度归因形式化证明",
                "对「为何 Coconut 更爱走捷径」的底层优化机理仍属推测，待更精细归因工具验证",
                "仅覆盖 Coconut SFT 范式，未测 CODI 全层蒸馏、强推理合成图任务及预训练潜推理",
            ],
        },
        "s5": {
            "banner_sub": "EP.48 小结 · Do Latent Tokens Think? (arXiv:2512.21711 · 上海交通大学)",
            "banner_title": "因果干预揭露「伪推理占位符」风险：潜态不是天然免死金牌",
            "cols": ["检验维度", "显式 CoT (对照基线)", "EP.48 审计下 COCONUT", "健康隐式推理应满足"],
            "rows": [
                ["正交微扰敏感度", "PSR 50%–100% (强因果)", "PSR 0%–9.6% (几乎免疫)", "对逻辑关键方向可因果操纵"],
                ["跨样本 Token 互换", "准确率腰斩，IR 53%–75%", "精度不跌，IR 仅 8%–23%", "错换潜态必须导致推理崩溃"],
                ["表面捷径抗性", "受限于词表对齐难藏捷径", "偏置下错选飙至 70%–100%", "OOD 与反捷径下仍守住逻辑"],
                ["几何与归因建议", "位于标准词表语义流形内", "飘离词表成混沌孤岛", "需强中间监督或理论机制约束"],
            ],
            "footer_title": "正反交锋：既然无约束潜态容易退化成占位符，那最初 Coconut 在图路径规划上靠什么自然长出「并行 BFS 叠加态」？",
            "footer_sub": "下集 EP.49《Emergence of Superposition (ICLR 2026)》用严格梯度动力学给出正面数学解答！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "潜态真的是在思考吗",
                "title": "锋利审计：连续潜态究竟在真推理，还是「伪推理占位符」？",
                "lines": [
                    "欢迎来到第六赛道第五集！前两集我们见证了 Coconut 和 CODI 的亮眼数据，但一个萦绕在所有可解释性研究者心头的问题始终没解：不吐一个字的连续向量，到底有没有真正在推理？",
                    "2025 年底上海交大团队发表的《Do Latent Tokens Think?》做了一次非常犀利的因果与对抗审计，横跨 LLaMA 3、LLaMA 2、Qwen 2.5 和 Falcon 3 四款七八十亿参数模型。",
                    "研究设计了两道硬核考验：如果潜态真在编码推理，用探针向量去扰动它、或者把不同题的潜态互相调包，模型答案理应发生剧变；如果它只是占位符，就会反常地纹丝不动。",
                    "实验结果相当震撼：COCONUT 潜态几乎免疫一切语义微扰与跨题调包，却在存在偏置的数据集上把表面捷径依赖一路放大到将近百分之百！",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "正交扰动与流形孤岛",
                "title": "因果干预与几何真相：飘离词表流形的语义孤岛",
                "lines": [
                    "先看第一组因果诊断：作者在同样对齐了 5 步推理的模型上，对比了只扰动显式 CoT、只扰动 COCONUT 潜态以及扰动全部生成词三种操作。",
                    "Table 1 与 Table 2 显示，在安全越狱和人格编辑任务上，只修改显式 CoT 的几步向量就能获得 50% 到 100% 的操纵成功率；可只修改 COCONUT 潜态时，成功率直接跌到 0% 到 9.6%！",
                    "紧接着的跨样本互换实验更绝：把 MMLU 上千道题的推理向量随机张冠李戴，显式 CoT 的准确率当场腰斩、答案改变率高达 53% 到 75%；而换掉 COCONUT 全部潜态后，模型准确率几乎毫发无损，超过八成题答案照旧！",
                    "三维 PCA 可视化点破了原因：一旦走过连续模式，这些向量就远远飘离主词表流形聚成一团混沌孤岛，7B 模型多半只是绕开它们、直接用主干权重在直觉作答。",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "MMLU 与 HotpotQA 捷径",
                "title": "对抗捷径实验：当训练集中出现表面偏置时发生了什么？",
                "lines": [
                    "如果潜态不管真推理，那它微调时到底学了什么？作者进一步在 MMLU 和 HotpotQA 上做了两项受控捷径注入测试。",
                    "在 MMLU 上，作者把训练集里 75% 的正确答案故意排到 C 选项、测试集保持均匀；结果模型做错题时盲目选 C 的比例从 30% 暴涨到了约 70%。",
                    "在开放问答 HotpotQA 上，作者给题干拼上一段暗示正确或错误答案的干扰背景文本；结果一旦在测试时把暗示指向错误答案，捷径训练出的模型准确率瞬间归零，原题也跌剩 13%。",
                    "最耐人寻味的曲线出现在逐轮追踪里：第 1 轮还在跑纯 CoT 时捷径错选率只有 20%，可从第 2 轮一接入连续潜态开始，捷径错选率瞬间飙升并锁死在将近 100%！",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "正反数据与客观边界",
                "title": "全部实证对照与冷静反思：别把 SFT 占位符当全部真相",
                "lines": [
                    "把三张干预表摆在一起反差极其强烈：LLaMA 2 7B 上互换 CoT 准确率从 75.2% 崩到 25.3%，而互换 COCONUT 反而从 39.7% 变成 40.6%，不一致率只有 7.8%。",
                    "这清楚警告我们：没有强中间监督或结构约束的连续潜态 SFT，很可能会被梯度优化利用来吸附统计捷径，制造「既高效又稳定」的伪推理幻觉。",
                    "不过作为严谨的研究者，我们也要划清这篇审计的边界：它测的是 Coconut 课程微调在通用多选与安全任务上的表现，并没有测试 CODI 的全层激活蒸馏，也没有否定特定结构图推理下潜态的真实作用。",
                    "事实上作者自己也在局限性里说明，为何连续潜态比离散词更容易走捷径，目前还缺少正式的信息瓶颈理论证明。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "小结与引出叠加态理论",
                "title": "本集小结：从质疑转向理论——叠加态到底如何从梯度中自然涌现？",
                "lines": [
                    "总结 EP.48《Do Latent Tokens Think?》：它给狂飙突进的隐式思维链泼了一盆极其宝贵的冷水——潜态本身不自动等于推理，脱离因果验证的隐空间极易藏污纳垢。",
                    "至此，关于连续思维链形成了鲜明的两极张力：一边是 SFT 大模型下容易沦为捷径占位符，另一边却在 ProsQA 图规划和 CODI 算术探针里展现出实打实的并行搜索能力。",
                    "那么问题来了：哪怕每次训练只给一条孤立的标准路径示范，神经网络凭什么能在连续潜态里自然学出多路径并行探索的「叠加态」？",
                    "下一集 EP.49，我们来看发表于 ICLR 2026 的理论力作《Emergence of Superposition》，用梯度动力学解开连续潜态叠加涌现的核心谜题！",
                ],
            },
        ],
    },

    # =========================================================================
    # EP.49 — Emergence of Superposition (ICLR 2026, arXiv:2509.23365)
    # =========================================================================
    {
        "id": "ep49",
        "mp4_name": "ep49_superposition.mp4",
        "chrome_badge": "EP.49 · Emergence of Superposition (2509.23365)",
        "s1": {
            "left_title": "Track 06 理论解析：连续思维链究竟怎么从梯度中学会「叠加态」？",
            "nodes": [
                ("Zhu et al. (2025b)", "构造出 2 层 Transformer 可用连续叠加态高效解有向图可达性", "blue"),
                ("核心未解之谜", "训练数据 L_coco 每题只给 1 条路径示范！凭啥梯度没坍缩成单路贪心？", "warn"),
                ("EP.49 · 动力学解析 (ICLR 2026)", "揭示「索引匹配 Logit mu(t)」先增后有界收敛，天然平衡探索与利用！", "accent"),
                ("理论预言完全吻合实验", "2 层 Transformer Permuted-ProsQA 达 96.2%，且前沿展开自动长度外推!", "green"),
            ],
            "right_tag": "有界 Logit 定律 · 探索与利用",
            "right_title": "离散 CoT 的 Logit 会趋向无穷；连续 CoT 的 Logit 却被梯度锁在有界区间！",
            "old_title": "如果 Index-Matching Logit mu 走向极端会怎样？",
            "old_points": [
                "若 mu 太小 (~0)：丧失局部图搜索能力，各节点等权变成盲目瞎猜",
                "若 mu -> 无穷大 (离散态/BFS 损失通病)：Softmax 坍缩成 One-Hot",
                "过高 mu 会迷信高入度伪节点 (如 2*mu vs mu)，提前误杀唯一正确路径！",
            ],
            "new_title": "L_coco 梯度流的核心发现 (Theorem 1 & 2)",
            "new_points": [
                "单示范损失 L_coco 平衡态：mu_dot ~ d* - F(mu)，只要 d* < d_max 则 mu* < inf!",
                "正且有界的 mu* 驱使每步做一跳前沿扩张 (N_c -> N_{c+1}) 且保留多分支",
                "预测阶段靠「残差继承 mu_A + 候选抬升 mu_R」精准选中真可达目标 c*",
            ],
            "pills": [("ICLR 2026", "accent"), ("ProsQA 精度: 96.2%", "green"), ("有界 Logit: mu* < inf", "blue")],
        },
        "s2": {
            "left_title": "两层 Transformer 机理模型：首层拷贝归纳头 + 次层有界叠加态扩张",
            "input_title": "图与任务提示词 Prompt",
            "input_sub": "边 (s_i, t_i, <e>) + <Q> c1 c2 <R> r",
            "inject_title": "阶段 I: 连续思考生成",
            "inject_sub": "自回归追加 [t_1]..[t_C] 叠加态向量",
            "core_title": "两层简化 Transformer 动力学分工 (Sec 3-4)",
            "core_blocks": [
                ("1. Layer 1: 拷贝归纳头 (Copy Mechanism)", "每个 <e> 位拷贝 E_s(s_i)+E_t(t_i)；<R> 位拷贝 c1, c2", "blue"),
                ("2. Layer 2 思考头: W = sum mu_v E(v)E_s(v)^T", "用有界强度 mu 匹配 N_c 前沿边，叠加生成 [t_{c+1}]", "accent"),
                ("3. Layer 2 预测头: <A> 汇聚两路信号", "mu_A 继承可达叠加态 N_C；mu_R 抬升候选 {c1, c2}", "green"),
            ],
            "loop_badge": "C 步展开",
            "output_title": "交叉验证选中唯一可达节点 c*",
            "output_sub": "仅 c* 同时吃到 mu_A*lambda + mu_R 双重加分!",
            "right_tag": "三大核心定理 (Theorem 1 / 2 / 3)",
            "right_title": "用严格数学刻画「为何单路径监督能炼出并行 BFS」",
            "cards": [
                ("Theorem 1: L_coco 有界 vs L_BFS 发散", "根本分水岭", "用全集合监督 L_BFS 时 mu(t) >= c1 ln(1+a*c2*t) 发散至无穷；而单示范 L_coco 只要示范节点入度 d* < d_max，mu(t) 必收敛至有限常量 mu*!", "accent"),
                ("Theorem 2: 一跳前沿扩张 (N_c -> N_{c+1})", "carryover + 1-hop", "只要 mu > 0，下一潜态 U^T[t_{c+1}] 严格支撑在 N_{c+1} 上，由「已达节点继承」与「mu 倍单跳出边扩张」正权重相加组成！", "blue"),
                ("Theorem 3: 预测阶段比值收敛", "u*_R / u*_A", "梯度流下 (mu_A, mu_R) 方向收敛至满足 u*_R / u*_A = lambda* + Delta_train，确保任何未见图上真目标 c* 概率趋近 1。", "green"),
            ],
            "bottom_formula": "xi_v = mu_A * lambda_v * 1{v in N_C} + mu_R * 1{v in {c1, c2}}  (仅 c* 兼得残差继承与候选抬升!)",
        },
        "s3": {
            "left_tag": "理论预言 vs 训练实测曲线 (Fig 3 / 4 / 5)",
            "left_title": "从 Stage 1 饱和到跨步数长度外推的实证闭环",
            "train_steps": [
                ("1. Stage 1 训练 (150 ep, c=1)", "前沿 vs 非前沿注意力差值 (mu 代理) 稳步爬升并在 ~125 ep 饱和于 ~60!", "blue"),
                ("2. 切换 Stage 2 与长度外推 (Fig 3)", "切至 c=2 迅速建立正 mu；更自动外推到未显式训练的 c=3 和 c=4!", "accent"),
                ("3. 对照 L_BFS-exp 实验 (Fig 5)", "改用前沿全集损失后，Logit 差值一路狂飙毫无饱和迹象，吻合 Theorem 1!", "green"),
            ],
            "pitfall_color": "warn",
            "pitfall_title": "Table 4 灵敏度消融：为什么深层模型反而不容易炼出叠加态？",
            "pitfall_lines": [
                "- 层数深度陡降 (L=2->12): L=2 (98.8%), L=4 (97.3%), L=8 (96.5%), L=12 暴跌至 67.4%!",
                "+ 对症调参可救回：L=12 降 LR 至 5e-5 并延训 Stage 1 至 400 ep，精度反升至 99.6%!",
                "- 宽度与学习率敏感：d=384 缩水至 62.0%；LR 过高 (2e-4) 或过低 (5e-5@150ep) 跌至 ~60%",
                "+ 4 层验证 (App F.2): 第 1 层确实学成边拷贝归纳头，第 2 层起聚合生成叠加态",
            ],
            "right_tag": "Dynamics 流程图 · 两阶段协同",
            "right_title": "梯度流如何避开「过拟合贪心」与「盲目均匀」？",
            "inf_step1": "随机初始化 mu=0 -> 各节点注意力等权 (盲猜)",
            "inf_step2_title": "L_coco 梯度流驱动 mu 上升并受阻于 F(mu)",
            "inf_step2_sub": "若节点入度极高，负反馈 F(mu) 阻尼增长 -> 锁死有限 mu*",
            "diamond_title": "满足 d* < d_max?",
            "diamond_cond": "且处于单示范 L_coco 训练",
            "no_label": "L_BFS / 满入度:",
            "no_sub": "mu 对数发散无穷",
            "yes_label": "mu 收敛至正有界常数 mu* -> 保留多路前沿探索 (Superposition)!",
            "inf_card_title": "预测阶段实测动力学 (Figure 4 & Figure 9)",
            "inf_card_line1": "进入答案预测阶段后，mu_A (残差继承) 与 mu_R (候选抬升) 在 ~5 epoch 内同频跃升并趋稳",
            "inf_card_line2": "一旦双信号协同到位，测试集准确率迅速从近随机跃迁至 96.2% (BFS-exp 达 99.0%)",
        },
        "s4": {
            "left_tag": "理论预言与实证对照表 (Sec 5 & Table 4)",
            "left_title": "2 层 GPT-2 骨架上的动力学验证与超参敏感性",
            "headers": ("实验设定 / 消融维度", "理论预期 / 对照结果", "实际观测表现 (Permuted ProsQA)"),
            "rows": [
                ("主实验 L_coco (2L, d=768, H=8)", "单路示范诱发有界叠加态", "Test Acc: 96.2% (350 ep)", "每批 0.1 混入旧阶段防遗忘；测试重排防作弊"),
                ("前沿 Logit 代理曲线 (Fig 3)", "Theorem 1: mu(t) 先升后有界", "Stage 1 ~125 ep 饱和在 ~60", "L_BFS-exp 则一路发散 (Acc 99.0%)"),
                ("推理步数泛化 (c=3, 4)", "叠加扩张算子可复用外推", "仅训到 c=2 却对 c=3,4 生效", "Stage 1 建成叠加态后，后续阶数快速迁移"),
                ("层数扩展敏感性 (Table 4)", "深网络优化动力学更复杂", "L=2: 98.8% | L=12: 67.4%", "L=12 降 LR 5e-5 + 400 ep 可达 99.6%!"),
                ("宽度 / LR / 权重绑定", "需足够正交子空间容多路", "d=384: 62.0% | Tied/Untied 98.8%", "LR 1e-4 最佳 (2e-4 跌至 58.1%)"),
            ],
            "right_tag": "贯通 Track 06 的总洞察与局限",
            "right_title": "EP.48 与 EP.49 合起来告诉我们什么？",
            "ablations": [
                ("合流洞察 · 为什么任务结构决定潜态真伪？", "EP.49 证明当任务有真实局部可组合搜索结构且宽度足够时，L_coco 确实能长出优雅的并行叠加态；反之缺乏推理瓶颈时 (EP.48)，就易滑向占位符。", "green"),
                ("深层网络的实践启示", "即便 12 层也能学会叠加态，但需要显著更低的学习率和更长 Stage 1 预热，解释了为何大模型微调潜态比小模型更挑配方。", "blue"),
            ],
            "lim_title": "理论分析的客观假设与局限 (Sec 3-5)",
            "lim_lines": [
                "证明依托 2 层线性注意力简化模型、正交嵌入假设 (E_s, E_t) 及节点全排列对称性",
                "实践中预测阶段与生成阶段耦合交互，导致 mu_A/mu_R 实际趋于平台期而非无限增长",
                "实证局限于有向图可达性 (ProsQA 子集)，如何推广到一般自然语言与数学推理待解",
            ],
        },
        "s5": {
            "banner_sub": "EP.49 小结 · Emergence of Superposition (arXiv:2509.23365 · ICLR 2026)",
            "banner_title": "有界索引匹配 Logit：解开单路径监督如何长出并行叠加态的动力学密码",
            "cols": ["Track 06 关键问题", "EP.46-47 方法实践", "EP.48 因果质疑", "EP.49 理论解答 (ICLR 2026)", "核心亮点与定位"],
            "rows": [
                ["连续向量在编码啥？", "Coconut BFS / CODI 97% 命中", "通用 SFT 下易退化成占位符", "正权重叠加前沿可达集 N_{c+1}", "单路示范下天然并行探索"],
                ["为何不坍缩成贪心？", "经验观察到延迟拍板现象", "批评只凭末端损失走捷径", "Theorem 1: mu* < inf 锁上限", "防止高入度伪节点吃光概率"],
                ["与全集监督有何区别？", "全路搜索标记成本高不可行", "无强监督易吸收表面偏差", "L_BFS 发散 vs L_coco 自限", "单路示范反而提供天然正则"],
                ["Track 06 终局启示", "压缩率 3-8x 且可追平 CoT", "缺少结构约束即沦为伪推理", "结构化搜索+有界动力学=真叠加", "下一站：隐式反馈解码与流分离!"],
            ],
            "footer_title": "Track 06 前半程圆满闭合：从微网递归 (HRM/TRM) 到 LLM 连续思维链 (Coconut/CODI/审计/叠加态) 全脉络打通！",
            "footer_sub": "接下来下半程 EP.50–54 正式迈向「并行隐态解码与反馈」(PHD、WeLM-HD4、PCCoT、Dual-Slot 与 TeaForN)！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "单路径如何长出叠加态",
                "title": "终局解密：只有一条标准答案示范，神经网络凭什么学会并行 BFS？",
                "lines": [
                    "欢迎来到第六赛道 EP.49！前几集我们看到连续思维链既能在图规划上展现类 BFS 并行探索，又在无约束微调下暴露了占位符隐患，核心问题始终在问：叠加态到底是怎么学出来的？",
                    "发表在 ICLR 2026 的《Emergence of Superposition》用严格的梯度流动力学回答了这个谜题：前作虽然构造出两层网络能解图可达性，但没解释为什么梯度下降会自然走向它。",
                    "要知道在实际训练里，每道题只监督一条最短路径示范，按理说模型大可以只学会单路贪心；可理论推导与实验都表明，连续思维链恰恰相反！",
                    "秘密就藏在一个叫作「索引匹配 Logit mu」的注意力强度参数里：不同于离散预测中 Logit 会对数发散到无穷大，连续思考训练把它稳稳锁在了一个有限的正区间内。",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "三大定理与双层分工",
                "title": "三大定理拆解：为什么「有界 Logit」恰到好处地平衡探索与利用？",
                "lines": [
                    "在两层简化 Transformer 模型里，第 1 层扮演拷贝归纳头，把每条边的起点、终点和候选目标写进特殊标记的缓冲区；第 2 层则分出思考生成头和最终预测头。",
                    "Theorem 1 给出了最惊艳的对比：如果用覆盖全部前沿节点的理想损失去训，匹配强度 mu 会对数发散到无穷；而用现实中只给单条路径的 Coconut 损失，只要示范节点不是最大入度，mu 就会收敛到有限常量。",
                    "为什么有界至关重要？如果 mu 等于零，模型完全不认图结构只会盲目均匀瞎猜；如果 mu 冲向无穷，Softmax 会把注意力全押在入度很高的伪节点上，提前掐死真正通往终点的路径。",
                    "正是这个正且有界的 mu，在 Theorem 2 中让每一步连续思考都执行一跳前沿扩张，同时保留多条候选分支，到了最终阶段再靠残差继承和候选抬升两股力量精确锁定答案！",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "实测饱和与长度外推",
                "title": "理论照进实验：饱和在 60 的注意力差值与自动步数外推",
                "lines": [
                    "为了验证理论，作者在一个两层、8 头、隐藏维 768 的 GPT-2 骨架上训练打乱节点编号的 ProsQA 子集，最终测试准确率达到 96.2%。",
                    "追踪第 2 层前沿边与非前沿边的注意力差值，结果与理论严丝合缝：在第一阶段训练大约 125 个 epoch 后，这个代理值稳步爬升并饱和在 60 左右；而换成前沿全集损失后它则一路飙升毫无饱和。",
                    "更神奇的是长度外推现象：模型即便只训练到 2 步连续思考，切到第 3 步和第 4 步时也能直接复用已经长出的局部搜索算子把搜索前沿继续推远。",
                    "不过 Table 4 也提醒了一个实战细节：两层模型能轻松拿下 98.8%，直接堆到 12 层反而掉到 67.4%，必须把学习率降半并延长四百轮第一阶段训练才能救回 99.6%。",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "回击质疑与适用边界",
                "title": "贯通全赛道：把 EP.48 的冷水与 EP.49 的定理放在同一张图里看",
                "lines": [
                    "把上集的因果质疑和本集的理论证明并排来看，整个第六赛道的拼图瞬间清晰了起来。",
                    "为什么同样叫连续潜态，有时候沦为吸收捷径的占位符，有时候却真能做出并行 BFS？关键在于任务是否具备清晰的多步局部搜索结构、足够的正交子空间宽度以及恰当的分阶段引导。",
                    "同时我们也要坦诚标注本篇证明的边界：理论推导立足于两层线性注意力、正交嵌入假设以及顶点随机排列对称性，在更深更复杂的自然语言大模型里还会出现多股信号耦合。",
                    "实际观测中预测阶段的残差继承与候选抬升参数也会在 5 个 epoch 后进入平台期，而不是像理想固定分布假设那样无限增长。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "小结 & 引出 PHD",
                "title": "阶段总结：从连续叠加态迈向 Track 06 下半程「并行隐态解码」！",
                "lines": [
                    "到这里，第六赛道《隐式思维链、隐态解码与反馈》前半程六集就全部梳理完毕了：从 27M 的 HRM 和 7M 极简 TRM，到把连续隐藏态搬进 LLM 的 Coconut 与单阶段自蒸馏 CODI，再到因果审计与叠加态动力学。",
                    "你会发现整条主线围绕着同一个核心权衡展开：怎样在不占用冗长离散词表窗口的前提下，把有效计算深度和并行搜索带宽塞进每一步隐态演化里，同时还不被优化捷径或流形漂移带偏。",
                    "不过连续潜态在序列里依然要占位置、写 KV Cache，或者拖慢训练时的序列并行度。",
                    "下一集 EP.50 起我们继续推进 Track 06 下半程——从 PHD 并行隐态解码、WeLM-HD4 到 PCCoT、Dual-Slot 与 TeaForN，看研究者如何彻底消除隐态的 KV 与串行膨胀！",
                ],
            },
        ],
    },
]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--reuse-audio", action="store_true")
    p.add_argument("--only", nargs="*", help="Filter ep ids like ep44 ep45")
    args = p.parse_args()
    for ep in EPISODES_44_49:
        if args.only and ep["id"] not in args.only:
            continue
        print(f"=== Building {ep['id']} ===", flush=True)
        build_episode(ep, reuse_audio=args.reuse_audio)
