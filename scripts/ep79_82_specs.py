#!/usr/bin/env python3
"""
Track t9 (EP.79 - EP.82): 09 工业发布与核心技术博客
- EP.79: Introducing Inkling 2 Mini & Varloop (Thinking Machines Lab, Zotero TTBBD2KR)
- EP.80: Interpreting Inkling 2 Mini (Goodfire Research, Zotero BRKULNAX)
- EP.81: GLM-5.4: Toward Generalized Coding with Our First Loop Transformer (Z.ai, Zotero I9TQXZSR)
- EP.82: 《Attention Residuals 回忆录》(苏剑林 / 科学空间, Zotero 92QUICNU)

Run directly (outside automated validation) only if building media; do not call build_episode() during spec validation.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_video_engine import build_episode

EPISODES_79_82 = [
    {
        "id": "ep79",
        "mp4_name": "ep79_inkling2_mini.mp4",
        "chrome_badge": "EP.79 · Inkling 2 Mini & Varloop (TML)",
        "s1": {
            "left_title": "从实验室走向消费级桌面：开源 Looped MoE 的端侧破壁时刻",
            "nodes": [
                ("Ouro / SMELT (2025-26.09)", "验证 7.7T 原生 Loop 与三重对齐 MoE 算力净收益", "blue"),
                ("Inkling 2 Small (2026.11)", "48L 594B-A17B：SWA 4:1 + ShortConv + Block AttnRes", "blue"),
                ("Inkling 2 Mini (2026.11.20)", "26.4B 总参 / 20GB 塞进 32GB Mac，Apache 2.0 开源！", "accent"),
                ("Varloop 研究检查点", "TML-d24-varloop-research：1~5 轮弹性深度的公开对照组", "green"),
            ],
            "right_tag": "工业级开放权重标杆 · Thinking Machines Lab",
            "right_title": "端侧 20GB 多模态 Agent：1M 上下文 + 可调循环实验体",
            "old_title": "早先端侧开源模型与非循环基线的两难",
            "old_points": [
                "常规 26B 级非循环 MoE 逻辑深度受限，长程 Agent 易失稳",
                "想靠扩层追平长轨迹损失，非循环基线需多花 +140% 推理算力",
                "业界长期缺少支持 vLLM / MLX 本地实测的原生 Looped MoE",
            ],
            "new_title": "Inkling 2 Mini 核心工程配方 (2026-11-20)",
            "new_points": [
                "24 物理层三明治：6 Prelude + 中间 12 层 ×3 + 6 Coda = 48 逻辑层",
                "NVFP4 主体 + 末 4 层 MXFP8 压至 ~20GB，32GB MacBook Pro 可跑",
                "同步开源 Varloop (1..5 轮)，供社区直测深度与 CoT 权衡",
            ],
            "pills": [("总参: 26.4B / ~20GB", "blue"), ("激活: 3.4B -> 5.4B", "accent"), ("上下文: 1M", "green")],
        },
        "s2": {
            "left_title": "Inkling 2 Mini 内部结构：6 + 12×3 + 6 + Block AttnRes",
            "input_title": "多模态输入 (Text + Image)",
            "input_sub": "1M 上下文 · MRCR 256K-512K",
            "inject_title": "Block AttnRes + 门控",
            "inject_sub": "跨块聚合历史层与前轮输出",
            "core_title": "Recurrent Core：中间 12 层 (Layers 6-17) 循环 3 次",
            "core_blocks": [
                ("1. MoE 稀疏路由层 (常规激活 3.4B)", "每 Token 单轮激活 3.4B，计入 3 轮循环权重激活 5.4B", "blue"),
                ("2. 深度循环精炼 (12 层 × 3 轮 = 36 层步)", "Block AttnRes 跨轮读取早期表征，替代纯逐层累加", "accent"),
                ("3. 混合 4-bit 量化 (NVFP4 + MXFP8)", "主体专家用 NVFP4 前向，最后 4 层保留 MXFP8 稳精度", "green"),
            ],
            "loop_badge": "Core × 3",
            "output_title": "Coda 6 层 + LM Head",
            "output_sub": "等效 48 逻辑层 (6 + 36 + 6)，支持本地 vLLM / MLX",
            "right_tag": "三大口径 & Varloop 对照设计",
            "right_title": "算清激活口径、量化保底与动态变体",
            "cards": [
                ("必须区分的三种参数口径", "26.4B / 3.4B / 5.4B", "物理总参 26.4B；单次前向常规激活 3.4B；计入中间 12/24 层循环 3 次后，每 token 加权激活量为 5.4B。", "accent"),
                ("端到端 4-bit + 末四层保底", "NVFP4 + MXFP8", "沿袭 TML End-to-End 4-Bit 路线（前向 NVFP4/反向 MXFP8），末尾 4 层专家保留 MXFP8 守住输出分布。", "blue"),
                ("Varloop：1~5 轮可变循环", "TML-d24-varloop", "同期发布的 24 层研究变体，训练覆盖 1~5 轮，支持推理期动态调节循环步数观察长程表现。", "green"),
            ],
            "bottom_formula": "等效计算深度：6 (Prelude) + 12 x 3 (Core) + 6 (Coda) = 48 逻辑层应用（仅存 24 层权重）",
        },
        "s3": {
            "left_tag": "训推算力账本 & 社区口径校准",
            "left_title": "官方对比的「7.5% vs 140%」到底在对齐什么？",
            "train_steps": [
                ("1. 训推算力分叉 (vs 非循环基线)", "非循环基线训练算力少花 7.5%，但 512k 轨迹需多花 +140% 推理算力才追平损失", "blue"),
                ("2. 缩放律预测的等价训练成本", "官方更新文章指出：按非循环缩放律推算，追平其损失效率需 >1.5x 训练算力", "accent"),
                ("3. FLA 社区口径纠偏 (11-21/22)", "「同轨迹损失省推理算力」不等同于「同任务通过率下显式 CoT 更短」", "green"),
            ],
            "pitfall_color": "warn",
            "pitfall_title": "社区实测与部署一线注意点 (FLA & 本地生态)",
            "pitfall_lines": [
                "- 口径陷阱：切勿把 3.4B 常规激活与 5.4B 循环加权激活混为一谈",
                "- 风格与评测：实测呈 Codemaxxed（代码/Agent 强，语气偏硬），Varloop 需看真实 harness",
                "- Per-Loop Query 解耦：Hayou 11-22 仅微调 AttnRes query (+0.0005% 参) 略提无 CoT GSM8K",
                "=> 小探针尚不能外推至完整预训练/RL，评估 Loop 必须同时看 pass 率与总生成 token",
            ],
            "right_tag": "本地部署与推理决策树",
            "right_title": "32GB 端侧设备如何用好 Mini 与 Varloop？",
            "inf_step1": "加载 ~20GB Apache 2.0 权重 (vLLM / mlx-lm / llama.cpp)",
            "inf_step2_title": "执行 Prelude(6) -> Core(12) x R 轮 -> Coda(6)",
            "inf_step2_sub": "Mini 固定 R=3 (48 逻辑层) | Varloop 可切换 R=1..5",
            "diamond_title": "部署目标与瓶颈？",
            "diamond_cond": "Production vs Varloop Probe?",
            "no_label": "研究探针 Varloop:",
            "no_sub": "测 R=1..5 深度与 CoT 权衡",
            "yes_label": "本地编码/Agent 选 Mini (R=3)：32GB Mac 跑通 1M 长文多模态任务！",
            "inf_card_title": "端侧为何吃香？Memory-Bound 下的计算复用",
            "inf_card_line1": "26.4B 权重靠 NVFP4+MXFP8 压进 ~20GB，单卡/Mac 无需多机切分即可装下",
            "inf_card_line2": "把节省下来的权重内存预算换成 48 层推理深度，精准命中本地开发者工作流",
        },
        "s4": {
            "left_tag": "原文披露规格与算力对比账本",
            "left_title": "Inkling 2 Mini 核心参数、算力对比与家族对照",
            "headers": ("评估维度 / 型号", "非循环对照 / 常规基线", "Inkling 2 Mini / Varloop 实测"),
            "rows": [
                ("参数与逻辑深度", "24 物理层 -> 24 逻辑层", "24 物理层 -> 48 逻辑层 (6+12x3+6)", "权重体积零翻倍，逻辑深度翻倍"),
                ("激活参数口径", "单次激活 = 每 token 激活", "3.4B 常规 / 5.4B 循环加权激活", "总参 26.4B，评估时需分清两种口径"),
                ("训练 vs 推理算力", "训练算力少 7.5% (512k 轨迹)", "追平损失非循环需 +140% 推理算力", "官方估非循环缩放律需 >1.5x 训练算力"),
                ("精度与本地内存", "BF16 需 >50GB，难入 32GB Mac", "NVFP4 + 末4层 MXFP8 仅 ~20GB", "32GB MacBook Pro 支持 vLLM/MLX"),
                ("Varloop 弹性深度", "固定深度架构无法步数调节", "TML-d24-varloop 训练覆盖 1..5 轮", "用于研究深度、CoT 与耗时权衡"),
            ],
            "right_tag": "社区锐评 & 口径警戒线",
            "right_title": "开源破壁之外的三项冷静提示",
            "ablations": [
                ("提示 1 · 损失对齐 != CoT 更短", "验证集轨迹 loss 相等时推理算力更省，并不自动证明在相同最终任务通过率下模型吐出的显式 CoT 更少。", "warn"),
                ("提示 2 · Query 共享微调探测", "Hayou 解耦每次循环的 AttnRes query 仅在无 CoT GSM8K 微调有效，能否迁移到全量预训练与 RL 仍待检验。", "blue"),
            ],
            "lim_title": "客观边界与工程取舍 (Limitations)",
            "lim_lines": [
                "26.4B 物理总参决定了闭卷百科知识广度仍受制于模型参数容量上限",
                "循环 3 轮会直接拉长单 token 串行关键路径，大并发吞吐仍需引擎协同",
                "Codemaxxed 偏科倾向：强于编码与工具调用，日常闲聊语气偏冷硬",
            ],
        },
        "s5": {
            "banner_sub": "EP.79 小结 · Introducing Inkling 2 Mini & Varloop (Thinking Machines Lab)",
            "banner_title": "把 Looped MoE 装进 32GB Mac：26.4B 端侧 Agent 标杆与算力口径标尺",
            "cols": ["对比维度", "常规 26B 非循环 MoE", "Ouro 1.4B/2.6B (EP.05)", "EP.79 Inkling 2 Mini"],
            "rows": [
                ["拓扑与深度", "24 物理层直接前向", "24/48 层整栈循环 T=4", "6 Prelude + 12x3 Core + 6 Coda"],
                ["参数与部署体积", "全量 FP16/BF16 >50GB", "1.4B/2.6B 稠密 (2-4B 级)", "26.4B/3.4B(5.4B) · ~20GB NVFP4"],
                ["残差与可变变体", "标准 Pre-Norm 累加", "Entropy 早退门控", "Block AttnRes + Varloop (1..5 轮)"],
                ["核心工业价值", "难兼顾长程深度与端侧内存", "确立原生 LoopLM 预训练范式", "首个 32GB 本地可跑 1M 多模态 Looped MoE"],
            ],
            "footer_title": "模型权重和 6+12x3+6 结构都已经摆在桌面上了——可它内部三轮循环到底是怎么协作的？",
            "footer_sub": "下集 EP.80 带你直击 Goodfire 第一时间发布的内部机制解剖《Interpreting Inkling 2 Mini》！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "端侧 20GB 破壁发布",
                "title": "Inkling 2 Mini 开源：把 48 逻辑层 Looped MoE 塞进 32GB MacBook！",
                "lines": [
                    "欢迎来到第九赛道《工业发布与核心技术博客》的第一集！2026 年 11 月 20 日，Thinking Machines Lab 正式开源了 Inkling 2 Mini 与可变循环研究模型 Varloop。",
                    "这是业界第一次把具备 1M 上下文的多模态 Looped MoE 压进约 20GB 内存，让一台 32GB 内存的 MacBook Pro 就能用 vLLM 或 MLX 直接本地跑通。",
                    "它用 24 个物理层，通过让中间 12 层循环执行 3 遍，在不扩大权重体积的前提下展开出 48 个逻辑计算层。",
                    "同时官方还放出了支持 1 到 5 轮可变循环的研究检查点 Varloop，让我们终于有机会在真实开源权重上检验循环深度的算力账本！",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "6+12x3+6 与三大口径",
                "title": "架构拆解：三明治拓扑 + Block AttnRes，先分清 26.4B / 3.4B / 5.4B 三种口径",
                "lines": [
                    "先看清楚 Inkling 2 Mini 的内部骨架：6 层 Prelude 负责编码输入，中间 12 层 MoE 核心连续循环 3 轮，最后 6 层 Coda 负责输出解码，并用 Block AttnRes 跨块聚合历史表征。",
                    "在参数量上，社区特别提醒一定要分清三个数字：模型总参数是 26.4B，单次前向的常规激活参数是 3.4B，而把中间 12 层循环 3 次全算进去后，每 token 的加权激活参数是 5.4B。",
                    "为了压进 20GB 本地内存，它继承了 Thinking Machines 端到端 4-bit 训练配方：主体专家用 NVFP4 精度，最后 4 层保留 MXFP8 守住输出分布精度。",
                    "而同期发布的 Varloop 研究模型则在训练时覆盖 1 到 5 轮循环，方便研究者直接在推理期切换步数，观察计算深度和思维链长度的权衡关系。",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "7.5% vs 140% 算力账",
                "title": "训练少花 7.5% 却多耗 140% 推理？读懂公式与 FLA 社区口径纠偏",
                "lines": [
                    "官方博客里有一组非常刷屏的对比：和非循环基线相比，非循环模型训练算力确实少花了 7.5%，但在 512k Agent 轨迹上需要多花 140% 的推理算力才能追平验证损失。",
                    "更新后的官方缩放律进一步估算，非循环基线要想在损失效率上追平循环版本，需要付出超过 1.5 倍的训练算力。",
                    "不过 FLA 社区也第一时间给出了非常清醒的口径校准：验证集上的轨迹损失相等，并不自动等价于在相同任务通过率下模型生成的显式思维链更短。",
                    "此外像 Soufiane Hayou 也测试了在循环轮次间解耦 AttnRes query，虽然仅微调 query 在无 CoT GSM8K 上略有提升，但能否推广到完整预训练和 RL 仍有待验证。",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "规格清单与冷静边界",
                "title": "完整规格与客观边界：为什么它强在编程却也有 Codemaxxed 偏科？",
                "lines": [
                    "这张表汇总了 Inkling 2 Mini 与 Varloop 的关键指标：24 个物理层跑出 48 层逻辑深度，1M 上下文与视觉输入全部用 Apache 2.0 协议开放。",
                    "在消费级硬件上，20GB 体积让原本只能跑小稠密模型的本地设备，第一次拥有了高深度稀疏 MoE 的代码与工具调用能力。",
                    "但我们也要客观看清它的工程边界：26.4B 的物理总参仍然限制了闭卷百科知识的绝对存储上限，三轮串行循环在大并发服务端依然会拉长解码延迟。",
                    "另外不少一线开发者实测反馈它有明显的 Codemaxxed 倾向——写代码和跑 Agent 非常硬核，但日常对话偏冷硬说教。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "小结 & 接力 Goodfire",
                "title": "本集小结：开源模型搭好舞台，下一集请出 Goodfire 显微镜做体内解剖！",
                "lines": [
                    "用一句话定位 Inkling 2 Mini 的历史坐标：它是第一个把 Looped MoE 加上 Block AttnRes 和 NVFP4 量化带进普通人笔记本电脑的开源里程碑。",
                    "更难得的是，Thinking Machines 不仅开源了模型，还顺手提供了 Varloop 研究对照体，把循环深度的真实收益与评测陷阱摊在阳光下。",
                    "而在模型正式发布当天，Thinking Machines 还提前把权重交给了可解释性机构 Goodfire，让他们做了一次史无前例的「Loop 体内活检」。",
                    "下一集 EP.80，我们就来看 Goodfire 同日发布的硬核拆解《Interpreting Inkling 2 Mini》，揭秘那 3 轮循环在隐空间里到底在互相读什么！",
                ],
            },
        ],
    },
    {
        "id": "ep80",
        "mp4_name": "ep80_goodfire_inkling.mp4",
        "chrome_badge": "EP.80 · Interpreting Inkling 2 Mini (Goodfire)",
        "s1": {
            "left_title": "当可解释性遇上 Loop + AttnRes：旧探针为什么不够用了？",
            "nodes": [
                ("传统 Logit Lens 时代", "假设单一线性主残差流，直接用 W_U 投影中间层看词表收敛", "blue"),
                ("AttnRes + 循环新架构", "无单一固定累加流 + 中间 12 层重入 3 轮 = 48 次层应用", "red"),
                ("EP.80 · Goodfire (2026.11.20)", "借早期权重权限，首次对工业级 Looped MoE 做全链路机理拆解", "accent"),
                ("核心颠覆发现", "后续轮次按 AttnRes 索引前轮输出，甚至读取「future layers」！", "green"),
            ],
            "right_tag": "可解释性机理拆解 · Goodfire Research",
            "right_title": "拆解 48 次层应用：跨轮信息怎么路由，隐思考如何逐轮收敛？",
            "old_title": "传统前馈可解释性的三大盲区",
            "old_points": [
                "单向直线前馈假设失效：同一物理层第 1/2/3 轮扮演角色完全不同",
                "Block AttnRes 让每层输入变成动态凸组合，常规 Logit Lens 混杂失真",
                "不知道 MoE 路由器与门控在跨轮迭代中是机械重复还是动态切换",
            ],
            "new_title": "Goodfire 拆解 Inkling 2 Mini 的三大实证工具",
            "new_points": [
                "输入分量分解 (Input Decomposition)：量化各前置块与轮次的贡献流向",
                "跨轮路由与门控追踪：观测 12 个核心 MoE 层在 3 轮间的行为分化",
                "多维透镜解码：结合 Logit / Tuned / Coda Lens 透视每轮隐状态演进",
            ],
            "pills": [("对象: 6+12x3+6 (48步)", "blue"), ("机制: Block AttnRes", "accent"), ("工具: Coda Lens", "green")],
        },
        "s2": {
            "left_title": "Goodfire 视角下的内部信息流：物理层索引 vs 跨轮动态读写",
            "input_title": "Prelude (Layers 0-5)",
            "input_sub": "运行 1 次 · 建立基础词法与特征",
            "inject_title": "Block AttnRes 输入分解",
            "inject_sub": "动态选择性读取跨块与前轮状态",
            "core_title": "12 层 Core 循环 3 轮 (36 次层应用 · 含 MoE 路由与门控)",
            "core_blocks": [
                ("Pass 1 (Applications 6-17)", "初遍处理核心层，写出第一轮块表示供后续检索", "blue"),
                ("Pass 2 (Applications 18-29)", "关键转折：读取上一轮更高物理层索引输出（「future layers」）", "accent"),
                ("Pass 3 (Applications 30-41)", "基于门控与 MoE 路由信号切换，完成精炼并交接 Coda", "green"),
            ],
            "loop_badge": "48 层步",
            "output_title": "Coda (Layers 18-23) + Coda Lens",
            "output_sub": "通过 Coda 映射解码中间循环轮次的真实词表预测！",
            "right_tag": "原文三大反直觉机理",
            "right_title": "循环核不是原地踏步，而是跨轮协同",
            "cards": [
                ("反直觉发现：读「Future Layers」", "跨轮回读高层", "按物理层号看，某层在第 2 轮会通过 AttnRes 读取上一轮更靠后物理层的输出——形成跨越物理层序的反馈回环！", "accent"),
                ("自适应自我写回与门控变化", "动态而非静态重复", "输入分量分解显示：层间门控权重与 MoE 路由信号在 3 轮间发生显著漂移，模型确实在不同轮次切换计算职责。", "blue"),
                ("Coda Lens 透视逐轮思维演进", "Logit/Tuned/Coda", "相比直接套用 W_U 的 Logit Lens，借道后 6 层 Coda 解码中间循环隐状态，能更准确还原模型在各轮的真实语义进度。", "green"),
            ],
            "bottom_formula": "结构总账：6 (Prelude) + 12 x 3 (Loop Core) + 6 (Coda) = 48 次层应用（非静态重复计算）",
        },
        "s3": {
            "left_tag": "方法论工具箱 · 分解 + 三代透镜",
            "left_title": "怎么给没有单一主残差流的 Looped MoE 做体检？",
            "train_steps": [
                ("1. 分解每层输入来源 (Block + Loop)", "拆出哪些比例来自 Prelude、哪些来自同一轮前序块、哪些来自上一轮", "blue"),
                ("2. 追踪门控与 MoE 专家路由分布", "对照 Pass 1/2/3 同一物理层的门控激活与专家选择变化", "accent"),
                ("3. 对齐解码：Logit vs Tuned vs Coda Lens", "分别用末层线性投影、仿射校准头与完整 Coda 块读出中间预测", "green"),
            ],
            "pitfall_color": "blue",
            "pitfall_title": "为什么「AttnRes + Loop」会重塑可解释性工具链？",
            "pitfall_lines": [
                "- 单纯 Logit Lens 假设每层共享同一主残差流坐标基，AttnRes 下易混叠失真",
                "- Tuned Lens 虽可做线性仿射修正，仍难完全模拟 6 层非线性 Coda 变换",
                "+ Goodfire 的 Coda Lens 把任意循环步直接送入 Coda，观察多轮答案逐次逼近",
                "=> 与 FLA 社区 JLens/AttnRes Lens 思路呼应：分析锚点必须转向独立块输出",
            ],
            "right_tag": "跨轮信息读取路径图",
            "right_title": "同一物理层在第 k 轮到底在向谁借信息？",
            "inf_step1": "当前处于 Core 第 i 层 · 第 k 轮迭代 (k in {1, 2, 3})",
            "inf_step2_title": "计算输入来源权重 (AttnRes + Learned Gates)",
            "inf_step2_sub": "聚合 Prelude + 本轮前块 + 上一轮 (k-1) 各块输出",
            "diamond_title": "是否读取上轮高层？",
            "diamond_cond": "AttnRes -> Prev Pass High-Idx?",
            "no_label": "仅看本轮前层:",
            "no_sub": "退化为普通 48 层展开",
            "yes_label": "Yes: 按物理层号回读上轮更靠后层输出（equivalent to reading future layers）！",
            "inf_card_title": "Goodfire 原文核心洞察 (2026-11-20)",
            "inf_card_line1": "Loop 赋予了物理层“自我写回”与“读取未来层（上轮高层）”的超常规拓扑能力",
            "inf_card_line2": "不同轮次的路由信号分化证实：第 2、3 轮并非简单冗余计算，而是在做状态重组织",
        },
        "s4": {
            "left_tag": "原文解剖对照清单",
            "left_title": "Goodfire 对 Inkling 2 Mini 的关键实证对比",
            "headers": ("解剖维度", "直觉误区 / 传统架构", "Goodfire 实测结论 (Inkling 2 Mini)"),
            "rows": [
                ("物理层 vs 层应用", "24 层只对应 24 步计算", "6 + 12x3 + 6 = 48 次层应用", "Core 12 层被复用 3 遍但职责分化"),
                ("层间连接方向", "信息严格单向从浅层流向深层", "后续轮可回读上轮更高物理层", "原文称读取「future layers」索引状态"),
                ("MoE 与门控角色", "担心共享权重每轮走死同一条路", "跨轮路由信号与门控分布动态变化", "结合 AttnRes 避免单纯重复同一变换"),
                ("中间状态可读性", "直接用 Logit Lens 看残差流即可", "联合 Logit / Tuned / Coda Lens", "Coda Lens 贴合三明治末端非线性解码"),
            ],
            "right_tag": "机理价值 & 诚实局限性",
            "right_title": "显微镜看清了什么，又还有什么看不清？",
            "ablations": [
                ("价值 1 · 实证打通 Loop + AttnRes 交互", "首次在 26B 级开源权重上证实 Block AttnRes 不仅稳训，还真正在循环轮次之间承担了跨轮信息路由桥梁。", "green"),
                ("价值 2 · 为潜空间监控建立基线透镜", "Coda Lens 展示了在不输出明文 CoT 时如何观测隐空间演进，呼应了模型「内科学」对中间层体检的需求。", "blue"),
            ],
            "lim_title": "可解释性研究的客观边界 (Limitations)",
            "lim_lines": [
                "Lens 读出与相关性分解属于观测工具，尚不足以对全网复杂回路做完备因果证明",
                "研究聚焦 26.4B Mini 单一固定 3 轮模型，对更大旗舰或可变步长下的泛化待测",
                "隐空间内部表征即使能被透镜窥探，仍无法替代明文 CoT 在安全审计中的可读性",
            ],
        },
        "s5": {
            "banner_sub": "EP.80 小结 · Goodfire: Interpreting Inkling 2 Mini (2026-11-20)",
            "banner_title": "第一次用显微镜看清 Loop + AttnRes：跨轮读取「未来层」与路由分化",
            "cols": ["分析维度", "传统非循环 Transformer", "Ouro / Huginn 早期探针", "EP.80 Goodfire 拆解"],
            "rows": [
                ["计算拓扑特征", "单向无回环前向流", "仅固定或单流残差循环", "6+12x3+6 + Block AttnRes"],
                ["跨层/跨轮阅读", "只读前面更浅层输出", "仅靠单一残差流累加传递", "后续轮读取上轮更深物理层输出"],
                ["核心路由动态", "每层独立路由器一次到位", "稠密无 MoE 或易路由坍塌", "门控与 MoE 路由信号跨轮明显变化"],
                ["核心解码透镜", "标准 Logit Lens (W_U)", "简单层间熵或早退探针", "输入分解 + Logit/Tuned/Coda Lens"],
            ],
            "footer_title": "看完了 26B 开源端侧模型的内部显微镜，如果把 Loop Transformer 直接推到 ~750B 商业旗舰呢？",
            "footer_sub": "下集 EP.81 来看 3 天后智谱 Z.ai 重磅发布的《GLM-5.4》：用成熟基座续训改 Loop，靠 28 层循环 2 轮冲击 2T-3T 能力！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "Goodfire 体内活检",
                "title": "Goodfire《Interpreting Inkling 2 Mini》：首次解剖工业级 Looped MoE！",
                "lines": [
                    "欢迎来到第九赛道第二集！2026 年 11 月 20 日，就在 Thinking Machines 开源 Inkling 2 Mini 的同一天，可解释性机构 Goodfire 发布了深度研究《Interpreting Inkling 2 Mini》。",
                    "由于提前拿到了模型权重，Goodfire 团队首次在 26B 级开源 Looped MoE 上做了一次系统性的「体内活检」。",
                    "和传统单向直线前馈网络不同，Inkling 2 Mini 的 24 个物理层会展开成 48 次层应用，而且还叠加了 Block Attention Residuals。",
                    "研究团队最震撼的发现是：在循环核里，后续轮次竟然能够通过注意力残差回头读取上一轮更高物理层的输出，在拓扑上就像读取「未来的层」！",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "48次应用与未来层回读",
                "title": "信息流怎么走？物理 24 层展开 48 步里的「自我写回」与「读未来层」",
                "lines": [
                    "对照结构图看得很清楚：前 6 层 Prelude 跑一遍，中间第 6 到第 17 层连续循环 3 轮，最后 6 层 Coda 收尾。",
                    "如果你只按物理层编号去理解，在传统模型里第 8 层永远不可能看到第 15 层的计算结果；",
                    "但在带有 AttnRes 的循环架构里，第 2 轮运行到第 8 层时，可以直接把注意力权重投向第 1 轮第 15 层留下的块汇总状态。",
                    "Goodfire 通过分解每层输入分量发现，这种跨轮交互加上学习到的门控和 MoE 路由信号变化，让第 2 轮和第 3 轮绝不是机械复制，而是动态重组特征！",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "分解与 Coda Lens",
                "title": "怎么偷看它在想什么？输入分解 + Logit / Tuned / Coda Lens 三件套",
                "lines": [
                    "这套拆解还有个方法论上的硬核看点：以前大家做可解释性，习惯直接拿中间层残差流乘以词表头，也就是 Logit Lens。",
                    "但一旦模型用上了 Attention Residuals，单一主残差流消失了，不同层之间坐标尺度与聚合来源都在变，直接套用 Logit Lens 往往失真。",
                    "为此 Goodfire 同时动用了三套工具：先做输入分量分解，看清每个块到底在读哪几轮的输出；再横向对比 Logit Lens、Tuned Lens 与专门适配三明治尾部的 Coda Lens。",
                    "通过把中间循环步的隐状态送进 6 层 Coda 进行解码，研究者得以追踪模型答案是如何在第 1、2、3 轮里一步步清晰起来的。",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "实证对比与边界",
                "title": "实证对照与清醒边界：显微镜看清了什么，又还有哪些未知？",
                "lines": [
                    "这张表总结了 Goodfire 实证与传统直觉的核心反差：24 个物理层通过 48 次层应用和跨轮读写，配合 MoE 路由切换，构建出了更灵活的深层计算图。",
                    "不过作为一个严谨的可解释性报告，我们也要看清它目前的边界所在。",
                    "第一，各类 Lens 探针和分量分解依然偏重相关性观测，距离把所有复杂逻辑电路做完备的因果证明还有很大距离。",
                    "第二，即便研究级透镜能帮我们窥探几轮循环后的预测演变，这种连续隐空间依然远不如明文思维链那样容易被人类或外部监督模型直接审计。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "小结 & 转向 GLM-5.4",
                "title": "本集小结：看懂了 26B 开源核，下一集直奔 ~750B 商业旗舰 GLM-5.4！",
                "lines": [
                    "记住 Goodfire 这篇博客留下的核心直觉：Loop 加上 AttnRes 并不是在原地空转，它让共享层学会了跨轮自我写回、回读高索引层输出，并伴随路由分化。",
                    "到了这里，我们看到的还是 26B 级别、适合塞进本地电脑的开源 Looped MoE。",
                    "就在 Goodfire 发布这篇拆解仅仅三天后，2026 年 11 月 23 日，智谱 Z.ai 丢出了一颗重磅炸弹：直接把 Loop Transformer 推到了大约 750B 的商业旗舰体量！",
                    "下一集 EP.81，我们就来看智谱官方博客《GLM-5.4》：他们是怎么不从头重训，而是直接从 GLM-5 基座改造成公司首个 Loop Transformer 的！",
                ],
            },
        ],
    },
    {
        "id": "ep81",
        "mp4_name": "ep81_glm54.mp4",
        "chrome_badge": "EP.81 · GLM-5.4 Loop Transformer (Z.ai)",
        "s1": {
            "left_title": "商业旗舰级首秀：把 ~750B 成熟基座改造成 Loop Transformer！",
            "nodes": [
                ("2025.10-2026.10 学术探路", "Ouro 2.6B / SMELT 54B：多为从零预训练的小中规模实验", "blue"),
                ("EP.79 Inkling 2 Mini (11.20)", "26.4B 原生 Looped MoE，主打端侧 20GB 本地运行", "blue"),
                ("EP.81 · GLM-5.4 (2026.11.23)", "Z.ai 首个商业旗舰 Loop Transformer：~750B GLM-5 续训改造！", "accent"),
                ("核心工程目标", "28 层循环 2 轮，泛 Coding 与原生视觉对标 2T-3T 级能力！", "green"),
            ],
            "right_tag": "智谱官方技术博客 · z.ai/blog/glm-5.4",
            "right_title": "不从零重训！在成熟旗舰基座上做「外科手术式循环改造」",
            "old_title": "万亿级商业旗舰用 Loop 的两大顾虑",
            "old_points": [
                "从零重训几百 B 原生 Loop 模型算力风险极高、周期太长",
                "直接把现有非循环中段拿来循环，激活幅值会瞬间飙爆偏离分布",
                "750B 规模 + 1M 长上下文下，KV Cache 翻倍与注意力索引会拖垮成本",
            ],
            "new_title": "GLM-5.4 三项核心工程解法 (公开博客披露)",
            "new_points": [
                "基于 ~750B GLM-5 基座继续训练：选取 28 层执行 2 轮循环迭代",
                "引入独立 Per-Token 门控渐进更新，稳住跨轮激活尺度不炸",
                "跨轮混合 KV Cache + 复用稀疏注意力索引，压住长文推理成本",
            ],
            "pills": [("基座体量: ~750B", "blue"), ("循环配置: 28 层 x 2 轮", "accent"), ("对标能力: 2T-3T 级", "green")],
        },
        "s2": {
            "left_title": "GLM-5.4 内部改造机制：28 层 × 2 轮 + 门控渐进更新 + 索引复用",
            "input_title": "多模态输入 (1M Ctx)",
            "input_sub": "Text / Image / Video / Files",
            "inject_title": "Per-Token 门控渐进更新",
            "inject_sub": "防激活范数爆表，稳态衔接第 2 轮",
            "core_title": "从 GLM-5 基座选取 28 层循环 2 轮 (Pass 1 & Pass 2)",
            "core_blocks": [
                ("1. Pass 1：全局特征与结构建立轮", "正常计算稀疏注意力索引并生成首轮基础语义与 KV 表征", "blue"),
                ("2. 独立 Per-Token Gate (门控调控)", "逐 Token 控制隐状态注入比例，避免续训改造时分布剧烈漂移", "accent"),
                ("3. Pass 2：局部精炼 + 混合 KV 与索引复用", "复用第 1 轮稀疏注意力索引，结合混合 KV Cache 低成本深化推理", "green"),
            ],
            "loop_badge": "28L × 2",
            "output_title": "深度推理 + Thinking Mode (最高 128K 输出)",
            "output_sub": "隐空间循环与显式思考协同，瞄准长链条「Generalized Coding」",
            "right_tag": "博客核心设计拆解",
            "right_title": "为什么续训改造能把成本压下来？",
            "cards": [
                ("为何只选 2 轮 + 门控渐进？", "稳住已成型分布", "印证「loop 不过 2」实战经验；Per-Token 门控让改造后的循环段在维持 GLM-5 原有知识的同时逐步学会二次精炼。", "accent"),
                ("稀疏注意力索引 + 混合 KV 复用", "省下重算与显存", "第 2 轮直接复用稀疏注意力选出的关键索引并采用混合 KV 策略，避免 1M 长文下注意力检索与缓存开销翻倍。", "blue"),
                ("什么是 Generalized Coding？", "代码作为通用媒介", "官方定义不仅涵盖 SWE 工程与网络安全，还扩展到 3D/机械建模脚本、游戏全栈开发与视觉编程等超长因果链任务。", "green"),
            ],
            "bottom_formula": "Z.ai 定位：~750B 物理参数 + 28 层 x 2 轮循环 + 原生视觉 -> 冲击 2T-3T 级泛编程推理",
        },
        "s3": {
            "left_tag": "泛 Coding 场景 & 推理模式权衡",
            "left_title": "从 SWE 到多模态：隐式循环 + Thinking Mode 怎么协作？",
            "train_steps": [
                ("1. 成熟基座延续 (GLM-5 -> GLM-5.4)", "保留既有百科与代码底色，加接 28 层循环与门控做继续训练", "blue"),
                ("2. 原生视觉融合 + 1M 上下文扩充", "不同于纯文本前代，原生支持图像/视频/文件 + 128K 长输出", "accent"),
                ("3. GLM Coding Plan 先行落地", "率先上线 ZCode / Claude Code 接入，周配额较 GLM-5.3 提升 50%", "green"),
            ],
            "pitfall_color": "red",
            "pitfall_title": "实测双刃剑：「Marathon Thinking」长时自纠与透明边界",
            "pitfall_lines": [
                "- 过度思考延迟：高 effort 下模型可能陷入漫长自我纠错循环，简单任务变慢甚至超时",
                "- 配方信息透明边界：官方博客尚未公开完整续训数据配比、超参与细节消融",
                "- 开源与 API 节奏：首发优先进入 GLM Coding Plan，公开 API 与开放权重需待安全加固后发布",
                "=> 需按任务复杂度调控思考力度，避免把简单问答拖进「马拉松循环」",
            ],
            "right_tag": "前向推理执行图",
            "right_title": "750B 规模下 Pass 1 与 Pass 2 的分工协同",
            "inf_step1": "输入长上下文代码库/视觉帧 (最高 1M Tokens)",
            "inf_step2_title": "Pass 1 建立全局表征 & 计算稀疏注意力索引",
            "inf_step2_sub": "生成基础激活 -> Per-Token Gate 调控更新幅度",
            "diamond_title": "进入第 2 轮精炼？",
            "diamond_cond": "Pass 2 + Index Reuse",
            "no_label": "常规非循环:",
            "no_sub": "缺深度精炼，需扩至 2T-3T",
            "yes_label": "Yes: Pass 2 复用稀疏索引与混合 KV -> 执行局部逻辑与代码因果精炼！",
            "inf_card_title": "商业落地的算账逻辑 (Z.ai 视角)",
            "inf_card_line1": "相比直接部署 2T-3T 级稠密/超巨型 MoE，~750B + 28L×2 显著压低驻留显存门槛",
            "inf_card_line2": "通过索引复用与混合 KV，把长链条多模态 Coding 推理拉进可控单卡/集群部署区间",
        },
        "s4": {
            "left_tag": "公开披露规格 & 两条路线正面对照",
            "left_title": "GLM-5.4 核心规格表与「原生训 vs 续训改」路线对照",
            "headers": ("对比维度", "原生从头训 (Ouro / Inkling 2)", "续训改造 (GLM-5.4 · Z.ai)"),
            "rows": [
                ("参数体量与起点", "从零随机初始化 (1.4B-26.4B 等)", "基于成熟 ~750B GLM-5 继续训练", "大幅复用既有知识并控制试错成本"),
                ("循环结构设计", "全栈循环或 6+12x3+6 三明治", "28 层循环 2 轮 + Per-Token 门控", "门控渐进稳住原有特征尺度"),
                ("KV 与注意力省算", "Last-Loop KV / Block AttnRes", "跨轮混合 KV + 稀疏注意力索引复用", "支撑 1M 上下文与 128K 输出"),
                ("模态与核心定位", "文本为主 / Inkling 2 含多模态", "原生多模态 + 泛 Coding 对标 2T-3T", "覆盖 SWE/安全/3D/游戏/视觉编程"),
                ("已披露验证程度", "开源权重与消融曲线全公开", "博客披露架构，完整续训配方未全公开", "开放权重与常规 API 待安全加固后公布"),
            ],
            "right_tag": "社区核心争议 & 客观局限",
            "right_title": "基座续训改 Loop：真抽象跃迁还是浅层修补？",
            "ablations": [
                ("争议焦点 · 跨步推导能力上限", "支持派看重可控算力与成熟代码底座；谨慎派担忧非循环基座后天改 Loop 可能只学会局部修补，难比原生训彻底。", "warn"),
                ("工程权衡 · 深度换速度", "高强度推理模式下精确度受益于多步自检，但「Marathon Thinking」会拉高简单请求耗时，必须配合 effort 档位控制。", "blue"),
            ],
            "lim_title": "信息透明度与现实局限 (Limitations)",
            "lim_lines": [
                "截至发布博客，完整续训算力消耗、数据配方与无循环同算力消融尚未全部披露",
                "复杂任务精度高，但简单任务若不调低思考档位易遭遇过长推理与超时风险",
                "首批仅通过 GLM Coding Plan 接入，开放权重尚未同步释出供社区独立复核",
            ],
        },
        "s5": {
            "banner_sub": "EP.81 小结 · GLM-5.4: Toward Generalized Coding (Z.ai, 2026-11-23)",
            "banner_title": "750B 商业旗舰首次拥抱 Loop：28 层 × 2 轮 + 门控渐进 + 索引复用",
            "cols": ["核心维度", "传统 2T-3T 超巨型扩展", "原生中小规模 Loop (EP.79)", "EP.81 GLM-5.4 (Z.ai)"],
            "rows": [
                ["参数与训练起点", "2T-3T 全新堆参数从零训", "1.4B-26.4B 从零预训练", "~750B 从 GLM-5 续训改造"],
                ["循环与稳定技巧", "无循环，靠纯堆层扩深", "三明治 + AttnRes + 4-bit", "28 层 × 2 轮 + Per-Token 门控"],
                ["长文 KV 策略", "全层独立 KV 显存极贵", "NVFP4 / 末轮或压缩 KV", "跨轮混合 KV + 稀疏索引复用"],
                ["产业意义与待解", "部署与集群硬件门槛极高", "开源可控，受限于小参数容量", "首落 750B 旗舰；待开源权重复核"],
            ],
            "footer_title": "从 Inkling 2 Mini 到 ARLoop 再到未来更深的残差循环，有一篇必读的中文「前传」始终绕不开！",
            "footer_sub": "收官集 EP.82 带你精读苏剑林《Attention Residuals 回忆录》，从第一性原理看懂为什么 AttnRes 能重塑深度残差！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "750B 商业旗舰改 Loop",
                "title": "智谱 GLM-5.4 登场：首次把 Loop Transformer 推到约 750B 商业旗舰！",
                "lines": [
                    "欢迎来到第九赛道第三集！2026 年 11 月 23 日，智谱 Z.ai 发布官方技术博客，正式推出公司首个基于 Loop Transformer 架构的旗舰模型 GLM-5.4。",
                    "此前大家看到的 Loop 模型多半停留在 1B 到 54B 的学术验证或端侧小模型，而 GLM-5.4 直接把体量拉到了约 750B 级别。",
                    "更值得关注的是它的工程路线：它没有烧钱从零重训一个原生 Loop 模型，而是从已经成熟的 GLM-5 基座出发，把其中 28 层改造成循环执行 2 轮。",
                    "智谱给它的目标是：用 750B 级物理参数，在泛编程「Generalized Coding」和原生视觉任务上冲击 2T 到 3T 级模型的能力水准！",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "门控渐进与索引复用",
                "title": "内部三大改造：28 层 × 2 轮 + Per-Token 门控渐进 + 稀疏索引复用",
                "lines": [
                    "把一个已经训好的常规大模型强行改成循环结构，工程上最怕两件事：一是激活值突然爆表冲垮原本的特征尺度，二是 1M 长上下文下 KV Cache 直接翻倍。",
                    "GLM-5.4 的博客给出了三招非常务实的解法：首先只循环 28 层各跑 2 轮，恰好契合业界「loop 不过 2」的甜点经验。",
                    "其次，它在跨轮更新处引入了独立的 Per-Token 门控渐进更新，让第一轮偏向全局特征建立、第二轮做稳妥的局部精炼，防止数值发散。",
                    "最后，第二轮直接复用第一轮算好的稀疏注意力索引，并搭配跨轮混合 KV Cache，把 1M 上下文与 128K 输出时的显存和检索代价压了下来。",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "泛 Coding 与思考双刃剑",
                "title": "能力版图与实测双刃剑：Generalized Coding 惊艳，但小心马拉松思考！",
                "lines": [
                    "在能力定位上，GLM-5.4 主打的「Generalized Coding」把代码当成解决复杂因果链的通用媒介，覆盖软件工程、网络安全、3D 机械设计、游戏构建和原生视觉编程。",
                    "由于一部分推演深度被压进了内部的 2 轮隐式循环，它在长链条调试和多步骤任务上表现出极强的连贯性。",
                    "不过官方博客和早期实测也坦诚提醒了一个双刃剑：在高思考档位下，模型有时会陷入漫长的自我纠错，也就是所谓的「Marathon Thinking」。",
                    "这在硬骨头任务上能拉高准确率，但如果遇到简单问题却没调低思考力度，就会比普通模型更慢甚至触发超时。",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "原生训 vs 续训改之争",
                "title": "路线对照与客观边界：成熟基座续训改 Loop 到底够不够彻底？",
                "lines": [
                    "把 GLM-5.4 和前面讲的 Ouro、Inkling 2 放在一起对比，就引出了当下业界最核心的一场路线之争：到底该从头预训练原生 Loop，还是在成熟基座上续训改造？",
                    "Z.ai 这条续训改造路线胜在商业可控——既保留了 GLM-5 原有的百科与代码能力，又大幅降低了从零摸索超参的集群风险。",
                    "但社区也有不少研究者持审慎态度，担心非循环基座已经固化的表征模式，后天改 Loop 可能更多停留在局部修补，未必能学出原生训练那种深层次跨步规划。",
                    "再加上博客目前尚未披露完整的续训数据配方与同算力消融曲线，开放权重也还在安全加固中，这套路线的最终上限还有待开源后社区独立核验。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "小结 & 接力 AttnRes",
                "title": "本集小结：看懂了工业界双雄，最后回溯奠基整个残差流变革的《回忆录》！",
                "lines": [
                    "回顾 EP.79 到 EP.81，我们见证了 2026 年 11 月下旬 Loop Transformer 在工业界的双线爆发：一边是端侧 20GB 开源标杆 Inkling 2 Mini 与 Goodfire 解剖，一边是 750B 商业旗舰 GLM-5.4。",
                    "而贯穿 Inkling 2、Kimi K3、InfiLoop 和 ARLoop 这整条深度进化暗线的，其实是一场对 Transformer 底层「残差连接」的彻底重构——Attention Residuals。",
                    "到底为什么传统的 Pre-Norm 残差会稀释深层表征？为什么把序列注意力搬到深度轴上，竟然能平滑兼容旧模型？",
                    "本赛道最后一集 EP.82，我们回到 2026 年 3 月，精读苏剑林先生亲笔撰写的《Attention Residuals 回忆录》！",
                ],
            },
        ],
    },
    {
        "id": "ep82",
        "mp4_name": "ep82_attnres_memoir.mp4",
        "chrome_badge": "EP.82 · Attention Residuals 回忆录 (苏剑林)",
        "s1": {
            "left_title": "理解 Inkling 2 与 ARLoop 的必看前传：重塑十年残差连接",
            "nodes": [
                ("2015-2025 标准 Pre-Norm", "固定单位权重累加 h_l = sum v_i，深度一深隐状态幅值爆炸", "blue"),
                ("PreNorm vs PostNorm 内斗", "要么稀释深层特征 (Pre)，要么梯度难稳 (Post)；HC/mHC 改扩通道", "red"),
                ("EP.82 · AttnRes 回忆录 (2026.03.19)", "苏剑林复盘 Kimi 方案：沿深度轴做 Softmax 注意力替代固定加法！", "accent"),
                ("全生态落地验证", "Block AttnRes 支撑 Kimi K3 (2.8T) / SANA-Video 2.0 / Inkling 2", "green"),
            ],
            "right_tag": "科学空间 · kexue.fm/archives/11664",
            "right_title": "跳出 Pre/Post 内斗：用「深度注意力」拯救被稀释的深层网络",
            "old_title": "传统固定残差累加 (Uniform Accumulation) 的病根",
            "old_points": [
                "正交输出假设下 ||h_l|| 随深度按 sqrt(l) 增长，新层贡献被历史淹没",
                "每层无法按需选择性回读浅层特征，深浅层之间只能靠逐层接力",
                "DenseFormer 等固定深度加权缺少输入相关性，大规模增益有限",
            ],
            "new_title": "Attention Residuals 的核心突破",
            "new_points": [
                "深度 Query w_l 对 RMSNorm(v_i) 计算 Softmax 权重，实现凸组合聚合",
                "零初始化 w_l=0 精确等价于标准 Pre-Norm！可中途平滑切换微调",
                "Block AttnRes 将跨层访存从 O(L^2 d) 压至 O(N^2 d)，顺利上千卡主线",
            ],
            "pills": [("作者: 苏剑林 (Kimi)", "blue"), ("复杂度: O(L^2)->O(N^2)", "accent"), ("基石: K3 / Inkling 2", "green")],
        },
        "s2": {
            "left_title": "从 Full AttnRes 到 Block AttnRes：两阶段工程降维图解",
            "input_title": "Embedding v_0",
            "input_sub": "历史独立子层输出 v_0..v_{l-1}",
            "inject_title": "Key RMSNorm 归一化",
            "inject_sub": "K = RMSNorm(V)，防高幅值层垄断点积",
            "core_title": "Block AttnRes：将 L 层切分为 N 个连续块 (典型 N ≈ 8)",
            "core_blocks": [
                ("1. 块内常规局部累加 (b_n^(s))", "同一 Block 内部保留轻量加法残差，不打碎单层重计算", "blue"),
                ("2. 块间深度 Softmax Attention", "每层 Query w_l 仅对已完成块汇总 {b_0..b_{n-1}} + 局部和算权重", "accent"),
                ("3. 凸组合输出 (sum alpha_i = 1)", "输入始终落在历史表征凸包内，彻底终结 sqrt(l) 幅度膨胀", "green"),
            ],
            "loop_badge": "N ≈ 8 块",
            "output_title": "两阶段 Online Softmax 合并",
            "output_sub": "跨块 I/O 从 O(L^2 T d) 锐减至 O(N^2 T d)，兼容大规模训练",
            "right_tag": "回忆录两大数学洞察",
            "right_title": "为什么新老模型都能无缝接上 AttnRes？",
            "cards": [
                ("数学等价：Pre-Norm 即 Uniform AttnRes", "w_l = 0 平滑切换", "当 w_l=0 时 alpha=1/l，聚合结果为 (1/l) sum v_i；因下层 RMSNorm 对正标量严格不变，半途切换几乎零震荡！", "accent"),
                ("为什么「Depth Attention」难在大模型？", "看似简单实则工程极难", "苏剑林坦言深度注意力概念早已有之，真正壁垒在于在千卡训练与推理效率约束下正面击败传统残差。", "blue"),
                ("从 48B 预训练到 Kimi K3 / Inkling 2", "全行业残差基础设施", "Kimi 先在 48B / 1.4T 规模跑通 Block AttnRes，随后落地 Kimi K3 (2.8T/104B) 与 TML Inkling 2 系列。", "green"),
            ],
            "bottom_formula": "Full: h_l = sum_{i=0}^{l-1} Softmax(w_l^T RMSNorm(v_i)) * v_i  |  w_l=0 时等价于 Pre-Norm",
        },
        "s3": {
            "left_tag": "回忆录思想线 & 社区后续排雷",
            "left_title": "从构想到千卡主线：Block 化取舍与三大一线踩坑",
            "train_steps": [
                ("1. 破局起点：质疑等权累加", "发现传统残差固定权重 1 导致 PreNorm 稀释，转用 Softmax 门控选层", "blue"),
                ("2. 工程折中：Block AttnRes (N≈8)", "Full 版打破 MoE Recompute 与 PP 流水线；分块把缓存压回 N 级", "accent"),
                ("3. 算子开源生态合流", "Kimi 开源官方实现，FLA (fla/ops/attnres) 与 Liger-Kernel 快速跟进", "green"),
            ],
            "pitfall_color": "red",
            "pitfall_title": "社区落地 Block AttnRes 的三大真实陷阱 (FLA 实测复盘)",
            "pitfall_lines": [
                "- 陷阱 1 Key-Value 错配：仅对 Key 做 RMSNorm 而 Value 用未归一块和，易致第 2 层 RMS 起飞",
                "- 陷阱 2 过紧 Sandwich 风险：高 TPP 长训下过度加 Norm 会压扁特征纵横比",
                "- 陷阱 3 深度注意力黑洞：强制 sum alpha=1 易把权重倾泻到 v_0（OASIS 用 Softmax1 化解）",
                "+ 附带影响：无单一主残差流后传统 Logit Lens 失效，需改用 JLens / AttnRes Lens",
            ],
            "right_tag": "架构演进选型图",
            "right_title": "Full AttnRes、Block AttnRes 还是 mHC / 固定残差？",
            "inf_step1": "评估模型规模与并行拓扑 (单机 FSDP vs 大 EP / PP 集群)",
            "inf_step2_title": "检查是否允许中途切换或改造既有 Pre-Norm",
            "inf_step2_sub": "零初始化 w_l=0 -> 兼容 Uniform AttnRes 平滑过渡",
            "diamond_title": "千卡大 PP / Recompute?",
            "diamond_cond": "Large Cluster / Loop?",
            "no_label": "中小/无 PP 探索:",
            "no_sub": "可用 Full AttnRes (O(L^2))",
            "yes_label": "Yes: 选用 Block AttnRes (N≈8) + Value RMSNorm，兼顾效率与动态路由！",
            "inf_card_title": "与 Loop 架构的深层协同 (FLA 2.2 & 2.4 模块结论)",
            "inf_card_line1": "AttnRes 本身不增加顺序计算步数 (不等价于 Loop)，而是优化跨层信息旁路带宽",
            "inf_card_line2": "与 Loop 叠加时（ARLoop / InfiLoop / Inkling 2），AttnRes 恰好解开深循环的残差稀释死结！",
        },
        "s4": {
            "left_tag": "残差范式全景定量对比",
            "left_title": "Pre-Norm / mHC / Full AttnRes / Block AttnRes 核心对比",
            "headers": ("残差范式", "聚合机制与数学特性", "系统访存与落地表现"),
            "rows": [
                ("标准 Pre-Norm", "固定单位权重 1，范数 sqrt(l)", "O(1) 缓存极省但深层稀释", "新层贡献随深度增长被历史淹没"),
                ("DenseFormer 固定加权", "静态可学习标量深度加权", "缺少输入相关性，增益有限", "未形成输入依赖的跨层选择路由"),
                ("HC / mHC 超连接", "多流矩阵混合 + Sinkhorn 约束", "与 AttnRes 属同类项", "两者强行叠加常出现冗余无益"),
                ("Full AttnRes", "对全部 L 前置层 Softmax 聚合", "缓存 O(L·Td)/访存 O(L^2 Td)", "打碎 MoE 重计算与 PP 流水线"),
                ("Block AttnRes (N≈8)", "块内累加 + 块间 Online Softmax", "访存 O(N^2 Td) 兼容千卡", "落地 Kimi 48B/K3 与 Inkling 2"),
            ],
            "right_tag": "回忆录核心哲思 & 工程边界",
            "right_title": "为什么这期回忆录值得反复重读？",
            "ablations": [
                ("洞察 1 · 真创新在于规模化闭环", "想法本身「毫无新意」，但把深度注意力打磨到能替代百年基石级的 Residual 并跑通大规模算力与推理预算，才是硬功夫。", "accent"),
                ("洞察 2 · 残差≠循环，却是 Loop 最佳拍档", "AttnRes 提供跨层快捷路径而非增加顺序深度；当 Loop 拉深至数十上百步时，AttnRes 是防止遗忘与崩溃的关键底座。", "blue"),
            ],
            "lim_title": "客观边界与现存挑战 (Limitations)",
            "lim_lines": [
                "在 1.4B 2K 短上下文等小榜上与 mHC 互有胜负，尚需大 MoE 长文统一基准检验",
                "对传统流水线并行（PP）仍存在一定跨块状态缓存与不规则访存税",
                "强迫非均匀路由才有效：若强加 Load Balance 罚项虽降 bpb 却不涨下游能力",
            ],
        },
        "s5": {
            "banner_sub": "EP.82 收官 · 苏剑林《Attention Residuals 回忆录》(kexue.fm/archives/11664)",
            "banner_title": "用深度 Softmax 注意力终结 Pre-Norm 稀释：Block AttnRes 成为新一代底座标配",
            "cols": ["演进阶段", "核心架构理念", "解决的瓶颈", "代表落地与后续延伸"],
            "rows": [
                ["传统累加残差", "h_l = sum v_i 固定等权", "解决梯度直通，开启深层网络", "Pre-Norm 引发 sqrt(l) 稀释"],
                ["Full AttnRes", "跨全部前置层 Softmax 聚合", "动态选层 + 凸包稳住激活幅度", "w_l=0 等价 Pre-Norm，支持平滑切换"],
                ["Block AttnRes", "块内累加 + N≈8 块间注意力", "访存 O(L^2)->O(N^2)，不碎重计算", "Kimi 48B / K3 (2.8T) / SANA-Video"],
                ["Loop + AttnRes 合流", "深度轴注意力打通跨轮记忆", "破除深循环遗忘与残差坍塌", "Inkling 2 / ARLoop / InfiLoop"],
            ],
            "footer_title": "Track 09《工业发布与核心技术博客》(EP.79-EP.82) 全 4 集圆满完结！",
            "footer_sub": "从端侧 20GB Inkling 2 Mini、Goodfire 解剖、750B GLM-5.4 到苏剑林 AttnRes 回忆录——完整串起 2026 工业前沿图景！",
        },
        "scenes": [
            {
                "id": 1, "badge": "01 / 05", "short": "终结 Pre-Norm 稀释",
                "title": "《Attention Residuals 回忆录》：为什么十年不变的残差连接也该升级了？",
                "lines": [
                    "欢迎来到本赛道最后一集 EP.82！今天我们精读苏剑林先生在 2026 年 3 月 19 日发表于科学空间的《Attention Residuals 回忆录》。",
                    "自 2015 年 ResNet 以来，几乎所有大模型都在用固定权重为 1 的残差累加，但苏剑林在回忆录里一针见血地指出：Pre-Norm 架构下，隐状态模长会随层数按根号 l 增长。",
                    "这导致越往深处走，每一层辛苦算出的新特征就被前面堆积如山的历史状态严重「稀释」。",
                    "于是 Kimi 团队跳出了 Pre-Norm 和 Post-Norm 的老套内斗，选择了一条更彻底的路：直接把序列维度上的 Softmax 注意力搬到深度轴上，用动态加权替代死板的残差加法！",
                ],
            },
            {
                "id": 2, "badge": "02 / 05", "short": "均匀等价与 Block 降维",
                "title": "数学之美与工程降维：为什么旧模型能零震荡切换，又为什么要分 Block？",
                "lines": [
                    "AttnRes 有两个极其漂亮的数学与工程性质。先看数学：当深度查询向量 w_l 初始化为零时，Softmax 输出均匀权重 l 分之一。",
                    "表面看这比标准残差多乘了一个 l 分之一，但别忘了下一层一上来就会做对正标量严格不变的 RMSNorm，所以标准 Pre-Norm 竟然在数学上精确等价于零初始化的 Uniform AttnRes！",
                    "这意味着哪怕一个预训练到一半的常规模型，也可以几乎零震荡地中途切换到 AttnRes 继续训练。",
                    "再看工程：全量 AttnRes 需要保存全部历史层输出并带来平方级跨层访存，会打碎大模型分布式重计算；于是团队提出 Block AttnRes，在块内恢复常规累加、只在约 8 个块之间做注意力，把访存从 L 平方压到了 N 平方！",
                ],
            },
            {
                "id": 3, "badge": "03 / 05", "short": "工业踩坑与 Loop 协同",
                "title": "从构想到主线的真实排雷：Key-Value 错配、深度黑洞与 Loop 协同",
                "lines": [
                    "回忆录和随后半年社区的复现也留下了非常宝贵的排雷账本。",
                    "比如在 Block AttnRes 里，如果只对 Key 做 RMSNorm 而直接把未归一化的块累加和当成 Value，不同块的模长差异就会引发严重的 Key-Value 尺度错配，导致特定层 RMS 突然起飞；另外深度 Softmax 也会诱发把权重倾泻到初始层的「深度黑洞」，后来被 OASIS 用 Softmax1 化解。",
                    "还要理清一个关键定位：AttnRes 本身搭建的是跨层快捷路由，并不增加单次前向的顺序计算步数，所以它不能替代 Loop；",
                    "相反，当 Loop 把计算拉深到几十上百步时，AttnRes 恰好成了 Inkling 2、ARLoop 和 InfiLoop 防止状态遗忘的最佳底座！",
                ],
            },
            {
                "id": 4, "badge": "04 / 05", "short": "全景对比与深刻自省",
                "title": "全景对照表与苏剑林的工程哲思：想法「毫无新意」，难在规模化闭环",
                "lines": [
                    "对照这张表可以一眼看清 Pre-Norm、固定加权、mHC 和两代 AttnRes 的格局：mHC 与 AttnRes 概念上同属跨层连接家族，强行叠加反而容易冗余。",
                    "苏剑林在回忆录里有一句特别坦诚的反思：如果只看「沿深度做注意力」这个概念，它其实「毫无新意」，以前早就有 DenseFormer 之类的相关探索。",
                    "真正的科学和工程壁垒在于：你能不能把它做成真正足够强、能在千卡规模和严苛推理效率预算下正面替代 Residuals 的基础设施。",
                    "从 Kimi 内部 48B 与 1.4T Token 预训练，到 2.8T 参数的 Kimi K3，再到 SANA-Video 2.0 和 Inkling 2，Block AttnRes 用硬核结果给出了回答。",
                ],
            },
            {
                "id": 5, "badge": "05 / 05", "short": "赛道九四集总收官",
                "title": "本集与 Track 09 总收官：从端侧开源到 750B 旗舰的架构拼图已经闭合！",
                "lines": [
                    "用一句话记住 EP.82《Attention Residuals 回忆录》：用带 Key 归一化的深度 Softmax 终结 Pre-Norm 稀释，靠 Block 化降到 N 平方访存，靠零初始化实现与标准 Pre-Norm 的无缝衔接。",
                    "到这里，Track 09《工业发布与核心技术博客》的四集也就全部讲完了。",
                    "从 EP.79 塞进 32GB 笔记本的 Inkling 2 Mini 与 Varloop，到 EP.80 Goodfire 用 Coda Lens 看清跨轮读取「未来层」，再到 EP.81 智谱将 750B GLM-5 基座改造成 28 层循环 2 轮的 GLM-5.4，最后回到 EP.82 的 AttnRes 残差底座。",
                    "希望这四集能帮你把学术界精巧的 Loop 论文，和 2026 年底工业界最真实的系统取舍彻底贯通，感谢收看！",
                ],
            },
        ],
    },
]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-audio", action="store_true")
    parser.add_argument("--only", nargs="*", help="Filter ep ids like ep79 ep80")
    args = parser.parse_args()
    for ep in EPISODES_79_82:
        if args.only and ep["id"] not in args.only:
            continue
        print(f"=== Building {ep['id']} ===", flush=True)
        build_episode(ep, reuse_audio=args.reuse_audio)
