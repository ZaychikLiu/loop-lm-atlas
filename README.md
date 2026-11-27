# Loop Language Models · 2026 Research Atlas & 82 集视频精讲

> **在线互动博客（GitHub Pages）**：https://zaychikliu.github.io/loop-lm-atlas/

本项目是一套开源、可离线运行的 **Loop Language Models（Looped Transformer / LoopLM / Recurrent Depth）** 交互式学习站点与中文视频课程全集，系统梳理 2018–2026 年循环深度大模型的理论根基、预训练缩放律、深度残差连接、动态早退与强化学习、连续隐式思维链、KV Cache 推理优化及工业界旗舰实践。

---

## 核心内容

- **82 集双模精讲课程（`EP.01` – `EP.82`）**：
  - **模式 A**：82 部 `1920×1080` 高清中文配音 MP4 精讲视频 + 5 幕时间轴章节跳转 + 同步逐字稿；支持 `1.0×`–`2.0×` 倍速、未看筛选、关键词检索、`localStorage` 断点续看与 `?ep=epXX` 链接分享。
  - **模式 B**：每集配有 5 幕可交互矢量课件（SVG/表格/拓扑切换），配合 410 段独立配音与同步字幕。
- **交互式架构原理与算力/显存账本（Roofline Sandbox）**：在线调节 `Standard` / `Looped` / `Loop + AttnRes`、循环轮数 $R \in [1, 8]$ 与 `Naive` / `Shared + SWA` / `Last-Loop` KV 策略，直观对照有效深度、物理参数占比、Per-Token FLOPs 与 KV 显存。
- **82 篇精选论文 + 23 篇深度博客 + 21 个开源项目/权重 + 7 道通关自测题**：支持分类标签、关键词检索（快捷键 `/`）、极简速通清单与个人打卡进度持久化。
- **FLA 19 个月一线社区脉络（2025-05 → 2026-11）**：五阶段演进、10 大核心路线交锋与 26 项架构黑话词典。

---

## 9 大课程轨道（共 82 集）

| 轨道 | 主题方向 | 集数 | 涵盖剧集 |
| :--- | :--- | :---: | :--- |
| **T1** | 综述与理论奠基 | 10 | `EP.01`–`03`, `EP.17`–`23` |
| **T2** | 稠密预训练与配方 | 11 | `EP.04`–`06`, `EP.08`, `10`, `12`, `14`–`16`, `24`–`25` |
| **T3** | Looped MoE 与扩展律 | 8 | `EP.07`, `09`, `11`, `13`, `EP.26`–`29` |
| **T4** | 深度残差与跨层连接 | 7 | `EP.30`–`36` |
| **T5** | 动态深度、早退与强化学习 | 7 | `EP.37`–`43` |
| **T6** | 隐式思维链、隐态解码与反馈 | 11 | `EP.44`–`54` |
| **T7** | 动力学机理、不动点与跨模态 | 13 | `EP.55`–`67` |
| **T8** | 推理加速、并行解码与 KV 压缩 | 11 | `EP.68`–`78` |
| **T9** | 工业发布与核心技术博客 | 4 | `EP.79`–`82` |

---

## 本地运行与构建

```bash
git clone https://github.com/ZaychikLiu/loop-lm-atlas.git
cd loop-lm-atlas

# 本地预览静态博客与 82 集视频课程
python3 -m http.server 8000
# 浏览器打开 http://localhost:8000
```

如需校验或重新生成视频与网页索引（Python 3 + Pillow + Edge-TTS + ffmpeg）：

```bash
python3 scripts/validate_specs.py --all
python3 scripts/build_all_videos.py
python3 scripts/sync_course_to_html.py
```

---

## 目录结构

```text
loop-lm-atlas/
├── index.html                  # 主交互博客（内嵌 82 集离线元数据与 Mode B 课件）
├── README.md                   # 项目说明与课程目录
├── LICENSE                     # MIT License
├── .nojekyll                   # 禁用 GitHub Pages Jekyll 解析
├── media/                      # 82 集 1080p MP4、410 段分幕 MP3 与 82 份 *_chapters.json
└── scripts/
    ├── loop_video_engine.py    # Edge-TTS + Pillow + ffmpeg 多进程视频渲染引擎
    ├── validate_specs.py       # 视频剧本结构与干跑校验器
    ├── build_all_videos.py     # 可断点续跑的视频并发渲染调度器
    ├── ep05_08_specs.py .. ep79_82_specs.py
    └── sync_course_to_html.py  # 将 82 集数据与剧集栏同步进 index.html
```

## License

MIT License © 2026 [Feiyang Liu](https://zaychikliu.github.io/)
