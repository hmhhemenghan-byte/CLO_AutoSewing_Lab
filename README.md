# CLO_AutoSewing_Lab

面向 **CLO 3D（v2025.0.128）** 的解耦式「自动摆布料点 + 自动识别缝合点 + 自动缝合」研发项目。

## 项目定位

1. **目标 1（内部提效工具）**：导入版片后，在 CLO 3D 中自动完成 3D 布料点摆放、缝合点切分与缝合线生成，减少人工拖点工作量，保留人工微调与真实面料物理模拟能力。
2. **目标 2（可分发插件/产品）**：核心算法引擎与 CLO 3D 适配层彻底解耦，后续可独立封装为插件/服务，并可扩展至 Blender / NvidiaWarp / Style3D 等其他后端。

## 整体架构

```text
输入源（AAMA/ASTM DXF | CLO 场景 .zpac/.zprj | AI/PDF 矢量版片）
        │
        ▼
  core_engine/（与具体 3D 软件解耦的核心引擎，Python 3.12）
   ├── ingest/     多格式版片解析（CLO JSON / DXF / SVG / PDF / AI）→ 统一中间表示 GarmentPatternIR
   ├── geometry/   拐角 / 刀口 / 省道 / 纱向提取 + M:N 缝合点动态规划切分
   ├── semantics/  VLM / 几何规则版片语义识别 + 缝合对匹配 + .arr 锚点映射 + 置信度分级与诊断图
   ├── physics/    3D 悬垂前物理预检（扭转 / 跨体拉伸 / 法线翻转 / 长度失配）与自动修复引擎
   ├── ml/         Tier-2 24维边界几何特征 + EdgeSeamGNN / PanelRoleNet (ONNX) 神经推理 + 训练管线 + 主动学习数据集
   └── adapters/   输出无损 CLO PatternJSON 与标准 garment_assembly.json → 驱动各 3D 软件后端
        │
        ▼
  docs/schemas/garment_assembly.schema.json
        │
        ├──▶ web_ui/（本地离线可视化交互审查与人工微调工作台，纯标准库 HTTP 服务）
        ├──▶ clo_bridge/（CLO 内嵌 Python 3.7 轻量桥接脚本，纯标准库）
        └──▶ 未来扩展：Blender bpy / NvidiaWarp XPBD / Style3D 适配器
```

## 目录结构

```text
H:\CLO_AutoSewing_Lab
├── README.md
├── docs/
│   ├── RESEARCH_SUMMARY.md                  # 本机 CLO v2025 API 能力矩阵与调研结论
│   ├── AUTOSEW_AUDIT.md                     # Phase 4: RenderZone-URJC/AutoSew (WACV 2026) 架构调研报告
│   └── schemas/
│       └── garment_assembly.schema.json     # 解耦中间协议（JSON Schema 2020-12）
├── clo_bridge/
│   ├── README.md                            # Phase 0 运行手册（中文）
│   ├── phase0_probe_scene.py                # Gate 0 & Gate 1a：权限与真实 JSON Schema 探针
│   └── phase0_test_auto_sew_and_arrange.py  # Gate 1b：双片预拆点 + 摆放 + 缝合 + 模拟端到端测试
├── core_engine/                             # 软件无关的核心算法引擎
│   ├── ir/                                  # GarmentAssembly 数据模型、扩展上下文与运行时校验
│   ├── ingest/                              # CLO PatternJSON / DXF / SVG / PDF / AI 解析器
│   ├── geometry/                            # 曲率 / 刀口 / 省道提取与 M:N 动态规划切分
│   ├── semantics/                           # 语义分类（规则/VLM）、缝合匹配、110 安排点映射与诊断图
│   ├── physics/                             # Phase 3: 3D 悬垂前物理预检与自动修复引擎
│   ├── ml/                                  # Phase 3/4: 24-D 特征、Sinkhorn/ONNX 神经打分/分类、PyTorch GPU 训练管线与主动学习日志
│   ├── adapters/                            # 无损 CLO PatternJSON 与 garment_assembly.json 导出
│   ├── pipeline.py                          # 单件端到端流水线与 CLI
│   └── batch.py                             # 多文件批量处理与汇总报告
├── web_ui/                                  # Phase 3: 本地离线可视化审查与人工微调工作台
│   ├── server.py                            # 纯标准库 ThreadingHTTPServer (127.0.0.1:8765)
│   ├── session_store.py                     # 线程安全会话管理、原子回滚与无损导出
│   └── static/index.html                    # 零外链暗色 CAD SVG 交互界面
└── data/
    └── arrangement_priors/
        └── default_avatar_roles.json        # 通用服装部位 → 人台安排点先验映射表
```

## 开发环境配置（`uv` + Python 3.12）

`core_engine/` 使用 **`uv`** 管理独立的 Python 3.12 虚拟环境（`.venv/` + `uv.lock`），与 CLO 3D 内嵌 Python 3.7 完全隔离：

```powershell
# 同步依赖并创建 .venv
uv sync --python 3.12

# 运行单元测试
uv run pytest -v

# 单件自动缝合（支持 .json / .dxf / .svg / .pdf / .ai，默认开启 3D 悬垂前物理自动修复并生成 *_diagnostic.png）
uv run python -m core_engine.pipeline --input <版片文件> --output-dir <输出目录> --category auto --vlm-provider rules

# Phase 4 本地神经 AI 推理（启用 panel_role.onnx + seam_gnn.onnx + 3D 物理自动修复）
uv run python -m core_engine.pipeline --input <版片文件> --output-dir <输出目录> --neural

# 单独组合神经版片分类 / ONNX 缝合打分 / 本地 Ollama 多模态模型
uv run python -m core_engine.pipeline --input <版片文件> --output-dir <输出目录> --vlm-provider neural --seam-scorer onnx
uv run python -m core_engine.pipeline --input <版片文件> --output-dir <输出目录> --vlm-provider ollama

# 在本机 RTX 5070 Ti GPU 上重新训练 EdgeSeamGNN + PanelRoleNet 并导出 ONNX 权重
uv run python -m core_engine.ml.train.train_and_export

# 如需仅做物理审计但不自动改写缝合/安排点，可附加 --no-auto-repair
uv run python -m core_engine.pipeline --input <版片文件> --output-dir <输出目录> --no-auto-repair

# 批量处理整个文件夹（自动隔离单文件错误并生成 batch_summary.json / batch_summary.md，亦支持 --neural / --vlm-provider ollama|neural）
uv run python -m core_engine.batch --input-dir <输入目录> --output-dir <输出目录> --category auto --vlm-provider rules

# 启动本地离线交互工作台（支持拖拽/上传版片、可视化审查、110 安排点切换、翻转/删除缝合线与无损导出）
uv run python -m web_ui.server --port 8765

# 启动工作台并自动预加载指定版片文件
uv run python -m web_ui.server --port 8765 --open-file <版片文件>

# 编译检查全部脚本（含 core_engine / web_ui / clo_bridge）
uv run python -m py_compile clo_bridge/phase0_probe_scene.py clo_bridge/phase0_test_auto_sew_and_arrange.py clo_bridge/phase0_test_import_json_freesew.py clo_bridge/auto_sew_bridge.py clo_bridge/run_auto_sew_in_clo.py core_engine/pipeline.py web_ui/server.py
```

## Phase 3 核心能力

1. **3D 悬垂前物理预检与自动修复（`core_engine/physics/`）**：
   - 将 2D 版片按 110 个 CLO 人台安排点参数投影到参数化 3D 人台代理体，自动检测 **缝合扭转（`SEAM_TWIST`）**、**跨体拉伸异常（`SEAM_STRETCH_SPIKE`）**、**版片法线朝内翻转（`PANEL_NORMAL_INVERTED`）**、**非抽褶长度失配（`SEAM_LENGTH_MISMATCH`）** 及 **孤立版片（`ORPHAN_PANEL`）**。
   - 默认集成在 `core_engine.pipeline`（`CLO3DAdapter().emit` 之前），可在不破坏 CLO 几何无损性的前提下自动翻转扭转缝合线、互换错位左右对称安排点、修正朝内法线，并在 `*_report.json` 中记录 `physics_audit`（`before_score` / `after_score` / `passed` / `repairs_applied` / `remaining_issues`）。可通过 `--no-auto-repair` 关闭自动改写仅保留审计。
2. **本地离线交互可视化工作台（`web_ui/`）**：
   - 运行 `uv run python -m web_ui.server --port 8765` 启动纯标准库本地服务（默认仅绑定 `127.0.0.1`，零外部 CDN 依赖）。
   - 支持上传或加载 `.json/.dxf/.svg/.pdf/.ai` 版片，在可缩放/平移的暗色 CAD SVG 画布中查看轮廓、刀口、省道、纱向与彩色缝合方向箭头；支持人工修改部位语义、在 110 个 CLO 安排点中搜索切换、翻转缝合方向、调整折叠角或删除错误缝合线，并一键导出无损 CLO PatternJSON。
3. **Tier-2 ML 24-D 特征提取、Sinkhorn/ONNX 打分与主动学习管线（`core_engine/ml/`）**：
   - `extract_interval_features_24d` 为每段版片边界提取固定顺序的 24 维几何特征，`build_pair_feature_matrix` 构建成对兼容特征张量。
   - `SinkhornGeometricScorer` 采用带 dustbin 松弛行列的对数域 Sinkhorn-Knopp 最优传输归一化，自然过滤领口/下摆等未缝合边；`OnnxSeamScorer` 支持通过 `onnxruntime` 加载自定义 ONNX 缝合打分模型。
   - `FeedbackStore` 将版师人工修正前后的差异无损追加到 `data/feedback/corrections.jsonl`（已在 `.gitignore` 中忽略本地数据），并可通过 `export_training_npz` 导出 `(X_pairs, X_edge_a, X_edge_b, y_labels)` 训练数据集。

## Phase 4 本地神经 AI 缝合与多模态推理

1. **RTX 5070 Ti GPU 训练与 ONNX 离线推理（`core_engine/ml/`）**：
   - 基于 **GarmentCodeData v2** 真实缝制版片（1,270 件真实数据 + 400 件参数化 CLO 版片，15,866 片版片，43,074 条真值缝合线）在本地 NVIDIA GeForce RTX 5070 Ti（Blackwell `sm_120`, CUDA 12.8）完成训练，并导出纯 CPU/GPU 毫秒级单文件 ONNX 权重（默认不提交大体积二进制权重至 Git，见 `.gitignore`）：
     - **`EdgeSeamGNN`**（`models/seam_gnn.onnx`，~2.96 MB，CPU 推理 ~3.1 ms）：参考 AutoSew（WACV 2026，详见 `docs/AUTOSEW_AUDIT.md`）5 层循环 GraphSAGE + 4-head 交叉注意力 + 可学习 dustbin Sinkhorn 最优传输，验证集 **F1 = 0.9572**（真实 GarmentCodeData 子集 **F1 = 0.9649**，ROC-AUC = **0.9998**）。
     - **`PanelRoleNet`**（`models/panel_role.onnx`，~1.01 MB，CPU 推理 ~0.13 ms）：基于弧长均匀采样的 48-D 纯几何特征（不依赖版片名称），15 类规范部位验证集 **Top-1 = 84.32%** / **Top-3 = 97.62%** / **Macro-F1 = 85.27%**。
   - **一键神经流水线**：`uv run python -m core_engine.pipeline --input <版片> --output-dir <目录> --neural`（等价于 `--vlm-provider neural --seam-scorer onnx` + 默认 3D 物理自动修复），并在 `*_report.json` 中记录 `neural_models_used`；若本地缺少 ONNX 权重，自动优雅回退至 `GeometryRuleClassifier` 与 `SinkhornGeometricScorer`。
   - **重训命令**：`uv run python -m core_engine.ml.train.train_and_export`（训练指标与 ONNX 误差校验写入 `models/training_report.json` 与 `models/panel_role_labels.json`）。
2. **本地离线 Ollama 多模态 VLM（`--vlm-provider ollama`）**：
   - 通过 `OllamaVLMClassifier` 直连本地 Ollama OpenAI 兼容接口（默认 `http://127.0.0.1:11434/v1`，默认模型 `qwen2.5vl:7b`，无需云端 API Key），支持环境变量 `CLO_OLLAMA_BASE_URL`、`CLO_OLLAMA_MODEL`、`CLO_OLLAMA_KEEP_ALIVE`（设为 `0` 可在单次推理后立即释放显存）。

## VLM 语义分类配置（可选）

默认离线运行（`--vlm-provider rules`），无需 API Key。如需启用本地神经模型、本地 Ollama 或在线多模态模型消歧（前后片/左右袖/领片等），可选以下后端（切勿将真实密钥写入代码或 Git）：

- **本地 ONNX 神经模型**：`--vlm-provider neural`（或一键 `--neural` 同时启用 `panel_role.onnx` + `seam_gnn.onnx`），纯本地零联网、无需密钥。
- **本地 Ollama 多模态 VLM**：启动本机 Ollama 并拉取 `qwen2.5vl:7b` 后运行 `--vlm-provider ollama`；可选环境变量 `CLO_OLLAMA_BASE_URL`（默认 `http://127.0.0.1:11434/v1`）、`CLO_OLLAMA_MODEL`（默认 `qwen2.5vl:7b`）、`CLO_OLLAMA_KEEP_ALIVE`（如 `0` 立即释放 VRAM）。
- **OpenAI 兼容接口**：`CLO_VLM_API_KEY`（或 `OPENAI_API_KEY`）、`CLO_VLM_BASE_URL`（可选，默认 `https://api.openai.com/v1`）、`CLO_VLM_MODEL`（可选，默认 `gpt-4o-mini`），运行时加 `--vlm-provider openai`。
- **Gemini 接口**：`GEMINI_API_KEY`（或 `CLO_VLM_API_KEY`）、`CLO_VLM_MODEL`（可选，默认 `gemini-2.5-flash`），运行时加 `--vlm-provider gemini`（密钥仅通过 `x-goog-api-key` 请求头传递）。

> **CLO 3D 一键运行**：打开服装场景后，直接把 `clo_bridge/run_auto_sew_in_clo.py` 拖入 CLO 窗口即可自动完成导出、核心引擎计算、无损导回与模拟，并在 `clo_runs/run_<timestamp>/` 下保存备份、报告与 `*_diagnostic.png` 预览图。

## 快速开始：运行 Phase 0 运行态验证（必做）

在正式开发核心算法前，请先在 **CLO Standalone** 中运行 `clo_bridge/` 下的两个探针脚本，验证 **Gate 0（脚本执行授权）** 和 **Gate 1（JSON Schema 与预拆点 `_lineIndex` 行为）**。

1. 打开 `H:\Program Files\CLO Standalone OnlineAuth\CLO_Standalone_OnlineAuth_x64.exe`。
2. **测试 1（探针读取）**：打开任意一个带人台和服装的场景（例如基础 T 恤），通过菜单 `Edit > Python Script`（或直接把 `.py` 拖入 CLO 窗口）运行：
   `H:\CLO_AutoSewing_Lab\clo_bridge\phase0_probe_scene.py`
3. **测试 2（端到端摆放与缝合）**：新建一个**仅包含默认人台、无任何版片**的空场景，运行：
   `H:\CLO_AutoSewing_Lab\clo_bridge\phase0_test_auto_sew_and_arrange.py`
4. 两个脚本都会把诊断 JSON 自动写入 `H:\CLO_AutoSewing_Lab\phase0_output\`。把该目录下的 JSON 结果发回，即可定死 Phase 1 的切点注入与解析方案。

详细说明与排障请见 [clo_bridge/README.md](./clo_bridge/README.md)。
