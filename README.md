# CLO_AutoSewing_Lab

面向 **CLO 3D（v2025.0.128）** 的解耦式「自动摆布料点 + 自动识别缝合点 + 自动缝合」研发项目。

## 项目定位

1. **目标 1（内部提效工具）**：导入版片后，在 CLO 3D 中自动完成 3D 布料点摆放、缝合点切分与缝合线生成，减少人工拖点工作量，保留人工微调与真实面料物理模拟能力。
2. **目标 2（可分发插件/产品）**：核心算法引擎与 CLO 3D 适配层彻底解耦，通过统一 CLI、`autosew_config.json` 持久化配置与本地 Web 工作台实现产品化交付，后续可扩展至 Blender / NvidiaWarp / Style3D 等其他后端。

## 整体架构

```text
输入源（AAMA/ASTM DXF | CLO 场景 .zpac/.zprj/.json | SVG/PDF/AI 矢量版片）
        │
        ▼
  core_engine/（与具体 3D 软件解耦的核心引擎，Python >=3.11 / 3.12）
   ├── ingest/     多格式版片解析（CLO JSON / DXF / SVG / PDF / AI）→ 统一中间表示 GarmentPatternIR
   ├── geometry/   拐角 / 刀口 / 省道 / 纱向提取 + 神经引导 M:N 动态规划切分（含跨 1.0/0.0 环绕边界）
   ├── semantics/  规则 / VLM / PanelRoleNet 版片语义识别 + 神经-符号融合缝合匹配 + 110 点 .arr 映射
   ├── physics/    3D 悬垂前物理预检（扭转 / 跨体拉伸 / 法线翻转 / 长度失配 / 孤立片）与自动修复引擎
   ├── ml/         24-D 边界几何特征 + EdgeSeamGNN / PanelRoleNet (ONNX) + Eq. 6 多边解码 + 主动学习重训
   ├── adapters/   输出无损 CLO PatternJSON 与标准 garment_assembly.json → 驱动各 3D 软件后端
   ├── config.py   autosew_config.json（v1.0.0）持久化配置、模式同步与环境变量优先级解析
   ├── doctor.py   clo_bridge / ONNX / Ollama / GPU 环境自检（autosew doctor）
   └── cli.py      统一 CLI 入口（autosew run / batch / ui / doctor / config / retrain）
        │
        ▼
  docs/schemas/garment_assembly.schema.json
        │
        ├──▶ web_ui/（本地离线可视化交互审查与主动学习工作台，纯标准库 ThreadingHTTPServer）
        ├──▶ clo_bridge/（CLO 内嵌 Python 3.7.9 轻量桥接脚本，纯标准库）
        └──▶ 未来扩展：Blender bpy / NvidiaWarp XPBD / Style3D 适配器
```

## 目录结构

```text
H:\CLO_AutoSewing_Lab
├── README.md
├── pyproject.toml                           # 包元数据与 CLI scripts（autosew / autosew-ui / autosew-batch / autosew-pipeline）
├── launch_autosew.bat                       # Windows 一键启动脚本（保留调用方工作目录，默认启动 Web UI）
├── docs/
│   ├── RESEARCH_SUMMARY.md                  # 本机 CLO v2025 API 能力矩阵与调研结论
│   ├── AUTOSEW_AUDIT.md                     # RenderZone-URJC/AutoSew (WACV 2026) 架构调研报告
│   └── schemas/
│       └── garment_assembly.schema.json     # 解耦中间协议（JSON Schema 2020-12）
├── clo_bridge/                              # 严格 Python 3.7.9 纯标准库（不依赖 core_engine / web_ui）
│   ├── README.md                            # Phase 0 与 Live-Sync 运行手册（中文）
│   ├── auto_sew_bridge.py                   # 场景导出/回导/回滚、配置读取与外部核心引擎子进程调度
│   ├── live_sync_bridge.py                  # Web UI ↔ CLO 文件夹监听/队列消费/备份回滚桥接
│   ├── run_auto_sew_in_clo.py               # CLO 3D 拖入式一键自动缝合入口（读取 autosew_config.json 与环境变量）
│   ├── run_live_sync_in_clo.py              # CLO 3D 拖入式 Live-Sync 收件箱同步入口
│   ├── phase0_probe_scene.py                # Gate 0 & Gate 1a：权限与真实 JSON Schema 探针
│   ├── phase0_test_auto_sew_and_arrange.py  # Gate 1b：双片预拆点 + 摆放 + 缝合 + 模拟端到端测试
│   └── phase0_test_import_json_freesew.py   # FreeSew PatternJSON 导入测试
├── scripts/
│   └── build_release.py                     # 独立可分发压缩包构建、清单 SHA-256 与自检工具
├── core_engine/                             # 软件无关的核心算法引擎
│   ├── ir/                                  # GarmentAssembly 数据模型、扩展上下文与运行时校验
│   ├── ingest/                              # CLO PatternJSON / DXF / SVG / PDF / AI 解析器
│   ├── geometry/                            # 曲率 / 刀口 / 省道提取、M:N DP 对齐与神经分割点预测
│   ├── semantics/                           # 语义分类（规则/VLM/ONNX）、神经-符号 SeamMatcher、110 安排点映射
│   ├── physics/                             # 3D 悬垂前物理预检与自动修复引擎
│   ├── ml/                                  # 24-D 特征、Eq. 6 解码与校准、ONNX 推理、FeedbackStore 与 retrain.py
│   ├── adapters/                            # 无损 CLO PatternJSON 与 garment_assembly.json 导出
│   ├── config.py                            # 持久化配置 autosew_config.json 与优先级解析
│   ├── doctor.py                            # 环境、CLO 桥接、ONNX、Ollama、GPU 诊断自检
│   ├── cli.py                               # 统一 CLI（autosew）
│   ├── pipeline.py                          # 单件端到端流水线（autosew-pipeline）
│   └── batch.py                             # 多文件批量处理与汇总报告（autosew-batch）
├── web_ui/                                  # 本地离线可视化审查与主动学习工作台
│   ├── server.py                            # 纯标准库 ThreadingHTTPServer (127.0.0.1:8765)（autosew-ui）
│   ├── session_store.py                     # 线程安全会话管理、原子回滚、实时物理修复与反馈记录
│   └── static/index.html                    # 零外链暗色 CAD SVG 交互界面
├── models/                                  # ONNX 权重（本地离线推理）与训练元数据
│   ├── panel_role_labels.json               # PanelRoleNet 15 类规范部位标签
│   └── training_report.json                 # GPU 训练指标与 ONNX 导出校验报告
└── data/
    └── arrangement_priors/
        └── default_avatar_roles.json        # 通用服装部位 → 人台安排点先验映射表
```

## 快速开始（`launch_autosew.bat` 与统一 CLI）

### 1. 安装与环境初始化（`uv` + Python 3.12）

`core_engine/` 使用 **`uv`** 管理独立的 Python 3.12 虚拟环境（`.venv/` + `uv.lock`），与 CLO 3D 内嵌 Python 3.7.9 完全隔离：

```powershell
# 同步依赖并创建 .venv
uv sync --python 3.12

# 离线可编辑安装 CLI 入口（在 .venv/Scripts/ 生成 autosew.exe 等可执行命令）
uv pip install --no-build-isolation --no-deps -e .

# 运行单元测试
uv run pytest -v
```

### 2. Windows 一键启动器（`launch_autosew.bat`）

`launch_autosew.bat` 会自动优先使用 `.venv\Scripts\python.exe`（回退 `uv run` / 系统 `python`），**保留调用方当前工作目录**（使相对 `--input` 路径正确解析），并将核心返回码原样传递：

```powershell
# 无参数默认启动本地 Web UI 工作台（等价于 autosew ui；加 --open-browser 自动打开浏览器）
.\launch_autosew.bat
.\launch_autosew.bat ui --port 8765 --open-browser

# 运行环境诊断自检
.\launch_autosew.bat doctor
.\launch_autosew.bat doctor --json

# 透传任意 autosew 子命令（run / batch / config / retrain）
.\launch_autosew.bat run --input .\samples\tee.dxf --output-dir .\out --neural
.\launch_autosew.bat --help
```

### 3. CLI 入口命令

安装后可直接通过 `.venv\Scripts\` 下的控制台脚本（或 `uv run autosew ...`）调用：

| 命令 | 对应模块 | 用途说明 |
| :--- | :--- | :--- |
| `autosew` | `core_engine.cli:main` | 统一 CLI，提供 `run` / `batch` / `ui` / `doctor` / `config` / `retrain` 子命令 |
| `autosew-ui` | `web_ui.server:main` | 启动本地 Web UI 工作台（`127.0.0.1:8765`） |
| `autosew-batch` | `core_engine.batch:main` | 目录级批量自动缝合与汇总报告生成 |
| `autosew-pipeline` | `core_engine.pipeline:main` | 单件端到端流水线 CLI（使用纯参数默认值，不读取全局 `autosew_config.json`） |

常用示例：

```powershell
# 1) 环境诊断：检查 clo_bridge(Py 3.7)、ONNX 模型与 CPU 推理、Ollama 服务/模型、PyTorch GPU
autosew doctor
autosew doctor --json
autosew doctor --strict   # 将 warn 视为非零退出码 1

# 2) 单件自动缝合（run/batch/ui 未传对应参数时自动继承 autosew_config.json 默认值）
autosew run --input <版片文件> --output-dir <输出目录> --category auto --mode rules
autosew run --input <版片文件> --output-dir <输出目录> --neural
autosew run --input <版片文件> --output-dir <输出目录> --vlm-provider neural --seam-scorer onnx
autosew run --input <版片文件> --output-dir <输出目录> --mode ollama
autosew run --input <版片文件> --output-dir <输出目录> --no-auto-repair --no-diagnostic

# 3) 批量处理（支持 --mode / --neural / --vlm-provider / --seam-scorer / --no-auto-repair / --recursive）
autosew batch --input-dir <输入目录> --output-dir <输出目录> --recursive --neural

# 4) 启动 Web UI 工作台并预加载版片
autosew ui --port 8765 --open-file <版片文件> --open-browser

# 5) 查看/修改/重置持久化配置 autosew_config.json
autosew config show
autosew config set --mode neural --category top
autosew config set --mode ollama --ollama-model qwen2.5vl:7b --ollama-keep-alive 0
autosew config reset

# 6) 使用版师反馈记录进行增量重训或全量训练
autosew retrain --mode feedback --epochs 5
autosew retrain --mode full --epochs 25
```

> 也可继续使用 `uv run python -m core_engine.pipeline`、`uv run python -m core_engine.batch`、`uv run python -m web_ui.server`、`uv run python -m core_engine.doctor` 直接运行模块；全量语法编译检查：
> ```powershell
> uv run python -m py_compile clo_bridge/phase0_probe_scene.py clo_bridge/phase0_test_auto_sew_and_arrange.py clo_bridge/phase0_test_import_json_freesew.py clo_bridge/auto_sew_bridge.py clo_bridge/run_auto_sew_in_clo.py core_engine/pipeline.py core_engine/cli.py core_engine/config.py core_engine/doctor.py web_ui/server.py
> ```

## `autosew_config.json` 配置与模式选择

`core_engine/config.py` 定义了跨 CLI、Web UI 与 CLO 3D 桥接层的统一配置文件 **`autosew_config.json`**（Schema `1.0.0`，已在 `.gitignore` 中忽略本地运行配置）。

### 1. 模式预设（`mode`）

| `mode` | 默认 `vlm_provider` | 默认 `seam_scorer` | 默认 `neural` | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `"rules"` | `"rules"` | `"rules"` | `false` | 纯离线几何规则基线，零模型依赖 |
| `"neural"` | `"neural"` | `"onnx"` | `true` | 本地 ONNX 神经推理（`PanelRoleNet` + `EdgeSeamGNN` + 神经-符号 M:N 融合） |
| `"ollama"` | `"ollama"` | `"rules"`（可显式覆写为 `"onnx"`） | `false` | 本地 Ollama 多模态 VLM 语义识别（默认 `qwen2.5vl:7b`） |

### 2. 配置文件路径与解析优先级

- **配置文件查找顺序**：显式 `--config` / `config_path` 参数 → 环境变量 `CLO_AUTOSEW_CONFIG` → `<repo_root>/autosew_config.json` → `~/.clo_autosew/autosew_config.json`。
- **运行时参数优先级（从高到低）**：
  1. 显式函数参数 / CLI 命令行标志（`--mode`、`--neural`、`--vlm-provider`、`--seam-scorer`、`--no-auto-repair`、`--category`）
  2. 环境变量（`CLO_AUTOSEW_MODE`、`CLO_AUTOSEW_NEURAL`、`CLO_AUTOSEW_VLM_PROVIDER`、`CLO_AUTOSEW_SEAM_SCORER`、`CLO_AUTOSEW_AUTO_REPAIR`、`CLO_AUTOSEW_CATEGORY`、`CLO_AUTOSEW_SIMULATE_STEPS`、`CLO_AUTOSEW_OUTPUT_DIR`、`CLO_AUTOSEW_INPUT_PATH`）
  3. 持久化配置文件 `autosew_config.json`
  4. 内置默认值（`mode="rules"`、`category="auto"`、`vlm_provider="rules"`、`seam_scorer="rules"`、`neural=false`、`auto_repair=true`、`simulate_steps=50`）
- **模式联动与 Ollama 配置透传**：切换 `mode` 时会自动同步对应的 `vlm_provider`、`seam_scorer`、`neural`（除非同次调用显式传入覆写字段）。启用 `ollama` 时，`ollama_base_url`、`ollama_model`、`ollama_keep_alive` 会在对应环境变量 `CLO_OLLAMA_*` 未设置时自动注入。
- **库接口兼容性**：直接调用 Python API `core_engine.pipeline.run_auto_sewing_pipeline(...)` 时保持原有默认参数（`vlm_provider=None` → `"rules"`，`seam_scorer="rules"`，`auto_repair=True`），不会隐式读取全局 `autosew_config.json`。

### 3. `autosew_config.json` 完整 Schema（`v1.0.0`）

```json
{
  "schema_version": "1.0.0",
  "mode": "rules",
  "category": "auto",
  "vlm_provider": "rules",
  "seam_scorer": "rules",
  "neural": false,
  "auto_repair": true,
  "simulate_steps": 50,
  "render_diagnostic": true,
  "ollama_base_url": "http://127.0.0.1:11434/v1",
  "ollama_model": "qwen2.5vl:7b",
  "ollama_keep_alive": null,
  "web_ui_host": "127.0.0.1",
  "web_ui_port": 8765,
  "feedback_jsonl_path": "data/feedback/corrections.jsonl"
}
```

## Phase 5 神经-符号融合与 M:N 多边缝合解码

### 1. 神经-符号融合管线（`--neural` / `--seam-scorer onnx|sinkhorn`）

在 `core_engine/pipeline.py`、`core_engine/semantics/seam_matcher.py` 与 `core_engine/ml/neural_matcher.py` 中，启用 `--neural`（等价于 `--vlm-provider neural --seam-scorer onnx`）或 `--seam-scorer onnx|sinkhorn` 时，不再绕过 `SeamMatcher`，而是执行完整的**神经-符号融合匹配**：

1. **符号省道与省道边掩码**：先提取并生成边界 V 型省道与内部省道（`FoldSpec(angle=0)`），并在神经打分与组合解码前掩码排除所有省道边，防止外轮廓缝合线抢占省道边。
2. **表布/里布隔离（Shell / Lining Partition）**：隔离 `shell` 与 `lining*` 版片，仅允许同侧领口挂面（`lining_front <-> bodice_front`、`lining_back <-> bodice_back`）跨层缝合。
3. **AutoSew Eq. 6 对称化多边解码（`decode_eq6_candidates`）**：
   - 全装配图边矩阵对称化：$P' = \frac{1}{2}(P + P^\top)$（`symmetrize_probability_matrix`，对角清零并保留 per-row dustbin 松弛度 $d_j = \max(0, 1 - \sum_i P'_{i,j})$）。
   - 除主匹配 $i^*$（需高于 `DEFAULT_PRIMARY_THRESHOLD = 0.35` 且击败 dustbin 门限 `0.65 * d_j`）外，保留所有满足 `DEFAULT_MULTI_EDGE_THRESHOLD = 0.40`（$\tau_{\text{multi}}=0.40$）的多边候选，并支持片内自缝（如袖底、袖口、裹身裙）。
   - 原有 1:1 严格不重叠接口 `NeuralSeamMatcher.score_assembly(...)` 与 `match_assembly(...)` 保持完全向后兼容。
4. **未切分复合边 1:N / M:N 恢复与神经引导 DP 切分**：
   - 当单片未切分复合边（如整片袖山 `sleeve_cap` → 前后袖笼、整片领圈 `collar` → 前后领窝、整片腰头 `waistband` → 四片裤腰）的长度与多个目标边之和匹配且切分重打分通过时，自动恢复复合候选组。
   - `predict_neural_split_points` / `predict_neural_split_assignment`（`core_engine/geometry/segmentation.py`）支持 **`wraps_origin=True` 跨 `1.0 / 0.0` 原点边界展开切分**、15 mm 内刀口/曲率极值锚点吸附，以及基于目标排列与 `pair_score_fn` 的神经引导切分；`dp_match_intervals` 新增可选 `pair_cost_fn` 与 `w_neural=0.45` 神经代价项。
   - 依据部位语义分配折叠角（领片/袖口/腰头/挂面/省道为 `angle=0`，常规缝合为 `angle=180`），并在 `*_report.json` 的 `neural_models_used` 中记录 `"neuro_symbolic_fusion": true` 与 `"multi_edge_groups"`。
5. **神经置信度校准（`calibrate_seam_confidence`）**：
   - 结合 Sinkhorn dustbin 相对似然比、`effective_prob = max(raw_prob, rescore_prob)`、长度误差与语义兼容先验，将神经原始概率校准至 `[0.0, 0.99]`，使有效 1:1 与 1:N/M:N 缝合线正确落入置信度分级（`high >= 0.80`、`medium >= 0.60`、`low < 0.60`）。

### 2. ONNX 模型与主动学习增量重训（`core_engine/ml/retrain.py`）

- **预训练离线 ONNX 模型**（基于 GarmentCodeData v2 1,270 件真实版片 + 400 件参数化 CLO 版片在 RTX 5070 Ti GPU 训练导出，二进制权重默认不提交 Git，见 `.gitignore`）：
  - **`EdgeSeamGNN`**（`models/seam_gnn.onnx`，~2.96 MB，CPU ~3.1 ms）：5 层循环 GraphSAGE + 4-head 交叉注意力 + 可学习 dustbin Sinkhorn 最优传输；验证集 **F1 = 0.9572**（真实 GarmentCodeData 子集 **F1 = 0.9649**，ROC-AUC = **0.9998**）。
  - **`PanelRoleNet`**（`models/panel_role.onnx`，~1.01 MB，CPU ~0.13 ms）：48-D 弧长采样纯几何特征分类（15 类规范部位），验证集 **Top-1 = 84.32%** / **Top-3 = 97.62%** / **Macro-F1 = 85.27%**。
- **增量反馈重训（`retrain_from_feedback` & `RetrainJobManager`）**：
  - 从 `FeedbackStore`（`data/feedback/corrections.jsonl`）读取 `FeedbackRecord.edge_features` 与 `labeled_pairs`，**完整重建面板对循环图 `(va, vb, gt, valid_pair)`** 微调 `EdgeSeamGNN`（同时导出 `.npz` 统计）。
  - **生产权重保护**：当 `models/` 中不存在基础 `.pt` 检查点（`models/seam_gnn.pt`）且未指定隔离的 `output_models_dir` 时，绝不会用随机初始化权重覆盖生产 `models/seam_gnn.onnx`，而是安全输出至侧车文件 `models/seam_gnn_feedback.onnx`；写入前执行 ONNX checker、CPU ONNXRuntime 形状/有限值校验、非回退检查及 `.bak` 备份原子替换。
  - `RetrainJobManager` 提供单飞并发互斥锁（运行中再次触发返回 HTTP `409 Conflict`）。

## CLO 3D 桥接配置与安全约束（`clo_bridge/`）

### 1. 拖入式一键自动缝合（`clo_bridge/run_auto_sew_in_clo.py`）

在 CLO Standalone 中打开服装场景后，直接将 `clo_bridge/run_auto_sew_in_clo.py` 拖入 CLO 视口（或通过 `Edit > Python Script` 执行），即可完成场景导出备份、外部 Python 3.12+ 核心引擎计算、错误自动回滚、无损 PatternJSON 导回与布料模拟，并将产物写入 `clo_runs/run_<timestamp>/`。

- **配置透传**：`run_auto_sew_in_clo.py` 调用 `auto_sew_bridge.resolve_bridge_options(...)` 读取 `autosew_config.json` 与 `CLO_AUTOSEW_*` 环境变量，并透传 `--mode` / `--neural` / `--vlm-provider` / `--seam-scorer` / `--no-auto-repair` / `--category` 至 `core_engine.pipeline`。
- **Ollama 支持与超时**：当 `vlm_provider == "ollama"` 时，自动转发 `CLO_OLLAMA_BASE_URL`、`CLO_OLLAMA_MODEL`、`CLO_OLLAMA_KEEP_ALIVE`（仅在未预先设置环境变量时生效），默认子进程超时由 `120s` 自动放宽至 `180s` 以容忍模型冷启动加载。
- **反馈摘要**：`one_click_auto_sew` 读取 `*_report.json` 中的 `physics_audit` 与 `neural_models_used`，在返回字典与 CLO `DisplayMessageBox` 弹窗中展示运行模式与物理预检分数（如 `Mode: neural/onnx | Physics: 0.96 [PASS]`）。

### 2. 硬性兼容性与只读安全规范

- **Python 3.7.9 纯标准库约束**：`clo_bridge/*.py` 严格仅使用 Python 3.7.9 语法与标准库（加 CLO 运行时内置模块 `pattern_api`、`utility_api` 等），不导入 `core_engine` 或 `web_ui`，禁止 `from __future__ import annotations`、PEP 585/604 类型标注、海象运算符 `:=` 等 3.8+ 特性。
- **CLO 安装目录严格只读**：`H:\Program Files\CLO Standalone OnlineAuth` 目录始终保持**严格只读**，除 `doctor.py` 中对可执行文件存在性的只读探测外，任何代码、测试或脚本均不得向该目录写入、复制、修改或删除文件。

## Web UI 工作台（`web_ui/`）与 REST API

运行 `autosew ui` 或 `.\launch_autosew.bat` 启动零外链暗色 CAD SVG 交互工作台（默认 `http://127.0.0.1:8765`）：

1. **顶部模式选择器与持久化保存**：
   - 推理模式下拉框（`#mode-select`）：切换 `Rules (Offline)`、`ONNX Neural (EdgeSeamGNN + PanelRoleNet)`、`Ollama VLM (qwen2.5vl:7b)`。
   - `Auto-Repair` 开关（`#chk-auto-repair`）控制导入分析时是否自动运行 3D 物理修复。
   - `Save Default` 按钮（`#btn-save-config`）将当前模式、类别与修复开关保存至 `autosew_config.json`。
2. **右侧 `Physics Audit` 实时修复面板**：
   - 实时展示 `before_score -> after_score`、`PASSED` / `ISSUES` 状态徽章、`repairs_applied` 已执行修复列表及 `remaining_issues`（含 `code`、`severity`、`message`、`suggested_fix`）。
   - 点击 **`Run Auto-Repair`**（`#btn-run-repair`）可对当前已加载（含人工编辑后）的会话实时触发 `auto_repair_assembly`，刷新得分、缝合线与无损 CLO PatternJSON（保持原始 `before_score` 可追溯）。
3. **主动学习反馈与模型重训面板（`Active Learning & ML`）**：
   - 在画布/检查器完成版片部位、110 安排点或缝合线（翻转方向/折叠角/删除）人工修正后，可填写可选备注（`#feedback-notes`），点击 **`Save Correction to Feedback Store`**（`#btn-save-feedback`）将结构化差异追加写入 `FeedbackStore`。
   - 点击 **`Retrain Models`**（`#btn-retrain`）异步触发 `POST /api/ml/retrain`，并实时轮询训练状态、图数量及前后 F1/Loss 指标。

### 新增与扩展 REST API 端点（`web_ui/server.py`）

| 方法与路径 | 说明 |
| :--- | :--- |
| `POST /api/analyze` | 上传或加载本地版片；支持可选字段/查询参数 `mode`、`vlm_provider`、`seam_scorer`、`neural`、`auto_repair`、`category` |
| `POST /api/sessions/<id>/repair` | 对指定会话运行 `repair_session` 并返回更新后的会话状态与 `physics_audit` |
| `POST /api/sessions/<id>/feedback` | 保存版师人工修正差异到 `FeedbackStore`（校验可选 `{ "notes": string\|null }`），返回汇总与 `total_feedback_records` |
| `POST /api/ml/retrain` | 触发反馈微调或全量重训（`mode: "feedback"\|"full"`、`epochs: 1..200`、`background: true\|false`）；并发运行返回 `409 Conflict` |
| `GET /api/ml/retrain/<job_id>` | 查询重训任务状态（`queued \| running \| succeeded \| skipped \| failed`）与指标 |
| `GET /api/ml/status` | 查询 `feedback_record_count`、ONNX 权重存在状态、`training_report` 摘要及最近重训任务 |
| `GET /api/config` & `PUT /api/config` | 读取与按白名单更新持久化 `autosew_config.json`（自动同步 `mode` 联动字段，非法键返回 `400 Bad Request`） |

## Phase 6 升级能力（Set-Transformer、3D XPBD 预悬垂、Web UI v2、Live-Sync 与分发打包）

1. **全衣上下文 Set-Transformer 与热启动增量微调（`core_engine/ml/`）**：
   - `PanelRoleNet` 升级为跨版片无位置编码 Set-Transformer（保持 `(N, 48) -> (N, 15)` ONNX 契约不变），结合 `M-E.GarmentCodeData` 多边合并增强与扩展数据集训练；同时导出 `.onnx` 推理权重与 `.pt` 基础检查点，使 `retrain_from_feedback(mode="feedback")` 支持从基础 `.pt` 热启动增量微调（同时在无 `.pt` 时保留生产保护机制）。
2. **向量化 3D XPBD 预悬垂仿真校验（`core_engine/physics/xpbd_drape.py`）**：
   - 对 2D 版片做轮廓一致三角剖分，结合 110 点人台代理胶囊体碰撞与缝合线弹簧约束执行全向量化 NumPy XPBD 预悬垂，确定性检测 `DRAPE_EXPLOSION`、`BODY_CLIPPING`、`SEAM_STRAIN_SPIKE` 与 `GRAVITY_DROP`，并联动 `auto_repair_assembly` 在导入 CLO 前自动修复。
3. **Web UI v2 交互工作台（`web_ui/`）**：
   - 新增零外链离线 3D 预悬垂视口（`GET/POST /api/sessions/<id>/preview-3d`）、2D 缝合区间 `[fStart, fEnd]` 交互拖拽/数值编辑与新增缝合线（`POST /api/sessions/<id>/seams`）、批量处理面板（`POST /api/batch`、`GET /api/batch`），以及无 `torch` 环境下的只读推理优雅降级。
4. **CLO Live-Sync 实时同步桥接（`clo_bridge/live_sync_bridge.py` & `run_live_sync_in_clo.py`）**：
   - Web UI v2 点击 **`Push to CLO 3D`**（`POST /api/sessions/<id>/push-to-clo`）原子投递 `.pattern.json` 与 `.job.json` 至 `clo_live_sync/inbox/`（支持 `CLO_AUTOSEW_BRIDGE_DIR`）；CLO 内拖入 `clo_bridge/run_live_sync_in_clo.py` 即可按时间序消费队列、自动备份当前场景并在失败时回滚、输出 `processed/<job_id>.ack.json` 与 `heartbeat.json`（严格保持 Python 3.7.9 纯标准库与路径穿越隔离）。
5. **独立分发包构建器（`scripts/build_release.py`）**：
   - 一键打包可离线分发目录与 `.zip`（内置 `QUICKSTART_DESIGNER.md`、`RELEASE_MANIFEST.json` 全量 SHA-256 校验与 Python 3.7.9 AST 自检，自动剔除 `.venv/`、`.git/`、`data/datasets/`、`data/feedback/`、`clo_runs/`、`clo_live_sync/`）：
     ```powershell
     uv run python scripts/build_release.py --output-dir dist --version 0.6.0
     # 可选：同时附带 .pt 训练检查点
     uv run python scripts/build_release.py --output-dir dist --version 0.6.0 --include-checkpoints
     ```

## 外部 VLM 提供方环境变量（可选）

除纯本地 `rules`、`neural` 与 `ollama`（`CLO_OLLAMA_BASE_URL`、`CLO_OLLAMA_MODEL`、`CLO_OLLAMA_KEEP_ALIVE`）外，还支持云端多模态后端（切勿将真实密钥写入代码或提交至 Git）：

- **OpenAI 兼容接口（`--vlm-provider openai`）**：`CLO_VLM_API_KEY`（或 `OPENAI_API_KEY`）、`CLO_VLM_BASE_URL`（默认 `https://api.openai.com/v1`）、`CLO_VLM_MODEL`（默认 `gpt-4o-mini`）。
- **Gemini 接口（`--vlm-provider gemini`）**：`GEMINI_API_KEY`（或 `CLO_VLM_API_KEY`）、`CLO_VLM_MODEL`（默认 `gemini-2.5-flash`，密钥通过 `x-goog-api-key` 请求头传递）。

## Phase 0 运行态探针验证（CLO Standalone）

如需重新验证本机 CLO Standalone 环境权限或 JSON Schema 行为（详见 [clo_bridge/README.md](./clo_bridge/README.md)）：

1. 打开 `H:\Program Files\CLO Standalone OnlineAuth\CLO_Standalone_OnlineAuth_x64.exe`（仅运行加载，勿修改安装目录内任何文件）。
2. **探针读取**：打开带人台和服装的场景，拖入运行 `H:\CLO_AutoSewing_Lab\clo_bridge\phase0_probe_scene.py`。
3. **双片端到端测试**：新建仅包含默认人台的空场景，拖入运行 `H:\CLO_AutoSewing_Lab\clo_bridge\phase0_test_auto_sew_and_arrange.py`。
4. 诊断 JSON 自动写入 `H:\CLO_AutoSewing_Lab\phase0_output\`。
