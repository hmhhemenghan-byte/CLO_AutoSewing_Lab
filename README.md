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
  core_engine/（与具体 3D 软件解耦的核心引擎，Python 3.11+）
   ├── ingest/     多格式版片解析 → 统一中间表示 GarmentPatternIR
   ├── geometry/   拐角 / 刀口 / 省道 / 纱向提取 + M:N 缝合点动态规划切分
   ├── semantics/  VLM / GNN 版片部位语义识别 + 缝合对匹配 + .arr 锚点映射
   └── adapters/   输出标准 garment_assembly.json → 驱动各 3D 软件后端
        │
        ▼
  docs/schemas/garment_assembly.schema.json
        │
        ├──▶ clo_bridge/（CLO 内嵌 Python 3.7 轻量桥接脚本，纯标准库）
        └──▶ 未来扩展：Blender bpy / NvidiaWarp XPBD / Style3D 适配器
```

## 目录结构

```text
H:\CLO_AutoSewing_Lab
├── README.md
├── docs/
│   ├── RESEARCH_SUMMARY.md                  # 本机 CLO v2025 API 能力矩阵与调研结论
│   └── schemas/
│       └── garment_assembly.schema.json     # 解耦中间协议（JSON Schema 2020-12）
├── clo_bridge/
│   ├── README.md                            # Phase 0 运行手册（中文）
│   ├── phase0_probe_scene.py                # Gate 0 & Gate 1a：权限与真实 JSON Schema 探针
│   └── phase0_test_auto_sew_and_arrange.py  # Gate 1b：双片预拆点 + 摆放 + 缝合 + 模拟端到端测试
├── core_engine/                             # 软件无关的核心算法骨架（Phase 1 实现）
│   ├── ir/models.py                         # GarmentAssembly 数据模型与运行时校验
│   ├── ingest/
│   ├── geometry/
│   ├── semantics/
│   └── adapters/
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

# 单件自动缝合（支持 .json / .dxf / .svg / .pdf / .ai，自动生成诊断叠加图 *_diagnostic.png）
uv run python -m core_engine.pipeline --input <版片文件> --output-dir <输出目录> --category auto --vlm-provider rules

# 批量处理整个文件夹（自动隔离单文件错误并生成 batch_summary.json / batch_summary.md）
uv run python -m core_engine.batch --input-dir <输入目录> --output-dir <输出目录> --category auto --vlm-provider rules

# 编译检查全部脚本（含 CLO 桥接脚本）
uv run python -m py_compile clo_bridge/phase0_probe_scene.py clo_bridge/phase0_test_auto_sew_and_arrange.py clo_bridge/phase0_test_import_json_freesew.py clo_bridge/auto_sew_bridge.py clo_bridge/run_auto_sew_in_clo.py core_engine/ir/models.py
```

## VLM 语义分类配置（可选）

默认离线运行（`--vlm-provider rules`），无需 API Key。如需启用在线多模态模型消歧（前后片/左右袖/领片等），通过环境变量配置（切勿写入代码或 Git）：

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
