# Phase 0 运行手册（CLO 3D 内嵌 Python 3.7 探针）

本目录下的脚本**仅使用 Python 3.7 标准库**，专门用于在 CLO Standalone `v2025.0.128` 内实测 **Gate 0** 与 **Gate 1**。

所有输出文件统一写入：`H:\CLO_AutoSewing_Lab\phase0_output\`（已在 `.gitignore` 中忽略，不会污染 Git 仓库）。

## 脚本 1：`phase0_probe_scene.py`（Gate 0 & Gate 1a 只读探针）

**操作步骤**：
1. 打开 CLO Standalone。
2. 载入任意一个**已有人台和服装**的场景（推荐 CLO 自带的简单 T 恤或基础款 `.zprj`，不要用重要未保存稿件）。
3. 通过菜单 `Edit > Python Script` 选中并运行 `H:\CLO_AutoSewing_Lab\clo_bridge\phase0_probe_scene.py`（或者直接把该 `.py` 文件拖入 CLO 窗口）。
4. 等待弹出 `Phase 0 Probe Complete` 提示框。

**预期产出（位于 `phase0_output\`）**：
- `probe_report.json`：Python 版本、6 个 API 模块导入结果、CLO 版本、版片摘要与异常记录
- `pattern_0_info.json`：`GetPatternInformation(0)` 真实结构
- `pattern_input_info.json`：`GetPatternInputInformation()` 真实结构
- `exported_pattern.json`：`ExportPatternJSON` 真实结构
- `exported_scene.dxf`：`export_api.ExportDXF` 导出样例
- `arrangement_list.json`：当前人台所有安排点（`.arr`）名称与索引
- `arrangement_of_patterns.json`：各版片当前绑定的安排点
- `all_stitch_property.json`：场景所有缝合属性 JSON

## 脚本 2：`phase0_test_auto_sew_and_arrange.py`（Gate 1b 端到端测试）

**操作步骤**：
1. 在 CLO Standalone 中新建一个**空白项目**，并加载一个**默认 CLO 人台**（确保场景中**没有任何版片**）。
   - *安全保护*：如果检测到场景中已有版片，脚本会弹窗中止，绝不会覆盖或清空你的工作区。
2. 通过 `Edit > Python Script` 运行 `H:\CLO_AutoSewing_Lab\clo_bridge\phase0_test_auto_sew_and_arrange.py`。
3. 等待弹出 `Phase 0 E2E Test Complete` 提示框。

**脚本验证的内容**：
1. 调用 `CreatePatternWithPoints` 创建前后两片带**共线中点（缝合拆点）**的 6 顶点版片；
2. 探测 `GetLineLength`，验证 **CLO 坐标单位**（mm / cm / m）、**中点是否被合并**、以及 **`_lineIndex` 顺序**；
3. 查找人台安排点 `Body_Front_Center_3` 和 `Body_Back_Center_3`，调用 `SetArrangement` + `SetArrangementShapeStyle("Curved")` + `SetArrangementPosition` + `SetArrangementOrientation`；
4. 调用 `AddSeamlinePairGroup` 在 5 组对应边（含拆分后的上下侧缝）上建立缝合；
5. 调用 `ExportPatternJSON` 保存 `synthetic_2panel_exported.json`，观察新建版片/缝线/安排点如何序列化；
6. 调用 `utility_api.Simulate(50)` 验证自动模拟。

**预期产出**：
- `e2e_test_report.json`
- `synthetic_2panel_exported.json`

## 脚本 3：`phase0_test_import_json_freesew.py`（Gate 1c 自由缝合与安排点回写验证）

**操作步骤**：
1. 在 CLO Standalone 中新建一个**空白项目**，加载一个**默认 CLO 人台**（确保场景中**没有任何版片**）。
   - *安全保护*：同样带非空场景中止保护，绝不清空你的工作区。
2. 通过 `Edit > Python Script` 运行 `H:\CLO_AutoSewing_Lab\clo_bridge\phase0_test_import_json_freesew.py`。
3. 等待弹出 `Phase 0 Gate 1c (ImportPatternJSON Free-Sew) Complete` 提示框。

**脚本验证的内容**：
1. 不加任何中点顶点（保持 4 顶点矩形），仅通过 `ImportPatternJSON` 注入 `SeamLinePairGroupList[].PairList` 中的归一化周长区间 `LengthParam {fStart, fEnd}`（在侧缝中点 `0.361111` / `0.861111` 截断）；
2. 同时直接通过 `ArrangementPointDataMap` 指定 `Body_Front_Center_3` / `Body_Back_Center_3`，验证是否无需再单独调用 `SetArrangement`；
3. 回读版片边数（是否保持为 4 条未拆分的边）、缝合组数量、安排点绑定结果，并再导出 `test_freesew_roundtrip.json` 后执行 `Simulate(50)`。

**预期产出**：
- `test_freesew_input.json`
- `freesew_import_report.json`
- `test_freesew_roundtrip.json`

## 脚本 4：`run_auto_sew_in_clo.py`（Phase 2 一键拖入运行入口）

**日常提效用法**：
1. 在 CLO Standalone 中打开任意待缝合服装场景（人台需已加载）。
2. 直接将 `H:\CLO_AutoSewing_Lab\clo_bridge\run_auto_sew_in_clo.py` 拖入 CLO 窗口（或通过 `Edit > Python Script` 运行）。
3. 脚本会自动：
   - 将当前场景备份导出至 `H:\CLO_AutoSewing_Lab\clo_runs\run_<时间戳>\scene_backup.json`；
   - 子进程调用外部 Python 3.12+ `core_engine.pipeline` 计算缝合点区间、3D 安排点、缝合对与置信度分级；
   - 无损导回 `*_autosew_pattern.json`（失败时自动用 `scene_backup.json` 回滚）并执行 `Simulate(50)`；
   - 弹窗显示版片数、缝合组数、缝线置信度 `H/M/L` 与 `*_diagnostic.png` 预览图路径。

可选环境变量：`CLO_AUTOSEW_CATEGORY`（默认 `auto`）、`CLO_AUTOSEW_SIMULATE_STEPS`（默认 `50`）、`CLO_AUTOSEW_VLM_PROVIDER`（`rules`/`mock`/`openai`/`gemini`，默认 `rules`）、`CLO_AUTOSEW_OUTPUT_DIR`、`CLO_AUTOSEW_INPUT_PATH`。

## 脚本 5：`run_live_sync_in_clo.py` & `live_sync_bridge.py`（Phase 6 Web UI ↔ CLO 实时同步桥接）

**日常协作流程（Web UI v2 → CLO 3D `v2025.0.128`）**：
1. 在本地 Web UI v2（`autosew ui`）中交互审查、编辑缝合区间或运行 3D 预检修复后，点击顶部 **`Push to CLO 3D`** 按钮，队列文件会原子写入 `<repo>/clo_live_sync/inbox/`。
2. 在 CLO Standalone 中打开目标场景（确保人台已加载），将 `H:\CLO_AutoSewing_Lab\clo_bridge\run_live_sync_in_clo.py` 拖入 CLO 窗口（或通过 `Edit > Python Script` 运行）。
3. 脚本会自动：
   - 更新 `<bridge_dir>/heartbeat.json`（供 Web UI 实时展示连接与队列状态）；
   - 按 `created_at_utc` 顺序消费 `inbox/*.job.json`（强制校验 `pattern_json_filename` 仅允许纯文件名并自动隔离损坏任务，防止队列阻塞）；
   - 导入前自动备份当前 CLO 场景至 `backups/<job_id>_backup.json`，导入失败时自动回滚；
   - 导入成功后执行可选模拟，并将图案与状态回执归档至 `processed/<job_id>.ack.json`。

可选环境变量：
- `CLO_AUTOSEW_BRIDGE_DIR`：自定义同步目录（默认 `<repo>/clo_live_sync`，禁止指向只读 CLO 安装目录）；
- `CLO_AUTOSEW_BRIDGE_ONCE`：设为 `1` 时执行单次收件箱轮询并立即返回（默认行为）；
- `CLO_AUTOSEW_WATCH_SECONDS`：设置大于 `0` 的秒数（如 `10`），在指定窗口内持续轮询收件箱后返回 CLO 界面；
- `CLO_AUTOSEW_POLL_INTERVAL`：轮询间隔秒数（默认 `0.5`）。

## 常见问题排查

- **找不到 `Edit > Python Script` 菜单**：请检查菜单 `Script` / `Edit` / `File > Script`，或将 `.py` 文件直接拖入 CLO 2D/3D 视口；若 CLO 弹出授权/API Key 提示，说明当前 OnlineAuth 账号受限于脚本权限（Gate 0 拦截），请截图提示文字反馈。
- **报错找不到 `Body_Front_Center_3`**：可能是加载了自定义人台或未加载默认人台；先查看 `phase0_output\arrangement_list.json` 中的实际点名。
- **若运行后 3D 视口异常或布片飞掉**：不要慌，先记录结果，把 `phase0_output\e2e_test_report.json` 和截图发回即可——我们正是为了确认坐标单位、缝合方向与 `_lineIndex` 顺序！
