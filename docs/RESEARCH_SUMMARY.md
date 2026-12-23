# CLO 3D 自动缝合与缝合点识别调研总结

> 记录日期：2026-12-23
> 验证对象：`H:\Program Files\CLO Standalone OnlineAuth`（只读检视，版本 `v2025.0.128`）
> 验证来源：本地 `ApiStubFiles/*.pyi`、`CLOAPIInterface.dll` 导出表、`ChangeLog_CLO.txt` 与 2026 前沿论文文献。

## 1. 本机 CLO `v2025.0.128` API 能力矩阵

仅存在 6 个官方 API 模块：`pattern_api`、`utility_api`、`import_api`、`export_api`、`fabric_api`、`rest_api`（以及类型模块 `ApiTypes`）。

| 能力维度 | 已验证可用接口 | 已验证硬缺口 / 限制 | 工程绕行方案 |
| :--- | :--- | :--- | :--- |
| **2D 版片读取** | `GetPatternCount`、`GetPatternPieceName`、`GetPatternPieceArea`、`GetBoundingBoxOfPattern`、`GetLineLength`、`GetPatternInformation`、`GetPatternInputInformation`、`ExportPatternJSON`、`export_api.ExportDXF` | `pattern_api` **无刀口（Notch）读取接口**；`ExportPatternJSON` 结构无官方文档 | 优先直接解析源 **AAMA/ASTM DXF**（Layer 1/2/4/7/8/13/14/15）；CLO 场景内则通过 `ExportDXF` + `ExportPatternJSON` 结合读取 |
| **缝合点切分（M:N）** | `import_api.ImportDXF(..., ImportDxfOption)`、`ImportPatternJSON`、`CreatePatternWithPoints`、`CreateInternalShapeWithPoints` | **无 `AddPoint` / `SplitLine` API**；**无自由缝合（部分线段比例）API** | 在外部引擎预先计算缝合点并拆分轮廓为 1:1 离散线段：DXF 路径关闭 `m_bRemoveNonGradingPoints` / `m_bOptimizeAllCurvePoints`，或经 Phase 0 验证后走 `ImportPatternJSON` / `CreatePatternWithPoints` |
| **缝合线创建与属性** | `AddSeamlinePairGroup`（3 个重载：外↔外 / 外↔内 / 内↔内，返回 `bool`）、`GetSeamlinePairGroupListInPattern`、`GetSeamlinePairGroupCount`、`GetAllStitchProperty`、`SetPatternPieceElastic*` / `Shirring*` / `Seamtaping*` | **无 `DeleteSeamlinePairGroup`**、无编辑/反向缝合接口；无法设置缝线折角、缝合类型、张力及打褶折角 | 采用“缝前快照 / 重载干净版片再批量缝合”的事务模式；复杂打褶折角留作人工微调 |
| **3D 布料安排点（布料点）** | `GetArrangementList`、`GetArrangementOfPattern`、`SetArrangement(patIdx, arrIdx)`、`SetArrangementShapeStyle("Flat"\|"Curved")`、`SetArrangementPosition(idx, x, y, offset)`、`SetArrangementOrientation(idx, deg)`、`ReDrape3DArrangement`、`ResetClothArrangement` | 无任意 6-DoF 3D 变换矩阵接口；无创建/编辑 `.arr`/`.pan` 接口 | 基于带 `.arr` 安排点的人台，由算法预测部位语义并映射到离散 `.arr` 索引 + 偏移/角度 |
| **自动缝合与物理模拟** | `utility_api.Simulate(steps)`、`SetSimulationQuality`、`GetClothPositions`、`export_api.ExportOBJ` | 内置 `Marvelous::AutoSewingManager` 与 `Ui::DialogAutoArrangement` **未向 API 暴露** | 由外部引擎完全接管自动摆放与自动缝合决策，配合短步长 `Simulate()` 或离线 XPBD 预检纠错 |

> **运行环境约束**：CLO 内嵌 **Python 3.7**（`python37.dll` + `python37.zip`，无 `site-packages`，`#import site` 已注释）。因此 `clo_bridge/` 必须严格保持纯 Python 3.7 标准库兼容；重计算（`ezdxf`、`shapely`、VLM、PyTorch/ONNX、XPBD）放在外部 Python 3.11+ 服务中。

> **不可行路线（已排除）**：直接二进制改写 `.zpac`/`.zprj`/`.arr`/`.pan`（均含 16 字节自定义头与闭源专有二进制载荷）；Screen-space 鼠标拖拽 UI 自动化（受缩放、DPI、相机角度影响极脆弱）。

## 2. 2026 前沿算法基准

直接面向「原始 2D CAD 版片 → 缝合拓扑 + 3D 摆放」的代表性工作：

1. **AutoSew**（WACV 2026，`arXiv:2602.22052`）：GraphSAGE + 24 维几何边特征 + 可微最优传输（OT）。在合成数据集 GarmentCodeData 上达到约 **96% 边级 F1**、**73.3% 整衣完全无误**。纯几何在前后/左右对称歧义上易出错。
2. **SEDDI — Towards Automatic Digital Garment Assembly**（Oct 2026，`arXiv:2610.20651`）：段级 Transformer 支持 M:N 有序对应关系、折边、多层缝与 3D 摆放。在 **4,035 件真实工业专业版片** 上实现 **63.3%** 整衣缝合拓扑完全恢复、**66.2%** 全片摆放准确。
3. **Style3D — Learning-based Seam Correspondence Reconstruction**（Jul 2026，`arXiv:2607.21213`）：两阶段图学习（粗粒度部位与面板连接 → 细粒度边嵌入），支持 M:1、省道与曲线缝。

**工程现实结论**：仅靠纯几何或纯向量 ML，真实工业版片的整衣零修改率天花板约 63–66%。通过 **DXF 刀口/纱向特征 + VLM 语义消歧 + 预切分 1:1 离散边 + CLO 离散 `.arr` 锚点 + 物理模拟纠错闭环**，可分阶段达到：
- **Tier 1（MVP）**：几何规则 + 刀口 DP + VLM 语义分类 → 预计 50–65% 整衣零修改，大幅减少人工选点/拖点。
- **Tier 2（生产 ML）**：GarmentCodeData 预训练 + 500–2,000 套真实业务版片微调 → 预计 70–80% 整衣零修改。
- **Tier 3（物理闭环）**：NvidiaWarp-GarmentCode XPBD 预试穿与自动修复 → 预计 85–92%+ 可用通过率。

## 3. Phase 0 生死闸门（验收标准）

在投入 Phase 1 算法开发前，必须通过以下两项运行态验证：

- **Gate 0（权限闸门）**：CLO Standalone OnlineAuth 版本能否通过 `Edit > Python Script` 正常导入并调用 `pattern_api`、`utility_api`、`import_api`、`export_api`、`fabric_api`、`rest_api`、`ApiTypes`，无 API Key 或授权拦截弹窗。
- **Gate 1（契约与拆点保真闸门）**：
  - **Gate 1a**：实际捕获 `ExportPatternJSON`、`GetPatternInformation`、`GetPatternInputInformation`、`GetArrangementList`、`GetAllStitchProperty` 的真实 JSON Schema。
  - **Gate 1b**：确认通过 `CreatePatternWithPoints` 创建带**共线中点（缝合拆分点）**的矩形版片时，CLO 的实际坐标单位（mm/cm/m）、边数是否保留为 6、`_lineIndex` 顺序是否确定，以及 `SetArrangement*` + `AddSeamlinePairGroup` + `Simulate(50)` 是否完整跑通且返回成功。

## 4. Phase 0 实测记录（2026-12-23 ~ 2026-12-24）

- **Gate 0 — 已通过**：
  - CLO Standalone OnlineAuth `v2025.0.128`，内嵌 Python `3.7.9 (64-bit)`。
  - 7/7 官方 API 模块全部导入成功、0 报错、无授权拦截（`pattern_api`、`utility_api`、`import_api`、`export_api`、`fabric_api`、`rest_api`、`ApiTypes`）。
  - 证据：`phase0_output/probe_report.json`（空白默认项目 `Default_Modelist.zprj`，当时 0 版片 / 0 安排点）。
- **Gate 1b — 已通过（`e2e_test_report.json`）**：
  - **坐标单位实测确认**：**毫米（mm）**（`400.0` / `250.0` 原样保留）。
  - **共线拆点保留确认**：6 顶点矩形 `GetLineLength` 返回 **6 条独立边**（`400, 250, 250, 400, 250, 250`），共线中点未被合并，`_lineIndex` 严格按输入顺序从 `0` 递增。
  - **3D 安排点确认**：默认人台共返回 **110** 个安排点；`Body_Front_Center_3`（索引 `61`）、`Body_Back_Center_3`（索引 `44`）均成功执行 `SetArrangement`、`SetArrangementShapeStyle("Curved")`、`SetArrangementPosition(0, 50, 0)`、`SetArrangementOrientation(0)`。
    - *实测映射关系*：传入 `SetArrangementPosition(p_idx, 0, 50, 0)` 后，在导出的 `ArrangementPointDataMap` 中表现为 `fOffSetX: -0.5, fOffSetY: 0.0`——说明 `0..100` 线性映射到 `-0.5..+0.5`（`50` 为居中）。
  - **缝合与模拟确认**：`AddSeamlinePairGroup` `5/5` 全部返回 `True`；`utility_api.Simulate(50)` 返回 `True`，耗时 `0.604s`，全程 **0 报错**。
- **重大突破发现 — `ExportPatternJSON` 完整结构（`synthetic_2panel_exported.json`）**：
  - 虽然 `pattern_api` 本身没有自由缝合和折角写入 API，但 `ExportPatternJSON` 实际上完整暴露了：
    - **归一化周长自由缝合参数**：`SeamLinePairGroupList[].PairList[].First/Second` 包含 `ShapeID`、`LengthParam {fStart, fEnd}`（0.0~1.0 周长比例）与 `Direction`；
    - **折角与强度**：`FoldData {iAngle, iStrength}`、`bIsTurned`；
    - **结构与元数据**：`FabricList`、`GradingRuleTableList`、`PatternList`（含 `ShapeInfo.LineList`、`InternalLineList`、`NotchList`、`ButtonHeadList`、`ButtonHoleList`、`AnnotationList`、`ArrangementPointDataMap`）、`SymmetricDataList`、`InstanceDataList`。
- **Gate 1c — 已通过（`freesew_import_report.json` + `test_freesew_roundtrip.json`）**：
  - `ImportPatternJSON: True`，**未拆点的 4 顶点矩形导入后仍严格保持 4 条原始边**（`400, 500, 400, 500`），无任何破坏性拆点；
  - **5 条局部自由缝合线全部成功加载**（侧缝在 `0.361111` / `0.861111` 无顶点处截断），再导出时 `Name`、`FoldData {iAngle, iStrength}`、`LengthParam {fStart, fEnd}`、`Direction`、`ShapeID` 完整无损往返；
  - **自动 3D 安排点挂靠成功**：仅靠 JSON 内 `ArrangementPointDataMap` 即自动绑定 `Body_Front_Center_3` 与 `Body_Back_Center_3`（`Arrangements Applied: 2`），无需逐片调用 `SetArrangement`；
  - `utility_api.Simulate(50)` 返回 `True`，耗时 `0.472s`，全程 **0 报错**。
- **Phase 1 架构定型（无损直通版）**：
  - 以 **`ExportPatternJSON` ↔ `ImportPatternJSON` 无损往返** 作为 CLO 3D 主接入通道，在不修改原始曲线顶点/刀口/内部线的前提下直接注入 `SeamLinePairGroupList`（含自由缝合区间与折角）及 `ArrangementPointDataMap`。
- **仅剩待测项（Gate 1a）**：
  - 在带人台和真实弧线/刀口/省道成衣的场景上重新运行 `clo_bridge/phase0_probe_scene.py`，捕获真实成衣的 `NotchList`、`InternalLineList` 与曲线点导出结构。

