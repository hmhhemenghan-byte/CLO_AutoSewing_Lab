# AutoSew (`RenderZone-URJC/AutoSew`) Technical & Availability Audit

> **Audit Date:** 2026-12-24  
> **Cloned Repository:** `H:\CLO_AutoSewing_Lab\third_party\AutoSew` (shallow clone of `https://github.com/RenderZone-URJC/AutoSew.git`)  
> **Inspected Commit:** `2088a9e98637ec600227d1098eb433586c85f50c` (`refs/heads/main`, committed 2026-03-06 by Pablo Ríos)  
> **Primary Technical Source:** *AutoSew: A Geometric Approach to Stitching Prediction with Graph Neural Networks* (Pablo Ríos-Navarro, Elena Garces, Jorge Lopez-Moreno — WACV 2026, `arXiv:2602.22052v1` + Supplementary Material) & Project Page (`https://mslab.es/projects/AutoSew/`)

---

## 1. Executive Verdict: Pretrained Weights & Adapter Decision

| Check Item | Verified Status | Evidence |
| :--- | :--- | :--- |
| **GitHub Source Code** | **NOT RELEASED** | Repository contains only 3 files (`README.md`, `assets/architecture.png`, `assets/Teaser.png`). `README.md` states: *"**Coming soon.** The code will be released in the next few days."* |
| **Git Branches / Tags / Releases** | **NONE** | `git ls-remote` returns only `refs/heads/main`; `https://github.com/RenderZone-URJC/AutoSew/releases` shows zero releases. |
| **Pretrained Weights / Checkpoints** | **NOT HOSTED** | No `.pt`, `.pth`, `.ckpt`, `.safetensors`, or `.onnx` files in GitHub, Releases, or project page (`https://mslab.es/projects/AutoSew/` hosts only `contents/FinalPaper.pdf`, 3.68 MB). |
| **Dataset (`M-E.GarmentCodeData`)** | **NOT HOSTED** | Not downloadable from GitHub or `mslab.es/projects/AutoSew/` yet. |
| **Software License** | **UNSPECIFIED (All Rights Reserved by default)** | No `LICENSE` or `COPYING` file in the repository, and no license notice in `README.md`. |
| **Broken Relative Link in README** | Confirmed | `README.md` links `[Paper](AutoSew__a_data_agnostic_approach_to_automatic_sewing.pdf)` which does not exist in the repo; `https://mslab.es/projects/autosew/` (lowercase) returns `404`, while `https://mslab.es/projects/AutoSew/` (case-sensitive) returns `200`. |

### Decision on `core_engine/ml/autosew_adapter.py`
**Intentionally NOT created.** Because neither official source code nor pretrained checkpoints are publicly downloadable — and no open-source license has been declared on `RenderZone-URJC/AutoSew` — an adapter wrapping official AutoSew weights cannot be implemented or verified against real weights. Instead, Phase 4 trains our own clean-room PyTorch **`EdgeSeamGNN`** + **`PanelRoleNet`** on `GarmentCodeData v2` and exports verified ONNX weights (`models/seam_gnn.onnx`, `models/panel_role.onnx`) for `OnnxSeamScorer` (`core_engine/ml/scorer.py`).

All reusable architectural, loss, feature-engineering, and dataset-augmentation insights extracted from the official WACV 2026 paper and Supplementary Material are documented below.

---

## 2. Exact AutoSew Model Architecture (WACV 2026 / `arXiv:2602.22052v1`)

### 2.1 Graph Formulation (Single-Set Self-Matching)
- **Graph nodes ($M$ total):** Every 2D stitching edge across **all** panels of the garment is a node $e \in \{1, \dots, M\}$.
- **Graph edges:** Built from the 2D topological contour adjacency of each panel (connecting adjacent edges along each panel's closed anticlockwise polygon contour).
- **Matching formulation:** Unlike bipartite matching between two disjoint sets ($N_a \times N_b$), AutoSew matches the single set of all $M$ garment edges against itself ($M \times M$) while disallowing self-stitching ($i = j$).
- **Invariance:** Because it uses a GNN rather than a Transformer with positional encodings, it is naturally permutation-invariant and handles variable panel/edge counts without fixed padding.

### 2.2 Geometric & Topological Input Features ($\mathbf{x} \in \mathbb{R}^{24}$)
Each panel is preprocessed by:
1. Sorting edges in **anticlockwise** order.
2. Translating the panel so its **lower-left bounding-box corner lies at $(0, 0)$**.
3. Scaling all geometric coordinate/length values by **$1/100$**.
4. Min-Max normalizing the per-panel edge count $N_e$ into $[0, 1]$.
5. Encoding left/right interior corner angles $\alpha_l, \alpha_r$ continuously as $(\sin\alpha_l, \cos\alpha_l)$ and $(\sin\alpha_r, \cos\alpha_r)$ (turning 2 raw angles into 4 channels, expanding 22 raw features into the **24-D** input vector $\mathbf{x} \in \mathbb{R}^{24}$).

Exact breakdown from Supplementary Material Table 1:

| Group | Feature | Raw Dims | Processed Dims | Definition |
| :--- | :--- | :---: | :---: | :--- |
| **Local Shape** | Start vertex $(x_0, y_0)$ | 2 | 2 | Edge start point (panel bbox-translated, scaled by $1/100$) |
| **Local Shape** | End vertex $(x_1, y_1)$ | 2 | 2 | Edge end point (panel bbox-translated, scaled by $1/100$) |
| **Local Shape** | Length $l$ | 1 | 1 | Euclidean distance between start & end (scaled by $1/100$) |
| **Local Shape** | Orientation $(o_x, o_y)$ | 2 | 2 | Unit vector from start vertex to end vertex |
| **Local Shape** | Curvature type $k_t$ | 1 | 1 | Integer enum $\{0 \dots 5\}$: straight, circular arc, quadratic Bézier, cubic Bézier, B-spline |
| **Local Shape** | Curvature params $(k_1, \dots, k_{10})$ | 10 | 10 | Zero-padded curve params: all `0` (straight); $(r, d, \theta, 0\dots)$ (arc); $(q_x^1, q_y^1, 0\dots)$ (quad Bézier); $(q_x^1, q_y^1, q_x^2, q_y^2, 0\dots)$ (cubic Bézier); $(q_x^1, q_y^1, q_x^2, q_y^2, c_x, c_y, q_x^3, q_y^3, q_x^4, q_y^4)$ (concatenated B-spline) |
| **Topological** | Interior angle left $\alpha_l$ | 1 | 2 | Encoded as $(\sin\alpha_l, \cos\alpha_l)$ |
| **Topological** | Interior angle right $\alpha_r$ | 1 | 2 | Encoded as $(\sin\alpha_r, \cos\alpha_r)$ |
| **Topological** | Panel edge count $N$ | 1 | 1 | Total edges in panel, Min-Max normalized to $[0, 1]$ |
| **Topological** | Panel ID $u$ | 1 | 1 | Unique identifier for the edge's owning panel |
| **Total** | | **22** | **24** | Input vector $\mathbf{x}_e \in \mathbb{R}^{24}$ |

### 2.3 Graph Neural Network Backbone (GraphSAGE)
- **Architecture:** Inductive **GraphSAGE** with **MEAN** neighbor aggregation:
  $$h_e^{(l+1)} = \sigma\Big(W^{(l)} \cdot \text{CONCAT}\big(h_e^{(l)},\; \text{MEAN}(\{h_v^{(l)} \mid v \in \mathcal{N}(e)\})\big)\Big)$$
- **Depth:** $L = 5$ hidden layers.
- **Hidden Width:** $512$ neurons per hidden layer with **ReLU** activations.
- **Output Embedding:** $f_e = h_e^L \in \mathbb{R}^{128}$ ($D = 128$).
- **Inference Latency:** ~`7 ms` per garment forward pass on an NVIDIA RTX 4090 (at $T = 100$ Sinkhorn iterations).

### 2.4 Differentiable Optimal Transport (Sinkhorn + Dustbin)
- **Pairwise Score / Cost Matrix:** Symmetric inner product of learned edge embeddings:
  $$C_{i,j} = \langle f_i, f_j \rangle \quad \forall (i, j) \in M \times M$$
  with structural constraint preventing self-assignment ($i = j$ masked out).
- **Dustbin Slack Augmentation (Unstitched Edges):** Append 1 extra row and 1 extra column to create $\bar{C} \in \mathbb{R}^{(M+1)\times(M+1)}$ governed by a **single learnable scalar parameter $z \in \mathbb{R}$**:
  $$\bar{C}_{i, M+1} = \bar{C}_{M+1, j} = \bar{C}_{M+1, M+1} = z$$
- **Entropic Optimal Transport Objective:**
  $$OT_\varepsilon(a, b) = \min_{\mathbf{P} \in U(a, b)} \langle \mathbf{C}, \mathbf{P} \rangle - \varepsilon H(\mathbf{P})$$
  with uniform marginals $a = b$ over the $M$ edges (plus dustbin slack capacity following SuperGlue / Eisenberger et al. CVPR 2022) and partial assignment constraints $\mathbf{P}\mathbf{1}_M \le \mathbf{1}_M$, $\mathbf{P}^\top\mathbf{1}_M \le \mathbf{1}_M$.
- **Sinkhorn Iterations:** **$T = 100$** (verified in Table 4 to match $T = 500$ accuracy while cutting runtime by ~`3.7×`).

### 2.5 Training Loss & Optimization Hyperparameters
- **End-to-End Loss (Paper Eq. 5):** Negative Log-Likelihood over the extended soft-assignment matrix $\bar{\mathbf{P}} \in [0, 1]^{(M+1)\times(M+1)}$, supervising **both** ground-truth matched pairs $\mathcal{M}$ and ground-truth unstitched edges routed to the dustbin:
  $$\mathcal{L} = -\sum_{(i, j) \in \mathcal{A}} \log \bar{\mathbf{P}}_{i, j}$$
- **Training Recipe (Paper Sec. 7):**
  - Framework: PyTorch
  - Hardware: NVIDIA RTX 4090
  - Learning rate: `0.001` (Adam)
  - Epochs: `18`
  - Dataset split: `80% / 10% / 10%` (train / validation / test)

### 2.6 Inference Symmetrization & Multi-Edge Decoding (Paper Eq. 6)
1. Symmetrize the soft transport plan:
   $$\mathbf{P}' = \frac{1}{2}\big(\bar{\mathbf{P}} + \bar{\mathbf{P}}^\top\big)$$
2. For each row $j$, sort entries descending and **always keep** the argmax $i^* = \arg\max_i P'_{i,j}$ (which may be the dustbin, indicating an unstitched hem/neckline).
3. To recover **multi-edge (2-to-1 / N-to-1)** stitches, **also retain** any additional edge $i$ whose symmetrized probability satisfies:
   $$P'_{i,j} \ge \tau_{\text{multi}}, \quad \tau_{\text{multi}} = 0.4$$
   *(Ablation Fig. 5 shows multi-edge F1 peaks at $\tau_{\text{multi}} = 0.4$ and drops sharply above $0.5$ because row probability sums to $\le 1$.)*

---

## 3. Dataset Format & Multi-Edge Augmentation (`M-E.GarmentCodeData`)

- **Base Dataset:** `GarmentCodeData v2` (Korosteleva et al., 2024) — **>128K** garment patterns, **>1.3M** panels (2–37 panels/garment, mean 10), **4.8M** edges (mean 10 edges/panel), ~37 stitches/garment. Native `GarmentCodeData v2` only contains **1-to-1** stitches because sleeves and torsos are split into mirrored halves.
- **AutoSew's Multi-Edge Augmentation Pipeline (`M-E.GarmentCodeData`, 18,003 patterns):**
  Selects every `GarmentCodeData v2` pattern with at least one sleeve and applies a 3-step deterministic transformation:
  1. **Panel Mirroring:** Reflect the back-sleeve panel across its horizontal axis (and back-cuff across its vertical axis).
  2. **Geometric Merging:** Compare mirrored back-sleeve/cuff against front counterpart; when seam edge length and curvature match, fuse both halves into a unified single-piece sleeve (or cuff), and similarly merge split front/back upper-body panels.
  3. **Edge Collapsing & Label Transfer:** Collapse adjacent coplanar straight edges into a single segment; concatenate adjacent quadratic/cubic Bézier curves via their control points + midpoint into a B-spline; reassign all original 1-to-1 stitch annotations onto the unified edge to create ground-truth **multi-edge (2-to-1)** stitch targets.

---

## 4. Quantitative Benchmarks & Key Ablation Takeaways

### 4.1 Benchmark Results (Paper Sec. 8.2)

| Dataset | Total Precision (TP) | Total Recall (TR) | Total F1 (TF1) | Multi-Edge F1 (MEF1) | Garment Sewn % (GSP, exact full garment) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `GarmentCodeData v2` (1-to-1 only) | 97.19% | 96.93% | **97.06%** | N/A | **80.60%** |
| `M-E.GarmentCodeData` (Multi-edge, 18K) | 96.1% | 96.3% | **96.2%** | **84.7%** (80.4% P / 89.5% R) | **73.3%** |

### 4.2 Ablations (Paper Tables 1–4)

| Ablation Axis | Variant | TF1 | MEF1 | GSP | Key Engineering Lesson |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Features (Table 1)** | Full 24-D | **96.2** | **84.7** | **73.3** | Baseline |
| | w/o Panel ID $u$ | 87.7 | 72.4 | 45.3 (-28.0) | Disambiguating which edges belong to the same/different panel is vital for symmetric patterns |
| | w/o Topological Props | 78.8 | 73.7 | 30.5 (-42.8) | Corner interior angles + panel edge count carry massive structural signal |
| **Message Passing (Table 2)** | Full GraphSAGE | **96.2** | **84.7** | **73.3** | Local + global contour propagation |
| | MLP only (no GNN) | 93.7 | 80.6 | 58.6 (-14.7) | Independent edge MLPs miss global garment context; message passing is essential for full-garment accuracy |
| **GNN Depth / Agg (Table 3)** | $L = 3$, MEAN | 94.3 | 81.8 | 61.8 | Too shallow (insufficient receptive field across large panels) |
| | $L = 5$, MEAN | **96.2** | **84.7** | **73.3** | Sweet spot |
| | $L = 7$, MEAN | 96.0 | 78.9 | 71.6 | Over-smoothing dilutes local edge geometry |
| | $L = 5$, MAX | 96.1 | 84.8 | 72.4 | Competitive, slightly lower GSP than MEAN |
| **Sinkhorn Iters (Table 4)** | $T = 500$ | 97.1 | 84.5 | — | `26 ms` forward pass |
| | $T = 100$ | 97.0 | 84.7 | — | `7 ms` (~3.7× faster, virtually zero accuracy loss) |

### 4.3 Documented Failure Modes
1. **Identical / Interchangeable Panels:** Purely geometric models cannot distinguish symmetric panels (e.g., identical left/right sleeves or mirrored pockets) without semantic or 3D placement cues — a significant share of AutoSew's GSP errors come from valid swaps between identical panels.
2. **N-to-1 Industrial Seams ($N > 2$):** `M-E.GarmentCodeData` primarily covers 2-to-1 merges (merged sleeves/torsos). Generalizing to 3-to-1 or complex partial-interval seams requires adaptive $\tau_{\text{multi}}$ or learned edge subdivision.

---

## 5. Gap Analysis & Reusable Insights for `H:\CLO_AutoSewing_Lab`

### 5.1 Comparison: AutoSew vs. Our Current `core_engine/ml/`

| Dimension | AutoSew (WACV 2026) | `CLO_AutoSewing_Lab` (`features_24d.py`, `scorer.py`, `seam_matcher.py`) | Actionable Recommendation |
| :--- | :--- | :--- | :--- |
| **24-D Edge Features** | Raw bbox-local coords + curve control points + $(\sin/\cos)$ left/right interior angles + normalized edge count + panel ID | Scale/curvature stats (`arc_length_mm`, `log_arc_length`, `length_ratio_to_perimeter`, `tortuosity`), start/mid/end tangents, signed curvature stats, **notches (3 dims)**, **panel area/aspect/darts**, centroid ratios | Keep our notch, dart, and curve-invariant features (stronger on arbitrary DXF/CLO polylines without fixed Bézier parameterization); in future feature v2, consider adding **left/right corner interior angles $(\sin/\cos)$** and explicit **panel edge count** (AutoSew's highest-impact topological features). |
| **Panel Disambiguation** | Raw integer `Panel ID u` | Semantic panel roles (VLM / `PanelRoleNet` / rules) + explicit `same_panel` masking + 8-D pairwise compatibility tensor (`PAIR_FEATURE_NAMES`) | Our semantic role classifier (`PanelRoleNet` + local Ollama VLM) + 3D physics auto-repair directly solves AutoSew's #1 failure mode (interchangeable front/back/left/right panels). |
| **Network Backbone** | 5-layer GraphSAGE (`512` wide, MEAN agg, `128`-D emb) | Phase 4 `EdgeSeamGNN` (PyTorch -> ONNX `models/seam_gnn.onnx`) | Use residual message passing / edge-attention layers (`3–5` layers, avoid `>=7` over-smoothing) with both per-edge embeddings and our 8-D pairwise tensor. |
| **Optimal Transport** | Log-domain Sinkhorn with learnable scalar dustbin $z$, $T=100$, uniform marginals | `_sinkhorn_log_domain_with_dustbin` in `core_engine/ml/scorer.py` already implements numerically stable log-domain Sinkhorn with dustbin slack (`Na, Nb` marginal capacities, `temperature`, `dustbin_logit`, `num_iters=30–35`) | Train `EdgeSeamGNN` end-to-end with a **learnable dustbin parameter $z$** and AutoSew's **Eq. 5 NLL loss** supervising both matched seams and dustbin-routed unstitched edges (hems/necklines); align exported ONNX output with `OnnxSeamScorer` (`apply_sinkhorn=True` or baked-in Sinkhorn). |
| **Multi-Edge / Free-Sewing** | Symmetrized $P' = \frac{1}{2}(\bar{P}+\bar{P}^\top)$ + threshold $\tau_{\text{multi}} = 0.4$ | `seam_matcher.py` 1:N composite chain DP + lossless CLO `LengthParam {fStart, fEnd}` free-sewing JSON | Combine neural top-k / $\tau_{\text{multi}} = 0.4$ candidate scoring with our `dp_match_intervals` free-sewing chain solver for N-to-1 industrial seams. |
| **Data Augmentation** | 3-step sleeve/cuff/torso mirroring & edge collapsing on `GarmentCodeData v2` | `core_engine/ml/train/gcd_loader.py` loading `GarmentCodeData v2` specs | Reuse AutoSew's sleeve/torso merge augmentation in future Phase 5 retraining to directly boost 2-to-1 sleeve-cap / armhole recall on industrial DXFs. |

### 5.2 Re-Evaluation Checklist (When Upstream Releases Code/Weights)
If `RenderZone-URJC/AutoSew` later publishes Python code, pretrained checkpoints, and an explicit license:
1. Verify an OSI-approved license (MIT / Apache-2.0 / BSD) compatible with `CLO_AutoSewing_Lab` before importing any upstream code or weights.
2. Check dependency compatibility with our Python 3.12 + `onnxruntime` stack (specifically whether upstream uses `torch_geometric` / `pyg` vs pure PyTorch, and whether `GraphSAGE` + Sinkhorn exports cleanly to ONNX opset $\ge 17$).
3. Only if both license and checkpoint compatibility pass, implement `core_engine/ml/autosew_adapter.py` translating `PanelIR` + `AssemblyContext` into AutoSew's exact 24-D feature schema (Table 1 above) and wrapping its exported ONNX model behind `core_engine.ml.scorer.SeamScorer`.
