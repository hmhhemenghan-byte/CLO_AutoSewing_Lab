"""
Tier-2 ML seam compatibility scorers:
- `SeamScorer`: abstract interface returning `(Na, Nb)` probabilities in `[0, 1]`
- `SinkhornGeometricScorer`: calibrated geometric logits + log-domain Sinkhorn-Knopp
  Optimal Transport with dustbin slack row/column
- `OnnxSeamScorer`: ONNXRuntime-backed neural seam scorer with shape/range validation
  and optional session injection for deterministic testing
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
from scipy.special import logsumexp

from .features_24d import (
    PAIR_FEATURE_INDEX,
    EdgeFeatureVector,
    build_pair_feature_matrix,
)


def _sinkhorn_log_domain_with_dustbin(
    logits: np.ndarray,
    *,
    dustbin_logit: float = 0.0,
    temperature: float = 1.0,
    num_iters: int = 30,
) -> np.ndarray:
    """
    Solve entropy-regularized Optimal Transport in log-domain with a dustbin slack
    row and column (SuperGlue / AutoSew formulation) so unmatched edges route their
    probability mass into the dustbin rather than forcing bogus matches.

    Returns an `(Na, Nb)` doubly-substochastic matrix in `[0, 1]`.
    """
    na, nb = logits.shape
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64)

    tau = float(temperature)
    if tau <= 0.0 or not np.isfinite(tau):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    iters = max(1, int(num_iters))

    z = np.full((na + 1, nb + 1), float(dustbin_logit), dtype=np.float64)
    z[:na, :nb] = logits.astype(np.float64, copy=False)
    z = z / tau

    # Marginal capacities: each real row/col has mass 1; dustbin row has mass Nb,
    # dustbin col has mass Na -> total mass = Na + Nb on both sides.
    log_mu = np.zeros(na + 1, dtype=np.float64)
    log_mu[na] = float(np.log(nb))
    log_nu = np.zeros(nb + 1, dtype=np.float64)
    log_nu[nb] = float(np.log(na))

    u = np.zeros(na + 1, dtype=np.float64)
    v = np.zeros(nb + 1, dtype=np.float64)

    for _ in range(iters):
        u = log_mu - logsumexp(z + v[None, :], axis=1)
        v = log_nu - logsumexp(z + u[:, None], axis=0)

    log_plan = z + u[:, None] + v[None, :]
    probs = np.exp(log_plan[:na, :nb])
    return np.clip(probs, 0.0, 1.0)


class SeamScorer(ABC):
    """Abstract interface for pairwise edge seam compatibility scorers."""

    @abstractmethod
    def score_pair_matrix(
        self,
        edges_a: Sequence[EdgeFeatureVector],
        edges_b: Sequence[EdgeFeatureVector],
    ) -> np.ndarray:
        """Return an `(Na, Nb)` float64 probability matrix with entries in `[0.0, 1.0]`."""


class SinkhornGeometricScorer(SeamScorer):
    """
    Calibrated geometric compatibility scorer normalized via log-domain
    Sinkhorn-Knopp Optimal Transport with dustbin slack row/column.
    """

    def __init__(
        self,
        *,
        base_bias: float = 1.8,
        w_length: float = 10.0,
        w_curvature: float = 3.2,
        curvature_scale: float = 0.01,
        w_tortuosity: float = 4.0,
        w_notch_match: float = 2.0,
        w_notch_align: float = 2.6,
        w_centroid_y: float = 0.6,
        dustbin_logit: float = 0.0,
        temperature: float = 0.70,
        num_iters: int = 35,
    ) -> None:
        if curvature_scale <= 0.0:
            raise ValueError("curvature_scale must be > 0")
        if temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        self.base_bias = float(base_bias)
        self.w_length = float(w_length)
        self.w_curvature = float(w_curvature)
        self.curvature_scale = float(curvature_scale)
        self.w_tortuosity = float(w_tortuosity)
        self.w_notch_match = float(w_notch_match)
        self.w_notch_align = float(w_notch_align)
        self.w_centroid_y = float(w_centroid_y)
        self.dustbin_logit = float(dustbin_logit)
        self.temperature = float(temperature)
        self.num_iters = max(1, int(num_iters))

    def compute_logits(
        self,
        edges_a: Sequence[EdgeFeatureVector],
        edges_b: Sequence[EdgeFeatureVector],
    ) -> np.ndarray:
        na, nb = len(edges_a), len(edges_b)
        if na == 0 or nb == 0:
            return np.zeros((na, nb), dtype=np.float64)

        pair_feats = build_pair_feature_matrix(edges_a, edges_b)
        len_diff = pair_feats[:, :, PAIR_FEATURE_INDEX["length_diff_ratio"]]
        curv_comp = pair_feats[:, :, PAIR_FEATURE_INDEX["curvature_complementarity"]]
        tort_diff = pair_feats[:, :, PAIR_FEATURE_INDEX["tortuosity_diff"]]
        notch_match = pair_feats[:, :, PAIR_FEATURE_INDEX["notch_count_match"]]
        notch_align = pair_feats[:, :, PAIR_FEATURE_INDEX["mirrored_notch_alignment"]]
        cy_diff = pair_feats[:, :, PAIR_FEATURE_INDEX["centroid_y_diff"]]

        curv_penalty = np.tanh(curv_comp / self.curvature_scale)

        logits = (
            self.base_bias
            - self.w_length * len_diff
            - self.w_curvature * curv_penalty
            - self.w_tortuosity * tort_diff
            + self.w_notch_match * (notch_match - 0.5)
            + self.w_notch_align * (notch_align - 0.5)
            - self.w_centroid_y * cy_diff
        )

        # Mask exact self-interval pairing (an edge cannot sew onto itself)
        for i, ea in enumerate(edges_a):
            for j, eb in enumerate(edges_b):
                if ea.panel_id == eb.panel_id and ea.interval_index == eb.interval_index:
                    logits[i, j] = -1e4

        return logits.astype(np.float64, copy=False)

    def score_pair_matrix(
        self,
        edges_a: Sequence[EdgeFeatureVector],
        edges_b: Sequence[EdgeFeatureVector],
    ) -> np.ndarray:
        logits = self.compute_logits(edges_a, edges_b)
        return _sinkhorn_log_domain_with_dustbin(
            logits,
            dustbin_logit=self.dustbin_logit,
            temperature=self.temperature,
            num_iters=self.num_iters,
        )


def _stable_sigmoid(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    pos = arr >= 0.0
    out = np.empty_like(arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_x = np.exp(arr[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


class OnnxSeamScorer(SeamScorer):
    """
    ONNXRuntime-backed neural seam compatibility scorer.

    Supports loading from a file path, raw serialized ONNX model bytes, or an
    injected `onnxruntime.InferenceSession`-compatible object for testing.
    """

    def __init__(
        self,
        model_source: Optional[Union[str, Path, bytes, bytearray]] = None,
        *,
        session: Optional[Any] = None,
        providers: Optional[Sequence[str]] = None,
        input_mode: str = "auto",
        apply_sigmoid: bool = False,
        apply_sinkhorn: bool = False,
        sinkhorn_dustbin_logit: float = 0.0,
        sinkhorn_temperature: float = 1.0,
        sinkhorn_iters: int = 30,
    ) -> None:
        if input_mode not in ("auto", "pair_features", "edge_pair"):
            raise ValueError(
                f"input_mode must be 'auto', 'pair_features', or 'edge_pair', got {input_mode!r}"
            )
        if session is not None and model_source is not None:
            raise ValueError("Provide either model_source or session, not both")
        if session is None and model_source is None:
            raise ValueError("Must provide either model_source (path or bytes) or session")

        if session is not None:
            for attr in ("get_inputs", "get_outputs", "run"):
                if not hasattr(session, attr):
                    raise TypeError(f"Injected session missing required method {attr!r}")
            self._session = session
        else:
            import onnxruntime as ort

            prov = list(providers) if providers is not None else ["CPUExecutionProvider"]
            if isinstance(model_source, (bytes, bytearray)):
                if len(model_source) == 0:
                    raise ValueError("ONNX model_source bytes must be non-empty")
                self._session = ort.InferenceSession(bytes(model_source), providers=prov)
            elif isinstance(model_source, (str, Path)):
                model_path = Path(model_source)
                if not model_path.is_file():
                    raise FileNotFoundError(f"ONNX model file not found: {model_path}")
                self._session = ort.InferenceSession(str(model_path), providers=prov)
            else:
                raise TypeError(
                    f"model_source must be str, Path, or bytes, got {type(model_source).__name__}"
                )

        self._inputs = list(self._session.get_inputs())
        self._outputs = list(self._session.get_outputs())
        if not self._inputs:
            raise ValueError("ONNX model has no inputs")
        if not self._outputs:
            raise ValueError("ONNX model has no outputs")

        if input_mode == "auto":
            self.input_mode = "edge_pair" if len(self._inputs) == 2 else "pair_features"
        else:
            self.input_mode = input_mode

        if self.input_mode == "edge_pair" and len(self._inputs) < 2:
            raise ValueError(
                f"input_mode='edge_pair' requires at least 2 model inputs, got {len(self._inputs)}"
            )

        self.apply_sigmoid = bool(apply_sigmoid)
        self.apply_sinkhorn = bool(apply_sinkhorn)
        self.sinkhorn_dustbin_logit = float(sinkhorn_dustbin_logit)
        self.sinkhorn_temperature = float(sinkhorn_temperature)
        self.sinkhorn_iters = max(1, int(sinkhorn_iters))

    @property
    def session(self) -> Any:
        return self._session

    def _build_feed_dict(
        self,
        edges_a: Sequence[EdgeFeatureVector],
        edges_b: Sequence[EdgeFeatureVector],
    ) -> dict:
        na, nb = len(edges_a), len(edges_b)
        if self.input_mode == "edge_pair":
            va = np.stack([e.vector for e in edges_a], axis=0).astype(np.float32)
            vb = np.stack([e.vector for e in edges_b], axis=0).astype(np.float32)
            return {
                self._inputs[0].name: va,
                self._inputs[1].name: vb,
            }

        pair_feats = build_pair_feature_matrix(edges_a, edges_b).astype(np.float32)
        inp_meta = self._inputs[0]
        inp_shape = getattr(inp_meta, "shape", None)
        d_pair = pair_feats.shape[-1]

        if isinstance(inp_shape, (list, tuple)):
            last_dim = inp_shape[-1] if len(inp_shape) >= 1 else None
            if isinstance(last_dim, int) and last_dim > 0 and last_dim != d_pair:
                raise ValueError(
                    f"ONNX input {inp_meta.name!r} expects last dim {last_dim}, "
                    f"but pair feature matrix has dim {d_pair}"
                )
            if len(inp_shape) == 2:
                pair_feats = pair_feats.reshape(na * nb, d_pair)

        return {inp_meta.name: pair_feats}

    def score_pair_matrix(
        self,
        edges_a: Sequence[EdgeFeatureVector],
        edges_b: Sequence[EdgeFeatureVector],
    ) -> np.ndarray:
        na, nb = len(edges_a), len(edges_b)
        if na == 0 or nb == 0:
            return np.zeros((na, nb), dtype=np.float64)

        feed = self._build_feed_dict(edges_a, edges_b)
        out_name = self._outputs[0].name
        raw_outputs = self._session.run([out_name], feed)
        if not raw_outputs:
            raise ValueError("ONNX session returned no outputs")

        arr = np.asarray(raw_outputs[0], dtype=np.float64)
        if arr.shape == (na, nb):
            mat = arr
        elif arr.shape == (na, nb, 1) or arr.shape == (1, na, nb):
            mat = arr.reshape(na, nb)
        elif arr.ndim == 1 and arr.size == na * nb:
            mat = arr.reshape(na, nb)
        elif arr.shape == (na * nb, 1):
            mat = arr.reshape(na, nb)
        else:
            raise ValueError(
                f"ONNX model output shape {arr.shape} cannot be reshaped to {(na, nb)}"
            )

        if not bool(np.all(np.isfinite(mat))):
            raise ValueError("ONNX model output contains NaN or Inf values")

        if self.apply_sinkhorn:
            return _sinkhorn_log_domain_with_dustbin(
                mat,
                dustbin_logit=self.sinkhorn_dustbin_logit,
                temperature=self.sinkhorn_temperature,
                num_iters=self.sinkhorn_iters,
            )

        if self.apply_sigmoid:
            return np.clip(_stable_sigmoid(mat), 0.0, 1.0)

        tol = 1e-5
        if float(np.min(mat)) < -tol or float(np.max(mat)) > 1.0 + tol:
            raise ValueError(
                f"ONNX model output values [{float(np.min(mat)):.6g}, {float(np.max(mat)):.6g}] "
                "are outside [0, 1]; set apply_sigmoid=True or apply_sinkhorn=True for logits"
            )
        return np.clip(mat, 0.0, 1.0)
