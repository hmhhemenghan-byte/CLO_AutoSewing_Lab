"""
Live Vision-Language Model (VLM) classifier adapters using pure Python stdlib HTTP.

Provides:
  - `OpenAICompatibleVLMClassifier`: Chat Completions multimodal API
    (OpenAI, Azure-compatible proxies, Ollama/vLLM OpenAI-compatible servers, etc.)
  - `OllamaVLMClassifier`: Local Ollama OpenAI-compatible multimodal preset
    (defaults to `http://127.0.0.1:11434/v1`, model `qwen2.5vl:7b`, no API key required,
    120s cold-load timeout, optional `keep_alive` control)
  - `GeminiVLMClassifier`: Google Gemini `generateContent` multimodal API
    (passes API key strictly via `x-goog-api-key` header, never in URL query string)
  - `create_vlm_classifier`: factory supporting `"rules"`, `"mock"`, `"openai"`,
    `"gemini"`, `"ollama"`

Security:
  - API keys are read from arguments or environment variables (`CLO_VLM_API_KEY`,
    `OPENAI_API_KEY`, `GEMINI_API_KEY`) and are never logged, embedded in URLs,
    or included in exception/warning messages.
"""

import base64
import io
import json
import os
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Union
import urllib.error
import urllib.request

from PIL import Image

from core_engine.ir import (
    VALID_GARMENT_CATEGORIES,
    VALID_SIDES,
    AssemblyContext,
    GarmentAssembly,
)

from .classifier import GeometryRuleClassifier
from .vlm_interface import (
    PanelClassification,
    PanelClassifierBackend,
    render_pattern_sheet,
)

HttpTransport = Callable[[str, Dict[str, str], Dict[str, Any], int], Dict[str, Any]]

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def _encode_sheet_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _default_json_post(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout_sec: int,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json"}
    req_headers.update(headers)
    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=max(1, int(timeout_sec))) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            err_body = ""
        raise RuntimeError(f"VLM HTTP error {exc.code}: {err_body}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"VLM network error: {exc.reason}") from None

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"VLM returned invalid JSON body: {exc.msg}") from None
    if not isinstance(parsed, dict):
        raise RuntimeError("VLM response root must be a JSON object")
    return parsed


def _build_vlm_prompt(assembly: GarmentAssembly, context: AssemblyContext) -> str:
    panel_lines: List[str] = []
    for idx, p in enumerate(assembly.panels):
        n_outer = sum(1 for s in p.segments if not s.is_internal)
        n_inner = sum(1 for s in p.segments if s.is_internal)
        n_notches = len(p.notches)
        has_grain = p.grainline is not None
        shapes = context.panel_internal_shapes.get(p.panel_id) or []
        dart_count = sum(1 for sh in shapes if sh.kind == "dart")
        panel_lines.append(
            f"- [{idx}] panel_id={p.panel_id!r}, name={p.name!r}, "
            f"outer_edges={n_outer}, inner_edges={n_inner}, notches={n_notches}, "
            f"darts={dart_count}, has_grainline={has_grain}"
        )

    roles_hint = (
        "bodice_front, bodice_back, sleeve_left, sleeve_right, sleeve, collar, "
        "cuff_left, cuff_right, cuff, waistband, skirt_front, skirt_back, "
        "pant_front_left, pant_front_right, pant_back_left, pant_back_right, "
        "lining_front, lining_back, facing, pocket, yoke, unknown"
    )
    sides_hint = ", ".join(VALID_SIDES)
    cats_hint = ", ".join(VALID_GARMENT_CATEGORIES)

    return (
        "You are an expert 2D apparel pattern engineer.\n"
        "Inspect the numbered 2D pattern sheet image and classify every panel.\n"
        "Panels in this garment:\n"
        + "\n".join(panel_lines)
        + "\n\n"
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        "{\n"
        '  "garment_category": "<one of: ' + cats_hint + '>",\n'
        '  "panels": [\n'
        "    {\n"
        '      "panel_id": "<exact panel_id from above>",\n'
        f'      "semantic_role": "<recommended role from: {roles_hint}>",\n'
        f'      "side": "<one of: {sides_hint}>",\n'
        '      "confidence": 0.90,\n'
        '      "rationale": ["short visual clue"]\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )


def _strip_json_fences(text: str) -> str:
    stripped = (text or "").strip()
    match = _FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        return stripped
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        return stripped[first : last + 1]
    return stripped


def _parse_vlm_json_response(
    text: str,
    assembly: GarmentAssembly,
    provider_tag: str,
) -> Dict[str, PanelClassification]:
    cleaned = _strip_json_fences(text)
    data = json.loads(cleaned)
    if not isinstance(data, Mapping):
        raise ValueError("VLM JSON content must be an object")

    cat_hint_raw = data.get("garment_category")
    cat_hint: Optional[str] = None
    if isinstance(cat_hint_raw, str) and cat_hint_raw in VALID_GARMENT_CATEGORIES:
        cat_hint = cat_hint_raw

    known_ids = {p.panel_id for p in assembly.panels}
    name_to_id = {p.name: p.panel_id for p in assembly.panels}
    idx_to_id = {str(i): p.panel_id for i, p in enumerate(assembly.panels)}

    raw_panels = data.get("panels")
    if isinstance(raw_panels, Mapping):
        iterable: List[Tuple[Optional[str], Any]] = list(raw_panels.items())
    elif isinstance(raw_panels, list):
        iterable = [(None, item) for item in raw_panels]
    else:
        raise ValueError("VLM JSON response missing 'panels' list or dict")

    parsed: Dict[str, PanelClassification] = {}
    for key_id, entry in iterable:
        if not isinstance(entry, Mapping):
            continue
        pid_raw = entry.get("panel_id") if entry.get("panel_id") is not None else key_id
        if isinstance(pid_raw, int) and not isinstance(pid_raw, bool):
            pid = str(pid_raw)
        elif isinstance(pid_raw, str):
            pid = pid_raw.strip()
        else:
            continue
        if not pid:
            continue
        if pid not in known_ids:
            if pid in name_to_id:
                pid = name_to_id[pid]
            else:
                pid = idx_to_id.get(pid.strip("[]"), "")
                if not pid:
                    continue

        role = str(entry.get("semantic_role") or "unknown").strip() or "unknown"
        side_raw = str(entry.get("side") or "unknown").strip().lower()
        side = side_raw if side_raw in VALID_SIDES else "unknown"

        conf_raw = entry.get("confidence", 0.85)
        try:
            conf = float(conf_raw)
        except (TypeError, ValueError):
            conf = 0.85
        conf = max(0.0, min(1.0, conf))

        rationale_raw = entry.get("rationale")
        if isinstance(rationale_raw, list):
            rationale = [str(r) for r in rationale_raw if str(r).strip()]
        elif isinstance(rationale_raw, str) and rationale_raw.strip():
            rationale = [rationale_raw.strip()]
        else:
            rationale = []
        rationale.append(f"vlm_provider:{provider_tag}")

        item_cat = entry.get("garment_category_hint")
        item_cat_hint = (
            item_cat
            if isinstance(item_cat, str) and item_cat in VALID_GARMENT_CATEGORIES
            else cat_hint
        )

        parsed[pid] = PanelClassification(
            panel_id=pid,
            semantic_role=role,
            side=side,
            confidence=conf,
            garment_category_hint=item_cat_hint,
            rationale=rationale,
        )
    return parsed


def _record_warning(context: AssemblyContext, message: str) -> None:
    warnings = context.source_metadata.setdefault("warnings", [])
    if isinstance(warnings, list):
        warnings.append(message)


def _merge_with_fallback(
    assembly: GarmentAssembly,
    context: AssemblyContext,
    sheet: Image.Image,
    vlm_results: Dict[str, PanelClassification],
    fallback_backend: PanelClassifierBackend,
) -> Dict[str, PanelClassification]:
    merged: Dict[str, PanelClassification] = {}
    missing = [p for p in assembly.panels if p.panel_id not in vlm_results]
    fallback_results: Dict[str, PanelClassification] = {}
    if missing:
        fallback_results = fallback_backend.classify_panels(
            assembly, context, sheet_image=sheet
        )

    for panel in assembly.panels:
        if panel.panel_id in vlm_results:
            merged[panel.panel_id] = vlm_results[panel.panel_id]
        elif panel.panel_id in fallback_results:
            merged[panel.panel_id] = fallback_results[panel.panel_id]
        else:
            merged[panel.panel_id] = PanelClassification(
                panel_id=panel.panel_id,
                semantic_role=panel.semantic_role if panel.semantic_role != "unknown" else "unknown",
                side=panel.side,
                confidence=0.3,
                rationale=["vlm_missing_fallback_default"],
            )
    return merged


def _sanitize_error(exc: Exception, secret: str) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    if secret:
        msg = msg.replace(secret, "***")
    return msg


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5vl:7b"
DEFAULT_OLLAMA_API_KEY = "ollama"
DEFAULT_OLLAMA_TIMEOUT_SEC = 120


def _parse_env_keep_alive(raw: Optional[str]) -> Optional[Union[int, str]]:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    if stripped.lstrip("-").isdigit():
        return int(stripped)
    return stripped


class OpenAICompatibleVLMClassifier(PanelClassifierBackend):
    """Multimodal classifier targeting OpenAI Chat Completions-compatible APIs."""

    _provider_name: str = "openai"
    _default_non_secret_key: str = ""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = 60,
        keep_alive: Optional[Union[int, float, str]] = None,
        fallback_backend: Optional[PanelClassifierBackend] = None,
        transport: Optional[HttpTransport] = None,
        sheet_size: Tuple[int, int] = (1024, 1024),
    ) -> None:
        resolved_key = (
            api_key
            if api_key is not None
            else (os.environ.get("CLO_VLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "")
        ).strip()
        if not resolved_key and transport is None:
            raise ValueError(
                "Missing VLM API key for OpenAICompatibleVLMClassifier. "
                "Set CLO_VLM_API_KEY or OPENAI_API_KEY (or pass api_key=...)."
            )
        self._api_key = resolved_key
        self.base_url = (
            base_url
            or os.environ.get("CLO_VLM_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.model = model or os.environ.get("CLO_VLM_MODEL") or "gpt-4o-mini"
        self.timeout_sec = max(1, int(timeout_sec))
        self.keep_alive = keep_alive
        self.fallback_backend = (
            fallback_backend if fallback_backend is not None else GeometryRuleClassifier()
        )
        self._transport: HttpTransport = (
            transport if transport is not None else _default_json_post
        )
        self.sheet_size = sheet_size

    def classify_panels(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        sheet_image: Optional[Any] = None,
    ) -> Dict[str, PanelClassification]:
        sheet = (
            sheet_image
            if isinstance(sheet_image, Image.Image)
            else render_pattern_sheet(assembly, context, width=self.sheet_size[0], height=self.sheet_size[1])
        )
        b64_png = _encode_sheet_png_b64(sheet)
        prompt = _build_vlm_prompt(assembly, context)
        url = f"{self.base_url}/chat/completions"
        headers: Dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                        },
                    ],
                }
            ],
        }
        if self.keep_alive is not None:
            payload["keep_alive"] = self.keep_alive

        vlm_results: Dict[str, PanelClassification] = {}
        try:
            resp = self._transport(url, headers, payload, self.timeout_sec)
            choices = resp.get("choices") or []
            if not choices or not isinstance(choices[0], Mapping):
                raise ValueError("Missing 'choices[0]' in OpenAI-compatible response")
            content = (choices[0].get("message") or {}).get("content")
            if not isinstance(content, str):
                raise ValueError("Missing text 'message.content' in OpenAI-compatible response")
            vlm_results = _parse_vlm_json_response(
                content, assembly, f"{self._provider_name}:{self.model}"
            )
        except Exception as exc:
            redact_secret = (
                ""
                if self._default_non_secret_key and self._api_key == self._default_non_secret_key
                else self._api_key
            )
            _record_warning(
                context,
                f"{type(self).__name__} fallback triggered ({_sanitize_error(exc, redact_secret)})",
            )

        return _merge_with_fallback(assembly, context, sheet, vlm_results, self.fallback_backend)


class OllamaVLMClassifier(OpenAICompatibleVLMClassifier):
    """Local Ollama multimodal VLM classifier via Ollama's OpenAI-compatible endpoint."""

    _provider_name: str = "ollama"
    _default_non_secret_key: str = DEFAULT_OLLAMA_API_KEY

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_sec: int = DEFAULT_OLLAMA_TIMEOUT_SEC,
        keep_alive: Optional[Union[int, float, str]] = None,
        fallback_backend: Optional[PanelClassifierBackend] = None,
        transport: Optional[HttpTransport] = None,
        sheet_size: Tuple[int, int] = (1024, 1024),
    ) -> None:
        resolved_key = (
            api_key.strip()
            if api_key is not None and api_key.strip()
            else (os.environ.get("CLO_OLLAMA_API_KEY") or DEFAULT_OLLAMA_API_KEY).strip()
            or DEFAULT_OLLAMA_API_KEY
        )
        resolved_base_url = (
            base_url
            or os.environ.get("CLO_OLLAMA_BASE_URL")
            or DEFAULT_OLLAMA_BASE_URL
        )
        resolved_model = (
            model
            or os.environ.get("CLO_OLLAMA_MODEL")
            or DEFAULT_OLLAMA_MODEL
        )
        resolved_keep_alive = (
            keep_alive
            if keep_alive is not None
            else _parse_env_keep_alive(os.environ.get("CLO_OLLAMA_KEEP_ALIVE"))
        )
        super().__init__(
            api_key=resolved_key,
            base_url=resolved_base_url,
            model=resolved_model,
            timeout_sec=timeout_sec,
            keep_alive=resolved_keep_alive,
            fallback_backend=fallback_backend,
            transport=transport,
            sheet_size=sheet_size,
        )


class GeminiVLMClassifier(PanelClassifierBackend):
    """Multimodal classifier targeting Google Gemini `generateContent` REST API."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        model: Optional[str] = None,
        timeout_sec: int = 60,
        fallback_backend: Optional[PanelClassifierBackend] = None,
        transport: Optional[HttpTransport] = None,
        sheet_size: Tuple[int, int] = (1024, 1024),
    ) -> None:
        resolved_key = (
            api_key
            if api_key is not None
            else (os.environ.get("GEMINI_API_KEY") or os.environ.get("CLO_VLM_API_KEY") or "")
        ).strip()
        if not resolved_key and transport is None:
            raise ValueError(
                "Missing VLM API key for GeminiVLMClassifier. "
                "Set GEMINI_API_KEY or CLO_VLM_API_KEY (or pass api_key=...)."
            )
        self._api_key = resolved_key
        self.base_url = base_url.rstrip("/")
        self.model = model or os.environ.get("CLO_VLM_MODEL") or "gemini-2.5-flash"
        self.timeout_sec = max(1, int(timeout_sec))
        self.fallback_backend = (
            fallback_backend if fallback_backend is not None else GeometryRuleClassifier()
        )
        self._transport: HttpTransport = (
            transport if transport is not None else _default_json_post
        )
        self.sheet_size = sheet_size

    def classify_panels(
        self,
        assembly: GarmentAssembly,
        context: AssemblyContext,
        sheet_image: Optional[Any] = None,
    ) -> Dict[str, PanelClassification]:
        sheet = (
            sheet_image
            if isinstance(sheet_image, Image.Image)
            else render_pattern_sheet(assembly, context, width=self.sheet_size[0], height=self.sheet_size[1])
        )
        b64_png = _encode_sheet_png_b64(sheet)
        prompt = _build_vlm_prompt(assembly, context)
        # Never embed API key in URL query string; send via x-goog-api-key header.
        url = f"{self.base_url}/models/{self.model}:generateContent"
        headers: Dict[str, str] = {}
        if self._api_key:
            headers["x-goog-api-key"] = self._api_key

        payload: Dict[str, Any] = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": "image/png",
                                "data": b64_png,
                            }
                        },
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }

        vlm_results: Dict[str, PanelClassification] = {}
        try:
            resp = self._transport(url, headers, payload, self.timeout_sec)
            candidates = resp.get("candidates") or []
            if not candidates or not isinstance(candidates[0], Mapping):
                raise ValueError("Missing 'candidates[0]' in Gemini response")
            parts = ((candidates[0].get("content") or {}).get("parts")) or []
            texts = [str(pt.get("text", "")) for pt in parts if isinstance(pt, Mapping) and pt.get("text")]
            if not texts:
                raise ValueError("Missing text content in Gemini response parts")
            vlm_results = _parse_vlm_json_response("\n".join(texts), assembly, f"gemini:{self.model}")
        except Exception as exc:
            _record_warning(
                context,
                f"GeminiVLMClassifier fallback triggered ({_sanitize_error(exc, self._api_key)})",
            )

        return _merge_with_fallback(assembly, context, sheet, vlm_results, self.fallback_backend)


def create_vlm_classifier(provider: str, **kwargs: Any) -> PanelClassifierBackend:
    """Instantiate a panel classifier backend by provider name."""
    from .vlm_interface import MockVLMClassifier

    norm = (provider or "rules").strip().lower()
    if norm == "rules":
        return GeometryRuleClassifier()
    if norm == "mock":
        fallback = kwargs.pop("fallback_backend", None) or GeometryRuleClassifier()
        return MockVLMClassifier(fallback_backend=fallback, **kwargs)
    if norm == "openai":
        return OpenAICompatibleVLMClassifier(**kwargs)
    if norm == "gemini":
        return GeminiVLMClassifier(**kwargs)
    if norm == "ollama":
        return OllamaVLMClassifier(**kwargs)
    if norm == "neural":
        from core_engine.ml.neural_classifier import NeuralPanelClassifier

        return NeuralPanelClassifier(**kwargs)
    raise ValueError(
        f"Unknown VLM provider {provider!r}; expected one of: 'rules', 'mock', 'openai', 'gemini', 'ollama', 'neural'"
    )
