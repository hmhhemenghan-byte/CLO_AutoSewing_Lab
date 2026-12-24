"""
Persistent configuration, mode resolution, and environment precedence for
CLO_AutoSewing_Lab (`autosew_config.json`, schema v1.0.0).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Set, Tuple, Union

CONFIG_SCHEMA_VERSION = "1.0.0"
CONFIG_FILENAME = "autosew_config.json"

VALID_MODES: Tuple[str, ...] = ("rules", "neural", "ollama")
VALID_CATEGORIES: Tuple[str, ...] = ("auto", "top", "bottom", "dress", "outerwear", "other")
VALID_VLM_PROVIDERS: Tuple[str, ...] = ("rules", "mock", "openai", "gemini", "ollama", "neural")
VALID_SEAM_SCORERS: Tuple[str, ...] = ("rules", "sinkhorn", "onnx")

DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5vl:7b"
DEFAULT_WEB_UI_HOST = "127.0.0.1"
DEFAULT_WEB_UI_PORT = 8765
DEFAULT_FEEDBACK_JSONL_PATH = "data/feedback/corrections.jsonl"

MODE_DEFAULTS: Dict[str, Tuple[str, str, bool]] = {
    "rules": ("rules", "rules", False),
    "neural": ("neural", "onnx", True),
    "ollama": ("ollama", "rules", False),
}

MUTABLE_WEB_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "mode",
        "category",
        "vlm_provider",
        "seam_scorer",
        "neural",
        "auto_repair",
        "simulate_steps",
        "render_diagnostic",
        "ollama_base_url",
        "ollama_model",
        "ollama_keep_alive",
    }
)

ALL_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "mode",
        "category",
        "vlm_provider",
        "seam_scorer",
        "neural",
        "auto_repair",
        "simulate_steps",
        "render_diagnostic",
        "ollama_base_url",
        "ollama_model",
        "ollama_keep_alive",
        "web_ui_host",
        "web_ui_port",
        "feedback_jsonl_path",
    }
)


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field_name} must be a boolean, got {type(value).__name__}")


def _parse_env_bool(raw: Optional[str], var_name: str) -> Optional[bool]:
    if raw is None:
        return None
    stripped = raw.strip().lower()
    if not stripped:
        return None
    if stripped in ("1", "true", "yes", "on"):
        return True
    if stripped in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean in environment variable {var_name}: {raw!r}")


def _parse_int(value: Any, field_name: str, *, min_value: int, max_value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    if value < min_value or value > max_value:
        raise ValueError(f"{field_name} must be in [{min_value}, {max_value}], got {value}")
    return int(value)


def _normalize_choice(value: Any, allowed: Sequence[str], field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    norm = value.strip().lower()
    if norm not in allowed:
        raise ValueError(
            f"Invalid {field_name} {value!r}; expected one of: {', '.join(allowed)}"
        )
    return norm


def _normalize_keep_alive(value: Any) -> Optional[Union[int, float, str]]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("ollama_keep_alive cannot be a boolean")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("ollama_keep_alive must be finite")
        return float(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if stripped.lstrip("-").isdigit():
            return int(stripped)
        return stripped
    raise ValueError(
        f"ollama_keep_alive must be null, int, float, or string, got {type(value).__name__}"
    )


def resolve_mode_settings(
    mode: Optional[str] = None,
    vlm_provider: Optional[str] = None,
    seam_scorer: Optional[str] = None,
    neural: Optional[bool] = None,
    *,
    base_config: Optional["AutosewConfig"] = None,
) -> Dict[str, Any]:
    """
    Synchronize `(mode, vlm_provider, seam_scorer, neural)` according to R1.1:
    - When `mode` is supplied, derive `vlm_provider`, `seam_scorer`, and `neural`
      from `MODE_DEFAULTS[mode]` unless explicitly overridden in the same call.
    - When `neural=True` is supplied without `vlm_provider` or `seam_scorer`,
      derive `mode='neural'`, `vlm_provider='neural'`, `seam_scorer='onnx'`.
    """
    norm_mode = _normalize_choice(mode, VALID_MODES, "mode") if mode is not None else None
    norm_vlm = (
        _normalize_choice(vlm_provider, VALID_VLM_PROVIDERS, "vlm_provider")
        if vlm_provider is not None
        else None
    )
    norm_scorer = (
        _normalize_choice(seam_scorer, VALID_SEAM_SCORERS, "seam_scorer")
        if seam_scorer is not None
        else None
    )
    norm_neural = _parse_bool(neural, "neural") if neural is not None else None

    if norm_mode is not None:
        d_vlm, d_scorer, d_neural = MODE_DEFAULTS[norm_mode]
        if norm_neural is True and norm_vlm is None and norm_scorer is None:
            return {
                "mode": "neural",
                "vlm_provider": "neural",
                "seam_scorer": "onnx",
                "neural": True,
            }
        return {
            "mode": norm_mode,
            "vlm_provider": norm_vlm if norm_vlm is not None else d_vlm,
            "seam_scorer": norm_scorer if norm_scorer is not None else d_scorer,
            "neural": norm_neural if norm_neural is not None else d_neural,
        }

    cur_mode = base_config.mode if base_config is not None else "rules"
    cur_vlm = base_config.vlm_provider if base_config is not None else "rules"
    cur_scorer = base_config.seam_scorer if base_config is not None else "rules"
    cur_neural = base_config.neural if base_config is not None else False

    if norm_neural is True and norm_vlm is None and norm_scorer is None:
        return {
            "mode": "neural",
            "vlm_provider": "neural",
            "seam_scorer": "onnx",
            "neural": True,
        }

    res_vlm = norm_vlm if norm_vlm is not None else cur_vlm
    res_scorer = norm_scorer if norm_scorer is not None else cur_scorer
    res_neural = norm_neural if norm_neural is not None else cur_neural

    if norm_neural is True:
        res_vlm = norm_vlm if norm_vlm is not None else "neural"
        res_scorer = norm_scorer if norm_scorer is not None else "onnx"
    elif norm_neural is False:
        if norm_vlm is None and res_vlm == "neural":
            res_vlm = "rules"
        if norm_scorer is None and res_scorer == "onnx":
            res_scorer = "rules"
        if cur_mode == "neural":
            cur_mode = "rules"

    if base_config is None:
        if res_vlm == "neural" and res_scorer == "onnx" and res_neural:
            cur_mode = "neural"
        elif res_vlm == "ollama" and not res_neural:
            cur_mode = "ollama"
        elif res_vlm == "rules" and res_scorer == "rules" and not res_neural:
            cur_mode = "rules"

    return {
        "mode": cur_mode,
        "vlm_provider": res_vlm,
        "seam_scorer": res_scorer,
        "neural": res_neural,
    }


@dataclass
class AutosewConfig:
    """Persistent user configuration for CLO_AutoSewing_Lab (`autosew_config.json`)."""

    schema_version: str = CONFIG_SCHEMA_VERSION
    mode: str = "rules"
    category: str = "auto"
    vlm_provider: str = "rules"
    seam_scorer: str = "rules"
    neural: bool = False
    auto_repair: bool = True
    simulate_steps: int = 50
    render_diagnostic: bool = True
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL
    ollama_keep_alive: Optional[Union[int, float, str]] = None
    web_ui_host: str = DEFAULT_WEB_UI_HOST
    web_ui_port: int = DEFAULT_WEB_UI_PORT
    feedback_jsonl_path: str = DEFAULT_FEEDBACK_JSONL_PATH

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise ValueError("schema_version must be a non-empty string")
        self.schema_version = self.schema_version.strip()

        self.mode = _normalize_choice(self.mode, VALID_MODES, "mode")
        self.category = _normalize_choice(self.category, VALID_CATEGORIES, "category")
        self.vlm_provider = _normalize_choice(self.vlm_provider, VALID_VLM_PROVIDERS, "vlm_provider")
        self.seam_scorer = _normalize_choice(self.seam_scorer, VALID_SEAM_SCORERS, "seam_scorer")
        self.neural = _parse_bool(self.neural, "neural")
        self.auto_repair = _parse_bool(self.auto_repair, "auto_repair")
        self.simulate_steps = _parse_int(
            self.simulate_steps, "simulate_steps", min_value=0, max_value=10000
        )
        self.render_diagnostic = _parse_bool(self.render_diagnostic, "render_diagnostic")

        if not isinstance(self.ollama_base_url, str) or not self.ollama_base_url.strip():
            raise ValueError("ollama_base_url must be a non-empty URL string")
        self.ollama_base_url = self.ollama_base_url.strip().rstrip("/")
        if not (
            self.ollama_base_url.startswith("http://")
            or self.ollama_base_url.startswith("https://")
        ):
            raise ValueError("ollama_base_url must start with 'http://' or 'https://'")

        if not isinstance(self.ollama_model, str) or not self.ollama_model.strip():
            raise ValueError("ollama_model must be a non-empty string")
        self.ollama_model = self.ollama_model.strip()

        self.ollama_keep_alive = _normalize_keep_alive(self.ollama_keep_alive)

        if not isinstance(self.web_ui_host, str) or not self.web_ui_host.strip():
            raise ValueError("web_ui_host must be a non-empty string")
        self.web_ui_host = self.web_ui_host.strip()

        self.web_ui_port = _parse_int(
            self.web_ui_port, "web_ui_port", min_value=0, max_value=65535
        )

        if not isinstance(self.feedback_jsonl_path, str) or not self.feedback_jsonl_path.strip():
            raise ValueError("feedback_jsonl_path must be a non-empty string")
        self.feedback_jsonl_path = self.feedback_jsonl_path.strip()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "AutosewConfig":
        if not isinstance(raw, Mapping):
            raise ValueError("Configuration root must be a JSON object")

        unknown = set(raw.keys()) - ALL_CONFIG_KEYS
        if unknown:
            raise ValueError(f"Unsupported configuration keys: {sorted(unknown)}")

        mode_arg = raw.get("mode")
        vlm_arg = raw.get("vlm_provider")
        scorer_arg = raw.get("seam_scorer")
        neural_arg = raw.get("neural")

        resolved_mode = resolve_mode_settings(
            mode=mode_arg,
            vlm_provider=vlm_arg,
            seam_scorer=scorer_arg,
            neural=neural_arg,
        )

        return cls(
            schema_version=raw.get("schema_version", CONFIG_SCHEMA_VERSION),
            mode=resolved_mode["mode"],
            category=raw.get("category", "auto"),
            vlm_provider=resolved_mode["vlm_provider"],
            seam_scorer=resolved_mode["seam_scorer"],
            neural=resolved_mode["neural"],
            auto_repair=raw.get("auto_repair", True),
            simulate_steps=raw.get("simulate_steps", 50),
            render_diagnostic=raw.get("render_diagnostic", True),
            ollama_base_url=raw.get("ollama_base_url", DEFAULT_OLLAMA_BASE_URL),
            ollama_model=raw.get("ollama_model", DEFAULT_OLLAMA_MODEL),
            ollama_keep_alive=raw.get("ollama_keep_alive", None),
            web_ui_host=raw.get("web_ui_host", DEFAULT_WEB_UI_HOST),
            web_ui_port=raw.get("web_ui_port", DEFAULT_WEB_UI_PORT),
            feedback_jsonl_path=raw.get("feedback_jsonl_path", DEFAULT_FEEDBACK_JSONL_PATH),
        )


def resolve_config_path(
    config_path: Optional[Union[str, Path]] = None,
    *,
    repo_root: Optional[Union[str, Path]] = None,
    for_write: bool = False,
) -> Path:
    """
    Resolve `autosew_config.json` path:
      1. Explicit `config_path` argument
      2. `CLO_AUTOSEW_CONFIG` environment variable
      3. `<repo_root>/autosew_config.json`
      4. `~/.clo_autosew/autosew_config.json`
    """
    if config_path is not None:
        return Path(config_path).expanduser().resolve()

    env_cfg = (os.environ.get("CLO_AUTOSEW_CONFIG") or "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser().resolve()

    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    repo_cfg = root / CONFIG_FILENAME
    home_cfg = Path.home() / ".clo_autosew" / CONFIG_FILENAME

    if repo_cfg.is_file():
        return repo_cfg
    if home_cfg.is_file():
        return home_cfg
    if for_write and not os.access(root, os.W_OK):
        return home_cfg
    return repo_cfg


def load_config(
    config_path: Optional[Union[str, Path]] = None,
    *,
    repo_root: Optional[Union[str, Path]] = None,
    missing_ok: bool = True,
) -> AutosewConfig:
    """Load and validate `autosew_config.json`, returning defaults when missing."""
    path = resolve_config_path(config_path, repo_root=repo_root, for_write=False)
    if not path.is_file():
        if not missing_ok:
            raise FileNotFoundError(f"Configuration file not found: {path}")
        return AutosewConfig()

    try:
        raw_text = path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to parse configuration file {path}: {exc}") from exc

    cfg = AutosewConfig.from_dict(data)
    if isinstance(data, Mapping):
        raw_mode = data.get("mode")
        if isinstance(raw_mode, str) and cfg.mode != "rules":
            d_vlm, d_scorer, d_neural = MODE_DEFAULTS[cfg.mode]
            if (
                cfg.vlm_provider == "rules"
                or cfg.seam_scorer == "rules"
                or cfg.neural is False
            ):
                normalized_data = dict(data)
                if cfg.vlm_provider == "rules":
                    normalized_data["vlm_provider"] = d_vlm
                if cfg.seam_scorer == "rules":
                    normalized_data["seam_scorer"] = d_scorer
                if cfg.neural is False:
                    normalized_data["neural"] = d_neural
                return AutosewConfig.from_dict(normalized_data)
    return cfg


def save_config(
    config: AutosewConfig,
    config_path: Optional[Union[str, Path]] = None,
    *,
    repo_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Validate and atomically write `AutosewConfig` to JSON on disk."""
    config.validate()
    target = resolve_config_path(config_path, repo_root=repo_root, for_write=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.stem}_",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def apply_config_updates(
    config: AutosewConfig,
    updates: Mapping[str, Any],
    *,
    allowed_keys: Optional[Set[str]] = None,
) -> AutosewConfig:
    """
    Apply partial updates to `config` with strict key validation and R1.1
    mode synchronization.
    """
    if not isinstance(updates, Mapping):
        raise ValueError("Config updates must be a mapping")
    valid_keys = allowed_keys if allowed_keys is not None else set(ALL_CONFIG_KEYS)
    unknown = set(updates.keys()) - set(valid_keys)
    if unknown:
        raise ValueError(f"Unsupported configuration keys: {sorted(unknown)}")

    mode_sync = resolve_mode_settings(
        mode=updates["mode"] if "mode" in updates else None,
        vlm_provider=updates["vlm_provider"] if "vlm_provider" in updates else None,
        seam_scorer=updates["seam_scorer"] if "seam_scorer" in updates else None,
        neural=updates["neural"] if "neural" in updates else None,
        base_config=config,
    )

    merged = config.to_dict()
    for k, v in updates.items():
        merged[k] = v
    merged.update(mode_sync)
    return AutosewConfig.from_dict(merged)


def reset_config(
    config_path: Optional[Union[str, Path]] = None,
    *,
    repo_root: Optional[Union[str, Path]] = None,
) -> Tuple[AutosewConfig, Path]:
    """Reset persisted config file to built-in defaults and return `(config, path)`."""
    cfg = AutosewConfig()
    saved = save_config(cfg, config_path=config_path, repo_root=repo_root)
    return cfg, saved


def resolve_feedback_path(
    config_path: Optional[Union[str, Path]] = None,
    *,
    repo_root: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve `feedback_jsonl_path` from config relative to `repo_root` (never CWD)."""
    root = Path(repo_root).resolve() if repo_root is not None else get_repo_root()
    cfg = load_config(config_path, repo_root=root)
    fb_path = Path(cfg.feedback_jsonl_path).expanduser()
    if fb_path.is_absolute():
        return fb_path
    return (root / fb_path).resolve()


def build_ollama_env_overrides(
    config: AutosewConfig,
    *,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """
    Build `CLO_OLLAMA_*` environment defaults from `config`, forwarding only keys
    that are unset (or empty) in `environ`. Omits `CLO_OLLAMA_KEEP_ALIVE` when None.
    """
    env = environ if environ is not None else os.environ
    overrides: Dict[str, str] = {}

    if not (env.get("CLO_OLLAMA_BASE_URL") or "").strip():
        overrides["CLO_OLLAMA_BASE_URL"] = config.ollama_base_url
    if not (env.get("CLO_OLLAMA_MODEL") or "").strip():
        overrides["CLO_OLLAMA_MODEL"] = config.ollama_model
    if (
        config.ollama_keep_alive is not None
        and not (env.get("CLO_OLLAMA_KEEP_ALIVE") or "").strip()
    ):
        overrides["CLO_OLLAMA_KEEP_ALIVE"] = str(config.ollama_keep_alive)

    return overrides


@contextmanager
def ollama_env_context(
    config: AutosewConfig,
    *,
    enabled: bool = True,
) -> Iterator[Dict[str, str]]:
    """
    Temporarily populate unset `CLO_OLLAMA_*` environment variables for in-process
    `OllamaVLMClassifier` calls, restoring `os.environ` cleanly on exit.
    """
    if not enabled:
        yield {}
        return

    overrides = build_ollama_env_overrides(config, environ=os.environ)
    previous: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            os.environ[k] = v
        yield dict(overrides)
    finally:
        for k, prev in previous.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def resolve_runtime_options(
    *,
    config_path: Optional[Union[str, Path]] = None,
    repo_root: Optional[Union[str, Path]] = None,
    mode: Optional[str] = None,
    vlm_provider: Optional[str] = None,
    seam_scorer: Optional[str] = None,
    neural: Optional[bool] = None,
    auto_repair: Optional[bool] = None,
    category: Optional[str] = None,
    simulate_steps: Optional[int] = None,
    render_diagnostic: Optional[bool] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """
    Resolve effective runtime options with strict precedence:
      1. Explicit arguments / CLI flags
      2. Environment variables (`CLO_AUTOSEW_*`)
      3. `autosew_config.json`
      4. Built-in defaults
    """
    env = environ if environ is not None else os.environ
    cfg = load_config(config_path, repo_root=repo_root)

    # Layer 2: Environment overrides
    env_mode = (env.get("CLO_AUTOSEW_MODE") or "").strip() or None
    env_vlm = (env.get("CLO_AUTOSEW_VLM_PROVIDER") or "").strip() or None
    env_scorer = (env.get("CLO_AUTOSEW_SEAM_SCORER") or "").strip() or None
    env_neural = _parse_env_bool(env.get("CLO_AUTOSEW_NEURAL"), "CLO_AUTOSEW_NEURAL")
    env_auto_repair = _parse_env_bool(
        env.get("CLO_AUTOSEW_AUTO_REPAIR"), "CLO_AUTOSEW_AUTO_REPAIR"
    )
    env_category = (env.get("CLO_AUTOSEW_CATEGORY") or "").strip() or None
    env_steps_raw = (env.get("CLO_AUTOSEW_SIMULATE_STEPS") or "").strip()
    env_steps: Optional[int] = None
    if env_steps_raw:
        try:
            env_steps = _parse_int(
                int(env_steps_raw), "CLO_AUTOSEW_SIMULATE_STEPS", min_value=0, max_value=10000
            )
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer in CLO_AUTOSEW_SIMULATE_STEPS={env_steps_raw!r}"
            ) from exc

    cur_mode_state = resolve_mode_settings(
        mode=env_mode,
        vlm_provider=env_vlm,
        seam_scorer=env_scorer,
        neural=env_neural,
        base_config=cfg,
    )
    after_env_cfg = AutosewConfig.from_dict(
        {
            **cfg.to_dict(),
            **cur_mode_state,
            "category": env_category if env_category is not None else cfg.category,
            "auto_repair": env_auto_repair if env_auto_repair is not None else cfg.auto_repair,
            "simulate_steps": env_steps if env_steps is not None else cfg.simulate_steps,
        }
    )

    # Layer 1: Explicit arguments override env & config
    final_mode_state = resolve_mode_settings(
        mode=mode,
        vlm_provider=vlm_provider,
        seam_scorer=seam_scorer,
        neural=neural,
        base_config=after_env_cfg,
    )
    final_category = (
        _normalize_choice(category, VALID_CATEGORIES, "category")
        if category is not None
        else after_env_cfg.category
    )
    final_auto_repair = (
        _parse_bool(auto_repair, "auto_repair")
        if auto_repair is not None
        else after_env_cfg.auto_repair
    )
    final_steps = (
        _parse_int(simulate_steps, "simulate_steps", min_value=0, max_value=10000)
        if simulate_steps is not None
        else after_env_cfg.simulate_steps
    )
    final_diag = (
        _parse_bool(render_diagnostic, "render_diagnostic")
        if render_diagnostic is not None
        else after_env_cfg.render_diagnostic
    )

    return {
        "mode": final_mode_state["mode"],
        "vlm_provider": final_mode_state["vlm_provider"],
        "seam_scorer": final_mode_state["seam_scorer"],
        "neural": final_mode_state["neural"],
        "category": final_category,
        "auto_repair": final_auto_repair,
        "simulate_steps": final_steps,
        "render_diagnostic": final_diag,
        "ollama_base_url": after_env_cfg.ollama_base_url,
        "ollama_model": after_env_cfg.ollama_model,
        "ollama_keep_alive": after_env_cfg.ollama_keep_alive,
        "web_ui_host": after_env_cfg.web_ui_host,
        "web_ui_port": after_env_cfg.web_ui_port,
        "feedback_jsonl_path": after_env_cfg.feedback_jsonl_path,
        "config": after_env_cfg,
    }


__all__ = [
    "ALL_CONFIG_KEYS",
    "CONFIG_FILENAME",
    "CONFIG_SCHEMA_VERSION",
    "DEFAULT_FEEDBACK_JSONL_PATH",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_WEB_UI_HOST",
    "DEFAULT_WEB_UI_PORT",
    "MODE_DEFAULTS",
    "MUTABLE_WEB_CONFIG_KEYS",
    "VALID_CATEGORIES",
    "VALID_MODES",
    "VALID_SEAM_SCORERS",
    "VALID_VLM_PROVIDERS",
    "AutosewConfig",
    "apply_config_updates",
    "build_ollama_env_overrides",
    "get_repo_root",
    "load_config",
    "ollama_env_context",
    "reset_config",
    "resolve_config_path",
    "resolve_feedback_path",
    "resolve_mode_settings",
    "resolve_runtime_options",
    "save_config",
]
