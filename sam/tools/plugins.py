"""Declarative pure-Python plugin loader (zero-exec AST discovery + explicit run)."""

from __future__ import annotations

import ast
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sam.core.secret_scrubber import scrub_secrets

DEFAULT_PLUGINS_DIR = Path("plugins")


@dataclass(frozen=True)
class PluginSpec:
    """Metadata read safely via AST without importing the module."""

    name: str
    description: str
    path: Path


def _read_plugin_meta(py_file: Path) -> PluginSpec | None:
    try:
        src = py_file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return None

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PLUGIN_META":
                    try:
                        meta = ast.literal_eval(node.value)
                    except (ValueError, SyntaxError):
                        return None
                    if isinstance(meta, dict):
                        name = str(meta.get("name") or py_file.stem).strip()
                        desc = str(meta.get("description") or "").strip()
                        if name and desc:
                            return PluginSpec(name=name, description=desc[:200], path=py_file)
    return None


def discover_plugins(plugins_dir: Path | str = DEFAULT_PLUGINS_DIR) -> list[PluginSpec]:
    """Discover valid declarative plugins without executing Python code."""
    root = Path(plugins_dir)
    if not root.is_dir():
        return []
    found: list[PluginSpec] = []
    for py_file in sorted(root.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        spec = _read_plugin_meta(py_file)
        if spec is not None:
            found.append(spec)
    return found


def run_plugin(
    name: str,
    args: dict[str, Any] | None = None,
    *,
    plugins_dir: Path | str = DEFAULT_PLUGINS_DIR,
) -> str:
    """Explicitly load and invoke `run(args)` on a discovered plugin."""
    target = next((p for p in discover_plugins(plugins_dir) if p.name == name.strip()), None)
    if target is None:
        raise KeyError(f"Plugin not found: {name}")

    spec = importlib.util.spec_from_file_location(f"sam_plugin_{target.name}", target.path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load plugin module: {target.path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "run", None)
    if not callable(fn):
        raise AttributeError(f"Plugin '{target.name}' must define a callable run(args) function.")
    result = fn(dict(args or {}))
    return scrub_secrets(str(result))
