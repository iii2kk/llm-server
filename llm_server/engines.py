from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import BASE_DIR, ENGINE_HOST, ENGINES_FILE, MODEL_LOAD_TIMEOUT_SECONDS, PROXY_ENV_NAMES

ENGINE_KEYS = frozenset(("label", "command", "env", "cwd", "aliases", "load_timeout", "exclusive"))


@dataclass(frozen=True)
class EngineDef:
    """An external inference server started from a command defined in engines.toml."""

    id: str
    label: str
    command: tuple[str, ...]
    cwd: Path
    env: dict[str, str]
    aliases: tuple[str, ...]
    load_timeout: float
    exclusive: bool


def _check_name(path: Path, name: Any, what: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise RuntimeError(f"{path}: {what} must be a non-empty string")
    if name == "local":
        raise RuntimeError(f"{path}: {what} must not be 'local'")
    if name.lower().endswith(".gguf"):
        raise RuntimeError(f"{path}: {what} must not end with .gguf: {name}")
    return name


def _string_list(path: Path, engine_id: str, key: str, value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise RuntimeError(f"{path}: engines.{engine_id}.{key} must be an array of strings")
    return tuple(value)


def _engine_def(path: Path, engine_id: str, raw: Any) -> EngineDef:
    if not isinstance(raw, dict):
        raise RuntimeError(f"{path}: engines.{engine_id} must be a table")
    unknown = sorted(set(raw) - ENGINE_KEYS)
    if unknown:
        raise RuntimeError(f"{path}: unknown key(s) in engines.{engine_id}: {', '.join(unknown)}")

    command = _string_list(path, engine_id, "command", raw.get("command", []))
    if not command:
        raise RuntimeError(f"{path}: engines.{engine_id}.command must not be empty")

    env = raw.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in env.items()
    ):
        raise RuntimeError(f"{path}: engines.{engine_id}.env must be a table of strings")

    label = raw.get("label", engine_id)
    if not isinstance(label, str):
        raise RuntimeError(f"{path}: engines.{engine_id}.label must be a string")

    cwd = raw.get("cwd", str(BASE_DIR))
    if not isinstance(cwd, str) or not cwd:
        raise RuntimeError(f"{path}: engines.{engine_id}.cwd must be a non-empty string")

    load_timeout = raw.get("load_timeout", MODEL_LOAD_TIMEOUT_SECONDS)
    if (
        isinstance(load_timeout, bool)
        or not isinstance(load_timeout, int | float)
        or not math.isfinite(load_timeout)
        or load_timeout <= 0
    ):
        raise RuntimeError(f"{path}: engines.{engine_id}.load_timeout must be a finite positive number")

    exclusive = raw.get("exclusive", False)
    if not isinstance(exclusive, bool):
        raise RuntimeError(f"{path}: engines.{engine_id}.exclusive must be true or false")

    aliases = _string_list(path, engine_id, "aliases", raw.get("aliases", []))
    for alias in aliases:
        _check_name(path, alias, f"alias of engines.{engine_id}")

    return EngineDef(
        id=engine_id,
        label=label,
        command=command,
        cwd=Path(cwd).expanduser(),
        env=dict(env),
        aliases=aliases,
        load_timeout=float(load_timeout),
        exclusive=exclusive,
    )


def load_engines(path: Path) -> dict[str, EngineDef]:
    """Read and validate engines.toml. A missing file means no engines."""
    if not path.exists():
        return {}
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except tomllib.TOMLDecodeError as exc:
        raise RuntimeError(f"{path}: {exc}") from exc

    unknown = sorted(set(raw) - {"engines"})
    if unknown:
        raise RuntimeError(f"{path}: unknown top-level key(s): {', '.join(unknown)}")
    tables = raw.get("engines", {})
    if not isinstance(tables, dict):
        raise RuntimeError(f"{path}: engines must be a table")

    engines: dict[str, EngineDef] = {}
    names: set[str] = set()
    for engine_id, table in tables.items():
        _check_name(path, engine_id, "engine ID")
        engine = _engine_def(path, engine_id, table)
        for name in (engine.id, *engine.aliases):
            if name in names:
                raise RuntimeError(f"{path}: duplicate engine ID or alias: {name}")
            names.add(name)
        engines[engine_id] = engine
    return engines


ENGINES = load_engines(ENGINES_FILE)


def resolve_engine(ref: Any) -> EngineDef | None:
    if not isinstance(ref, str):
        return None
    engine = ENGINES.get(ref)
    if engine is not None:
        return engine
    for engine in ENGINES.values():
        if ref in engine.aliases:
            return engine
    return None


def build_engine_launch(engine: EngineDef, port: int) -> tuple[list[str], dict[str, str]]:
    def substitute(value: str) -> str:
        # str.replace instead of str.format: commands may contain other braces.
        return value.replace("{host}", ENGINE_HOST).replace("{port}", str(port))

    command = [substitute(arg) for arg in engine.command]
    env = {key: value for key, value in os.environ.items() if key not in PROXY_ENV_NAMES}
    env.update({key: substitute(value) for key, value in engine.env.items()})
    return command, env


def engine_options() -> list[dict[str, Any]]:
    return [
        {
            "kind": "engine",
            "relative_path": engine.id,
            "display_name": engine.label,
            "name": engine.id,
            "path": " ".join(engine.command),
            "size_bytes": None,
            "effective_mode": "chat",
            "capabilities": ["chat"],
            "exclusive": engine.exclusive,
        }
        for engine in ENGINES.values()
    ]
