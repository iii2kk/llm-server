from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import time
from pathlib import Path
from typing import Any

from fastapi.responses import JSONResponse

from .command import (
    build_llama_command,
    check_backend_health,
    is_tcp_port_available,
    optional_bool,
    wait_for_backend,
)
from .config import (
    BACKEND_HOST,
    BACKEND_PORT,
    BASE_DIR,
    DEFAULT_MODEL_PURPOSES,
    DEFAULT_LLAMA_BACKEND,
    ENGINE_HOST,
    ENGINES_FILE,
    LLAMA_BIN_DIRS,
    LOG_BUFFER_MAX_BYTES,
    MODEL_LOAD_TIMEOUT_SECONDS,
    MODEL_SETTINGS_FILE,
    RECENT_MODELS_MAX,
)
from .engines import ENGINES, EngineDef, build_engine_launch, resolve_engine
from .logs import BackendLogStore
from .models import (
    normalize_backend_settings,
    resolve_llama_backend,
    resolve_model_reference,
)
from .responses import (
    model_capability_error,
    openai_error_response,
    prefix_log_text,
    prepend_env_path,
)
from .settings_store import (
    load_default_model_ids,
    load_recent_model_ids,
    load_saved_model_settings,
    load_startup_profile,
    resolve_startup_profile_path,
    saved_settings_payload,
    startup_profile_default_models,
    startup_profile_models,
    write_saved_model_settings,
    write_startup_profile,
)

logger = logging.getLogger(__name__)

TERMINATE_TIMEOUT_SECONDS = 15
EXIT_POLL_SECONDS = 0.5


class BackendStopError(RuntimeError):
    """A process group could not be removed, even with SIGKILL."""


def _process_group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _wait_process_group_gone(pgid: int, timeout_seconds: float | None) -> bool:
    deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
    while _process_group_exists(pgid):
        if deadline is not None and time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.1)
    return True


async def _terminate_group(pgid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGTERM)
    if await _wait_process_group_gone(pgid, TERMINATE_TIMEOUT_SECONDS):
        return
    logger.warning("Process group %s did not exit after SIGTERM; sending SIGKILL", pgid)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)
    if not await _wait_process_group_gone(pgid, TERMINATE_TIMEOUT_SECONDS):
        raise BackendStopError(f"Process group {pgid} is still present after SIGKILL")


def backend_stop_error_response(exc: BackendStopError) -> JSONResponse:
    return openai_error_response(
        str(exc),
        status_code=500,
        error_type="backend_stop_error",
        code="backend_stop_failed",
    )


class BackendInstance:
    def __init__(
        self,
        *,
        model_id: str,
        model_path: Path | None,
        engine: EngineDef | None = None,
        aggregate_log_store: BackendLogStore,
    ) -> None:
        self.model_id = model_id
        self.model_path = model_path
        self.engine = engine
        self.port: int | None = None
        self.backend_url: str | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.pgid: int | None = None
        self.command: list[str] = []
        self.settings: dict[str, Any] = {}
        self.started_at: float | None = None
        self.last_used_at: float | None = None
        self.last_exit_code: int | None = None
        self.run_id: int | None = None
        self.effective_mode = "chat"
        self.effective_pooling: str | None = None
        self.effective_mtp = False
        self.mtp_draft_tokens = 3
        self.backend_id = DEFAULT_LLAMA_BACKEND
        self.log_store = BackendLogStore(LOG_BUFFER_MAX_BYTES)
        self.aggregate_log_store = aggregate_log_store
        self._reader_task: asyncio.Task[None] | None = None
        self._health_task: asyncio.Task[None] | None = None
        self._watch_task: asyncio.Task[None] | None = None
        self._reap: tuple[asyncio.subprocess.Process, asyncio.Task[None]] | None = None

    @property
    def exclusive(self) -> bool:
        return self.engine is not None and self.engine.exclusive

    def is_running(self) -> bool:
        return self.process is not None and self.process.returncode is None

    def is_active(self) -> bool:
        return self.is_running() or self.run_id is not None

    def is_reaping(self) -> bool:
        return self.process is not None and self._reap is not None and self._reap[0] is self.process

    def is_current(self, process: asyncio.subprocess.Process | None) -> bool:
        """True if process is this instance's live process and is not being stopped."""
        return (
            process is not None
            and self.process is process
            and process.returncode is None
            and not self.is_reaping()
        )

    async def status(self) -> dict[str, Any]:
        process = self.process
        run_id = self.run_id
        backend_url = self.backend_url
        started_at = self.started_at
        running = process is not None and process.returncode is None
        backend_health = False
        if running and backend_url is not None:
            backend_health = await check_backend_health(backend_url)
            if backend_health and run_id is not None and self.process is process:
                await self.log_store.mark_ready(run_id)
        load = await self.log_store.load_summary()
        if self.process is not process:
            # Restarted or stopped while waiting: take the status again from one run only.
            return await self.status()
        return {
            "model_id": self.model_id,
            "kind": "engine" if self.engine is not None else "gguf",
            "exclusive": self.exclusive,
            "model_path": str(self.model_path) if self.model_path is not None else None,
            "running": running,
            "pid": process.pid if running and process else None,
            "started_at": started_at,
            "last_used_at": self.last_used_at,
            "uptime_seconds": int(time.time() - started_at) if running and started_at else None,
            "last_exit_code": self.last_exit_code,
            "port": self.port,
            "backend_url": backend_url,
            "backend_reachable": backend_health,
            "load_run_id": load["run_id"],
            "load_state": load["state"],
            "load_progress": load["progress"],
            "effective_mode": self.effective_mode,
            "effective_pooling": self.effective_pooling,
            "effective_mtp": self.effective_mtp,
            "mtp_draft_tokens": self.mtp_draft_tokens,
            "backend": self.backend_id,
            "command": self.command,
        }

    def validate_launch(self, settings: dict[str, Any]) -> None:
        """Raise ValueError for settings that cannot be launched, before anything is stopped."""
        if self.engine is None:
            _backend_id, llama_bin_dir = resolve_llama_backend(settings.get("backend"))
            build_llama_command(settings, model=self.model_path, port=0, llama_bin_dir=llama_bin_dir)

    async def spawn(self, settings: dict[str, Any], port: int) -> asyncio.subprocess.Process:
        if self.engine is not None:
            command, env = build_engine_launch(self.engine, port)
            cwd = self.engine.cwd
            backend_id = "engine"
            backend_url = f"http://{ENGINE_HOST}:{port}"
        else:
            backend_id, llama_bin_dir = resolve_llama_backend(settings.get("backend"))
            command = build_llama_command(
                settings,
                model=self.model_path,
                port=port,
                llama_bin_dir=llama_bin_dir,
            )
            env = os.environ.copy()
            env["LD_LIBRARY_PATH"] = prepend_env_path(
                env.get("LD_LIBRARY_PATH", ""),
                str(llama_bin_dir.resolve()),
            )
            cwd = BASE_DIR
            backend_url = f"http://{BACKEND_HOST}:{port}"
        run_id = await self.log_store.start_run()
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                env=env,
                cwd=str(cwd),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError:
            await self.log_store.mark_error(run_id)
            raise
        self.process = process
        self.pgid = process.pid
        self.port = port
        self.backend_url = backend_url
        self.command = command
        self.settings = dict(settings)
        self.effective_mode = str(settings["effective_mode"])
        self.effective_pooling = settings.get("effective_pooling")
        self.effective_mtp = bool(settings.get("effective_mtp"))
        self.mtp_draft_tokens = int(settings.get("mtp_draft_tokens", 3))
        self.backend_id = backend_id
        self.started_at = time.time()
        self.last_used_at = self.started_at
        self.last_exit_code = None
        self.run_id = run_id
        self._reader_task = asyncio.create_task(self._read_process_output(process, run_id))
        self._health_task = asyncio.create_task(self._monitor_backend_health(process, run_id, backend_url))
        self._watch_task = asyncio.create_task(self._watch_exit(process))
        return process

    async def wait_ready(self, process: asyncio.subprocess.Process | None) -> bool:
        if process is None or self.process is not process or self.backend_url is None:
            return False
        timeout = self.engine.load_timeout if self.engine is not None else MODEL_LOAD_TIMEOUT_SECONDS
        reachable = await wait_for_backend(self.backend_url, timeout, process=process)
        if not reachable or self.process is not process or self.is_reaping():
            return False
        if self.run_id is not None:
            await self.log_store.mark_ready(self.run_id)
        return True

    async def stop(self) -> bool:
        """Stop the current process group. Callers must hold the registry start/stop lock."""
        process = self.process
        if process is None:
            await self.log_store.mark_stopped()
            return False
        was_running = process.returncode is None
        # A parent that already exited on its own is an abnormal exit, not a requested stop.
        await self.reap(process, requested=was_running)
        return was_running

    async def reap(self, process: asyncio.subprocess.Process, *, requested: bool = False) -> None:
        if self._reap is None or self._reap[0] is not process:
            if self.process is not process:
                return
            self._reap = (process, asyncio.create_task(self._reap_group(process, requested)))
        await asyncio.shield(self._reap[1])

    async def _reap_group(self, process: asyncio.subprocess.Process, requested: bool) -> None:
        pgid = self.pgid if self.pgid is not None else process.pid
        run_id = self.run_id
        reader_task = self._reader_task
        health_task = self._health_task

        try:
            await _terminate_group(pgid)
        except BackendStopError as exc:
            # Keep the instance active (its port stays reserved) and let a later Stop retry.
            logger.error("Failed to stop %s: %s", self.model_id, exc)
            if self._reap is not None and self._reap[0] is process:
                self._reap = None
            if run_id is not None:
                await self.log_store.mark_error(run_id)
            raise BackendStopError(f"Failed to stop {self.model_id}: {exc}") from exc

        # The group is gone: settle the state even if a helper task failed.
        if health_task is not None:
            health_task.cancel()
            try:
                await health_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.warning("Health monitor for %s failed", self.model_id, exc_info=True)
        if reader_task is not None:
            try:
                await asyncio.wait_for(reader_task, timeout=2)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                reader_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await reader_task
            except Exception:
                logger.warning("Log reader for %s failed", self.model_id, exc_info=True)

        if self.process is process:
            self.last_exit_code = process.returncode
            self.process = None
            self.pgid = None
            self.started_at = None
            self.command = []
            self.run_id = None
        if requested or process.returncode == 0:
            await self.log_store.mark_stopped(run_id)
        else:
            await self.log_store.mark_error(run_id)

    async def _read_process_output(self, process: asyncio.subprocess.Process, run_id: int) -> None:
        if process.stdout is None:
            return
        while True:
            chunk = await process.stdout.read(1024)
            if not chunk:
                break
            text = chunk.decode("utf-8", errors="replace")
            await self.log_store.append(text, run_id)
            await self.aggregate_log_store.append(
                prefix_log_text(self.model_id, text),
                0,
                model_id=self.model_id,
            )

    async def _monitor_backend_health(
        self,
        process: asyncio.subprocess.Process,
        run_id: int,
        backend_url: str,
    ) -> None:
        while process.returncode is None and self.process is process:
            if await check_backend_health(backend_url):
                if process.returncode is None and self.process is process:
                    await self.log_store.mark_ready(run_id)
                return
            await asyncio.sleep(0.5)

    async def _watch_exit(self, process: asyncio.subprocess.Process) -> None:
        while process.returncode is None:
            await asyncio.sleep(EXIT_POLL_SECONDS)
        try:
            await self.reap(process)
        except BackendStopError:
            # Already logged and recorded as an error state by _reap_group(); a later
            # Stop retries. Nobody awaits this task, so do not leave the exception in it.
            pass


class BackendRegistry:
    def __init__(self) -> None:
        self.instances: dict[str, BackendInstance] = {}
        self.saved_settings: dict[str, dict[str, Any]] = load_saved_model_settings()
        self.recent_model_ids: list[str] = load_recent_model_ids()
        self.default_model_ids: dict[str, str] = load_default_model_ids()
        self.aggregate_log_store = BackendLogStore(LOG_BUFFER_MAX_BYTES, echo_stdout=False)
        self._lock = asyncio.Lock()
        # Serializes process start/stop. Readiness waits happen outside this lock.
        self._process_lock = asyncio.Lock()
        self._held_ports: dict[int, int] = {}
        if not LLAMA_BIN_DIRS and not ENGINES:
            raise RuntimeError(
                "No backend is configured. Set LLAMA_BIN_DIR_* to a llama.cpp build with an executable "
                f"llama-server, or define engines in {ENGINES_FILE}."
            )

    async def status(self) -> dict[str, Any]:
        async with self._lock:
            instances = list(self.instances.values())
            default_model_ids = dict(self.default_model_ids)

        statuses = await asyncio.gather(*(instance.status() for instance in instances))
        for status in statuses:
            status["default_for"] = [
                purpose
                for purpose, model_id in default_model_ids.items()
                if model_id == status["model_id"]
            ]
        active = [status for status in statuses if status["running"] or status["load_state"] == "loading"]
        latest = max(active, key=lambda item: item["started_at"] or 0, default=None)
        return {
            "running": any(status["running"] for status in statuses),
            "backend_start_port": BACKEND_PORT,
            "backend_host": BACKEND_HOST,
            "count": len(active),
            "latest_model_id": latest["model_id"] if latest else None,
            "backend_url": latest["backend_url"] if latest else None,
            "backend_reachable": latest["backend_reachable"] if latest else False,
            "default_model_ids": default_model_ids,
            "backends": statuses,
        }

    async def startup_profile_snapshot(self) -> dict[str, Any]:
        async with self._lock:
            instances = sorted(
                [instance for instance in self.instances.values() if instance.is_active()],
                key=lambda instance: instance.started_at or 0,
            )
            default_model_ids = dict(self.default_model_ids)

        models = []
        for instance in instances:
            settings = dict(instance.settings or self.saved_settings.get(instance.model_id, {}))
            settings["model"] = instance.model_id
            models.append(saved_settings_payload(instance.model_id, settings))
        return {
            "version": 1,
            "default_models": {
                purpose: model_id
                for purpose, model_id in sorted(default_model_ids.items())
                if purpose in DEFAULT_MODEL_PURPOSES and model_id
            },
            "models": models,
        }

    async def save_startup_profile(self, path: str | Path | None = None) -> dict[str, Any]:
        snapshot = await self.startup_profile_snapshot()
        profile_path = write_startup_profile(
            path=path,
            models=list(snapshot["models"]),
            default_model_ids=dict(snapshot["default_models"]),
        )
        return {
            "ok": True,
            "path": str(profile_path),
            "count": len(snapshot["models"]),
            "profile": snapshot,
        }

    async def load_startup_profile(self, path: str | Path) -> dict[str, Any]:
        profile_path = resolve_startup_profile_path(path)
        raw = load_startup_profile(profile_path)
        models = startup_profile_models(raw)
        default_model_ids = startup_profile_default_models(raw)
        results = []
        errors = []

        for settings in models:
            try:
                result = await self.start(settings, conflict_if_running=False)
            except (OSError, ValueError, BackendStopError) as exc:
                error = {"model": settings.get("model"), "error": str(exc)}
                errors.append(error)
                logger.warning("Failed to autoload %s from %s: %s", settings.get("model"), profile_path, exc)
                continue
            if isinstance(result, JSONResponse):
                message = result.body.decode("utf-8", errors="replace")
                error = {"model": settings.get("model"), "error": message}
                errors.append(error)
                logger.warning("Failed to autoload %s from %s: %s", settings.get("model"), profile_path, message)
                continue
            results.append({"model": settings.get("model"), **result})

        if default_model_ids is not None:
            async with self._lock:
                self.default_model_ids = default_model_ids
            self._persist_settings()

        return {
            "ok": not errors,
            "path": str(profile_path),
            "loaded": len(results),
            "errors": errors,
            "results": results,
            "default_model_ids": await self.default_model_ids_snapshot(),
        }

    async def start(self, settings: dict[str, Any], *, conflict_if_running: bool = True) -> dict[str, Any] | JSONResponse:
        model_id, model_path, engine = self._resolve_required(settings.get("model"))
        normalized_settings = self._normalize(model_id, model_path, engine, settings)
        if normalized_settings["effective_mode"] == "rerank":
            raise ValueError("rerank models are detected but /v1/rerank is not supported")
        instance = await self._instance_for(model_id, model_path, engine)
        instance.validate_launch(normalized_settings)
        async with self._process_lock:
            spawned = await self._spawn_locked(instance, normalized_settings, conflict_if_running)
        if isinstance(spawned, JSONResponse):
            return spawned
        return await self._finish_start(instance, normalized_settings, spawned)

    async def restart(self, settings: dict[str, Any]) -> dict[str, Any] | JSONResponse:
        model_id, model_path, engine = self._resolve_required(settings.get("model"))
        normalized_settings = self._normalize(model_id, model_path, engine, settings)
        if normalized_settings["effective_mode"] == "rerank":
            raise ValueError("rerank models are detected but /v1/rerank is not supported")
        instance = await self._instance_for(model_id, model_path, engine)
        instance.validate_launch(normalized_settings)
        async with self._process_lock:
            await self._stop_locked(instance)
            spawned = await self._spawn_locked(instance, normalized_settings, True)
        if isinstance(spawned, JSONResponse):
            return spawned
        return await self._finish_start(instance, normalized_settings, spawned)

    async def stop(self, settings: dict[str, Any]) -> dict[str, Any]:
        stop_all = not settings or optional_bool(settings, "all", False)
        if stop_all:
            return await self.stop_all()

        model_id, model_path, engine = self._resolve_required(settings.get("model"))
        instance = await self._instance_for(model_id, model_path, engine)
        async with self._process_lock:
            was_running = await self._stop_locked(instance)
        if not was_running:
            return {
                "ok": True,
                "message": f"Backend is not running for {model_id}",
                "status": await instance.status(),
            }
        return {"ok": True, "status": await instance.status()}

    async def stop_all(self) -> dict[str, Any]:
        async with self._process_lock:
            instances = list(self.instances.values())
            # Try every instance even if one of them cannot be stopped.
            results = await asyncio.gather(
                *(self._stop_locked(instance) for instance in instances),
                return_exceptions=True,
            )
        failures = [result for result in results if isinstance(result, BaseException)]
        for failure in failures:
            if not isinstance(failure, BackendStopError):
                raise failure
        if failures:
            raise BackendStopError("; ".join(str(failure) for failure in failures))
        return {"ok": True, "stopped": len(instances), "status": await self.status()}

    async def _stop_locked(self, instance: BackendInstance) -> bool:
        """Stop and reap an instance. The caller must hold _process_lock."""
        return await instance.stop()

    async def _spawn_locked(
        self,
        instance: BackendInstance,
        settings: dict[str, Any],
        conflict_if_running: bool,
    ) -> tuple[asyncio.subprocess.Process, bool] | JSONResponse:
        """Start a process unless one is already running. The caller must hold _process_lock."""
        process = instance.process
        if process is not None and instance.is_running() and not instance.is_reaping():
            if conflict_if_running:
                return openai_error_response(
                    f"Backend is already running for {instance.model_id}",
                    status_code=409,
                    error_type="conflict_error",
                    code="backend_already_running",
                )
            return process, False
        if instance.is_active():
            await self._stop_locked(instance)

        # Exclusive models never run alongside others; loading and reaping ones count too.
        for other in list(self.instances.values()):
            if other is not instance and other.is_active() and (instance.exclusive or other.exclusive):
                await self._stop_locked(other)

        port = self._allocate_port_locked(ENGINE_HOST if instance.engine is not None else BACKEND_HOST)
        return await instance.spawn(settings, port), True

    async def _wait_started(
        self,
        instance: BackendInstance,
        process: asyncio.subprocess.Process,
    ) -> bool | JSONResponse:
        """Wait for a started process. Returns 503 if it exited before becoming ready."""
        reachable = await instance.wait_ready(process)
        if not reachable and (process.returncode is not None or instance.process is not process):
            await instance.reap(process)
            return openai_error_response(
                f"Backend exited before the model was ready: {instance.model_id} "
                f"(exit code {process.returncode})",
                status_code=503,
                error_type="backend_load_error",
                param="model",
                code="model_load_failed",
            )
        return reachable

    async def _finish_start(
        self,
        instance: BackendInstance,
        settings: dict[str, Any],
        spawned: tuple[asyncio.subprocess.Process, bool],
    ) -> dict[str, Any] | JSONResponse:
        process, created = spawned
        if created:
            self._save_settings(instance.model_id, settings)
        reachable = await self._wait_started(instance, process)
        if isinstance(reachable, JSONResponse):
            return reachable
        return {
            "ok": True,
            "backend_reachable": reachable,
            "status": await instance.status(),
        }

    async def set_default_model(self, settings: dict[str, Any]) -> dict[str, Any]:
        purpose_value = settings.get("purpose")
        model_ref = settings.get("model")
        if model_ref in (None, ""):
            purpose = self._validate_default_purpose(purpose_value)
            async with self._lock:
                changed = self.default_model_ids.pop(purpose, None) is not None
            if changed:
                self._persist_settings()
            return {
                "ok": True,
                "default_model_ids": await self.default_model_ids_snapshot(),
                "status": await self.status(),
            }

        model_id, model_path, engine = self._resolve_required(model_ref)
        async with self._lock:
            instance = self.instances.get(model_id)
            active_mode = instance.effective_mode if instance is not None and instance.is_active() else None

        if active_mode is None:
            normalized = self._normalize(
                model_id,
                model_path,
                engine,
                dict(self.saved_settings.get(model_id, {"model": model_id})),
            )
            active_mode = str(normalized["effective_mode"])
        if active_mode not in DEFAULT_MODEL_PURPOSES:
            raise ValueError(f"{active_mode} models cannot be selected as a default model")

        purpose = active_mode if purpose_value in (None, "", "auto") else self._validate_default_purpose(purpose_value)
        if purpose != active_mode:
            raise ValueError(f"{model_id} is a {active_mode} model and cannot be used for {purpose}")

        async with self._lock:
            self.default_model_ids[purpose] = model_id
        self._persist_settings()
        return {
            "ok": True,
            "default_model_ids": await self.default_model_ids_snapshot(),
            "status": await self.status(),
        }

    async def logs_for(self, model_ref: str | None) -> BackendLogStore | None:
        if not model_ref:
            return self.aggregate_log_store
        resolved = self._resolve(model_ref)
        model_id = resolved[0] if resolved else model_ref
        async with self._lock:
            instance = self.instances.get(model_id)
        if instance is None:
            return None
        return instance.log_store

    async def backend_for_request(
        self,
        model_ref: Any,
        *,
        purpose: str,
    ) -> tuple[BackendInstance | None, JSONResponse | None]:
        resolved = self._resolve(model_ref)
        if resolved is not None:
            model_id, model_path, engine = resolved
            instance = await self._instance_for(model_id, model_path, engine)
            if not instance.is_running():
                try:
                    settings = self._normalize(
                        model_id,
                        model_path,
                        engine,
                        dict(self.saved_settings.get(model_id, {"model": model_id})),
                    )
                    instance.validate_launch(settings)
                except ValueError as exc:
                    return None, openai_error_response(
                        str(exc),
                        param="model",
                        code="invalid_backend_settings",
                    )
                capability_error = model_capability_error(model_id, settings["effective_mode"], purpose)
                if capability_error:
                    return None, capability_error
                try:
                    async with self._process_lock:
                        spawned = await self._spawn_locked(instance, settings, False)
                except OSError as exc:
                    return None, openai_error_response(
                        f"Failed to start backend: {exc}",
                        status_code=500,
                        error_type="backend_start_error",
                        code="backend_start_failed",
                    )
                except BackendStopError as exc:
                    return None, backend_stop_error_response(exc)
                process, created = spawned
                if created:
                    # API-triggered starts use the saved settings as-is and only update Recent.
                    self._mark_recent(model_id)
                try:
                    reachable = await self._wait_started(instance, process)
                except BackendStopError as exc:
                    return None, backend_stop_error_response(exc)
                if isinstance(reachable, JSONResponse):
                    return None, reachable
                if not reachable:
                    return None, openai_error_response(
                        f"Failed to load model: {model_id}",
                        status_code=503,
                        error_type="backend_load_error",
                        param="model",
                        code="model_load_failed",
                    )
            else:
                capability_error = model_capability_error(model_id, instance.effective_mode, purpose)
                if capability_error:
                    return None, capability_error
                process = instance.process
                if not await instance.wait_ready(process):
                    return None, openai_error_response(
                        f"Model is not ready: {model_id}",
                        status_code=503,
                        error_type="backend_load_error",
                        param="model",
                        code="model_load_failed",
                    )
            # No await from here until the caller reserves the port in _forward().
            if not instance.is_current(process):
                return None, self._stopped_before_forward_error(model_id)
            self._mark_recent(model_id)
            instance.last_used_at = time.time()
            return instance, None

        instance = await self.default_active_instance(purpose=purpose)
        selected_default = instance is not None
        if instance is None:
            instance = await self.latest_active_instance(purpose=purpose)
        if instance is None:
            code = "no_embedding_model_loaded" if purpose == "embeddings" else "no_chat_model_loaded"
            return None, openai_error_response(
                f"No {purpose} model is loaded",
                status_code=503,
                error_type="backend_connection_error",
                param="model",
                code=code,
            )
        process = instance.process
        if not await instance.wait_ready(process):
            label = "Default" if selected_default else "Latest"
            return None, openai_error_response(
                f"{label} model is not ready: {instance.model_id}",
                status_code=503,
                error_type="backend_load_error",
                param="model",
                code="model_load_failed",
            )
        # No await from here until the caller reserves the port in _forward().
        if not instance.is_current(process):
            return None, self._stopped_before_forward_error(instance.model_id)
        self._mark_recent(instance.model_id)
        instance.last_used_at = time.time()
        return instance, None

    def _stopped_before_forward_error(self, model_id: str) -> JSONResponse:
        return openai_error_response(
            f"Model was stopped before the request could be forwarded: {model_id}",
            status_code=503,
            error_type="backend_load_error",
            param="model",
            code="model_load_failed",
        )

    async def default_active_instance(self, *, purpose: str) -> BackendInstance | None:
        async with self._lock:
            model_id = self.default_model_ids.get(purpose)
            instance = self.instances.get(model_id or "") if model_id else None
            if instance is None or not instance.is_active() or instance.effective_mode != purpose:
                return None
            return instance

    async def latest_active_instance(self, *, purpose: str | None = None) -> BackendInstance | None:
        async with self._lock:
            active = [
                instance
                for instance in self.instances.values()
                if instance.is_active() and (purpose is None or instance.effective_mode == purpose)
            ]
        return max(active, key=lambda instance: instance.started_at or 0, default=None)

    async def saved_settings_snapshot(self) -> dict[str, dict[str, Any]]:
        async with self._lock:
            return {model_id: dict(settings) for model_id, settings in self.saved_settings.items()}

    async def recent_model_ids_snapshot(self) -> list[str]:
        async with self._lock:
            return list(self.recent_model_ids)

    async def default_model_ids_snapshot(self) -> dict[str, str]:
        async with self._lock:
            return dict(self.default_model_ids)

    def _resolve(self, model_ref: Any) -> tuple[str, Path | None, EngineDef | None] | None:
        """Resolve an explicit model name: an engine ID/alias, then a GGUF reference."""
        if model_ref in (None, "", "local") or not isinstance(model_ref, str):
            return None
        engine = resolve_engine(model_ref)
        if engine is not None:
            return engine.id, None, engine
        resolved = resolve_model_reference(model_ref, self.saved_settings)
        if resolved is not None:
            return resolved[0], resolved[1], None
        return None

    def _resolve_required(self, model_ref: Any) -> tuple[str, Path | None, EngineDef | None]:
        resolved = self._resolve(model_ref)
        if resolved is None:
            raise ValueError("model must be a GGUF file under MODEL_DIR or an engine ID from engines.toml")
        return resolved

    def _normalize(
        self,
        model_id: str,
        model_path: Path | None,
        engine: EngineDef | None,
        settings: dict[str, Any],
    ) -> dict[str, Any]:
        if engine is not None:
            return {"model": model_id, "effective_mode": "chat", "effective_pooling": None, "effective_mtp": False}
        return normalize_backend_settings(model_id, model_path, settings)

    async def _instance_for(
        self,
        model_id: str,
        model_path: Path | None,
        engine: EngineDef | None = None,
    ) -> BackendInstance:
        async with self._lock:
            instance = self.instances.get(model_id)
            if instance is not None:
                return instance
            instance = BackendInstance(
                model_id=model_id,
                model_path=model_path,
                engine=engine,
                aggregate_log_store=self.aggregate_log_store,
            )
            self.instances[model_id] = instance
            return instance

    def hold_port(self, port: int) -> None:
        """Count a port as in use by a forwarded request so no other start takes it."""
        self._held_ports[port] = self._held_ports.get(port, 0) + 1

    def release_port(self, port: int) -> None:
        count = self._held_ports.get(port, 0) - 1
        if count > 0:
            self._held_ports[port] = count
        else:
            self._held_ports.pop(port, None)

    def _allocate_port_locked(self, host: str) -> int:
        used = {
            instance.port
            for instance in self.instances.values()
            if instance.is_active() and instance.port is not None
        }
        port = BACKEND_PORT
        while port in used or self._held_ports.get(port) or not is_tcp_port_available(host, port):
            port += 1
        return port

    def _save_settings(self, model_id: str, settings: dict[str, Any]) -> None:
        self.saved_settings[model_id] = saved_settings_payload(model_id, settings)
        self._mark_recent(model_id, persist=False)
        self._persist_settings()

    def _mark_recent(self, model_id: str, *, persist: bool = True) -> None:
        old = list(self.recent_model_ids)
        self.recent_model_ids = [item for item in self.recent_model_ids if item != model_id]
        self.recent_model_ids.insert(0, model_id)
        self.recent_model_ids = self.recent_model_ids[:RECENT_MODELS_MAX]
        if persist and self.recent_model_ids != old:
            self._persist_settings()

    def _validate_default_purpose(self, value: Any) -> str:
        purpose = "chat" if value in (None, "", "auto") else str(value).strip().lower()
        if purpose not in DEFAULT_MODEL_PURPOSES:
            available = ", ".join(DEFAULT_MODEL_PURPOSES)
            raise ValueError(f"purpose must be one of: {available}")
        return purpose

    def _persist_settings(self) -> None:
        try:
            write_saved_model_settings(self.saved_settings, self.recent_model_ids, self.default_model_ids)
        except OSError as exc:
            logger.warning("Failed to save model settings to %s: %s", MODEL_SETTINGS_FILE, exc)


registry = BackendRegistry()
