from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from starlette.requests import Request

import server
from llm_server import backend as backend_module
from llm_server.command import optional_int
from llm_server import openai_api
from llm_server.engines import EngineDef, build_engine_launch, load_engines
from llm_server.request_logs import (
    RequestResponseLogger,
    decode_response_body,
    read_request_logs,
    request_log_options,
    stream_log_error,
)


@contextlib.contextmanager
def isolated_lifespan():
    """Run the app lifespan (TestClient as a context manager) without touching this machine.

    The real lifespan loads MODEL_STARTUP_FILE (which can start llama-server), deletes
    expired request logs, and stops the global registry's instances on exit.
    """
    with (
        patch("llm_server.app.autoload_startup_profile", AsyncMock()),
        patch("llm_server.app.request_logger", Mock()),
        patch("llm_server.app.registry", SimpleNamespace(stop_all=AsyncMock())),
        patch("llm_server.openai_api.request_logger", Mock()),
    ):
        yield


class EnvironmentTests(unittest.TestCase):
    def test_required_env_rejects_missing_and_empty_values(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "REQUIRED_PATH"):
                server.required_env("REQUIRED_PATH")

        with patch.dict(os.environ, {"REQUIRED_PATH": "  "}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "REQUIRED_PATH"):
                server.required_env("REQUIRED_PATH")

    def test_required_env_returns_configured_value(self) -> None:
        with patch.dict(os.environ, {"REQUIRED_PATH": "~/models"}, clear=True):
            self.assertEqual(server.required_env("REQUIRED_PATH"), "~/models")

    def test_llama_bin_dir_accepts_build_root_or_bin_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            build_dir = Path(temp_dir) / "build-cuda"
            bin_dir = build_dir / "bin"
            bin_dir.mkdir(parents=True)
            llama_server = bin_dir / "llama-server"
            llama_server.write_text("#!/bin/sh\n", encoding="ascii")
            llama_server.chmod(0o755)

            self.assertEqual(server.find_llama_bin_dir(str(build_dir)), bin_dir)
            self.assertEqual(server.find_llama_bin_dir(str(bin_dir)), bin_dir)

    def test_unavailable_llama_backends_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            build_dir = Path(temp_dir) / "build-cuda"
            bin_dir = build_dir / "bin"
            bin_dir.mkdir(parents=True)
            llama_server = bin_dir / "llama-server"
            llama_server.write_text("#!/bin/sh\n", encoding="ascii")
            llama_server.chmod(0o755)

            available = server.available_llama_bin_dirs(
                {
                    "cuda": str(build_dir),
                    "rocm": str(Path(temp_dir) / "missing-rocm"),
                    "rocm-fastmtp": "",
                }
            )

            self.assertEqual(available, {"cuda": bin_dir})


def write_gguf(path: Path, fields: list[tuple[str, int, object]]) -> None:
    with path.open("wb") as handle:
        handle.write(b"GGUF")
        handle.write(struct.pack("<I", 3))
        handle.write(struct.pack("<Q", 0))
        handle.write(struct.pack("<Q", len(fields)))
        for key, value_type, value in fields:
            key_bytes = key.encode()
            handle.write(struct.pack("<Q", len(key_bytes)))
            handle.write(key_bytes)
            handle.write(struct.pack("<I", value_type))
            if value_type == 8:
                value_bytes = str(value).encode()
                handle.write(struct.pack("<Q", len(value_bytes)))
                handle.write(value_bytes)
            elif value_type == 9:
                handle.write(struct.pack("<I", 8))
                handle.write(struct.pack("<Q", len(value)))
                for item in value:
                    value_bytes = str(item).encode()
                    handle.write(struct.pack("<Q", len(value_bytes)))
                    handle.write(value_bytes)
            elif value_type == 4:
                handle.write(struct.pack("<I", int(value)))
            else:
                raise AssertionError(f"unsupported test value type: {value_type}")


class GgufMetadataTests(unittest.TestCase):
    def setUp(self) -> None:
        server.GGUF_METADATA_CACHE.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_embedding_metadata(self) -> None:
        model = self.root / "embedding.gguf"
        write_gguf(
            model,
            [
                ("general.architecture", 8, "gemma-embedding"),
                ("gemma-embedding.embedding_length", 4, 5376),
                ("gemma-embedding.pooling_type", 4, 3),
            ],
        )

        metadata = server.read_gguf_metadata(model)

        self.assertEqual(metadata["architecture"], "gemma-embedding")
        self.assertEqual(metadata["pooling"], "last")
        self.assertEqual(metadata["embedding_dimensions"], 5376)
        self.assertEqual(metadata["detected_mode"], "embeddings")

    def test_pooling_modes_and_corrupt_file(self) -> None:
        for value, name, mode in [
            (1, "mean", "embeddings"),
            (2, "cls", "embeddings"),
            (3, "last", "embeddings"),
            (4, "rank", "rerank"),
        ]:
            with self.subTest(pooling=name):
                model = self.root / f"{name}.gguf"
                write_gguf(
                    model,
                    [
                        ("general.architecture", 8, "bert"),
                        ("bert.pooling_type", 4, value),
                    ],
                )
                metadata = server.read_gguf_metadata(model)
                self.assertEqual(metadata["pooling"], name)
                self.assertEqual(metadata["detected_mode"], mode)

        corrupt = self.root / "corrupt.gguf"
        corrupt.write_bytes(b"not a gguf")
        metadata = server.read_gguf_metadata(corrupt)
        self.assertEqual(metadata["detected_mode"], "chat")
        self.assertIsNotNone(metadata["metadata_error"])

    def test_cache_invalidates_when_file_changes(self) -> None:
        model = self.root / "model.gguf"
        write_gguf(model, [("general.architecture", 8, "llama")])
        first = server.read_gguf_metadata(model)
        self.assertEqual(first["detected_mode"], "chat")

        write_gguf(
            model,
            [
                ("general.architecture", 8, "gemma-embedding"),
                ("gemma-embedding.pooling_type", 4, 3),
            ],
        )
        os.utime(model, None)
        second = server.read_gguf_metadata(model)
        self.assertEqual(second["detected_mode"], "embeddings")

    def test_mtp_metadata(self) -> None:
        model = self.root / "mtp.gguf"
        write_gguf(
            model,
            [
                ("general.architecture", 8, "qwen35"),
                ("qwen35.nextn_predict_layers", 4, 1),
            ],
        )

        metadata = server.read_gguf_metadata(model)

        self.assertTrue(metadata["mtp_supported"])
        self.assertEqual(metadata["mtp_layers"], 1)

    def test_mtp_metadata_after_tokenizer_tokens(self) -> None:
        model = self.root / "mtp-after-tokenizer.gguf"
        write_gguf(
            model,
            [
                ("general.architecture", 8, "qwen35"),
                ("tokenizer.ggml.tokens", 9, ["a", "b"]),
                ("qwen35.nextn_predict_layers", 4, 1),
            ],
        )

        metadata = server.read_gguf_metadata(model)

        self.assertTrue(metadata["mtp_supported"])
        self.assertEqual(metadata["mtp_layers"], 1)


class BackendSettingsTests(unittest.TestCase):
    def setUp(self) -> None:
        server.GGUF_METADATA_CACHE.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.model = self.root / "embedding.gguf"
        write_gguf(
            self.model,
            [
                ("general.architecture", 8, "gemma-embedding"),
                ("gemma-embedding.pooling_type", 4, 3),
            ],
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_normalization_and_command(self) -> None:
        with patch.object(server, "LLAMA_BIN_DIRS", {"cuda": Path("/cuda")}):
            settings = server.normalize_backend_settings(
                "embedding.gguf",
                self.model,
                {"backend": "cuda", "mode": "auto", "pooling": "auto"},
            )
        self.assertEqual(settings["effective_mode"], "embeddings")
        self.assertEqual(settings["effective_pooling"], "last")

        fake_bin_dir = self.root / "bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)
        command = server.build_llama_command(
            settings,
            model=self.model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )
        self.assertIn("--embeddings", command)
        self.assertEqual(command[command.index("--pooling") + 1], "last")
        self.assertNotIn("--direct-io", command)

    def test_rocm_command_enables_direct_io(self) -> None:
        fake_bin_dir = self.root / "rocm-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        with patch.object(server, "LLAMA_BIN_DIRS", {"rocm": fake_bin_dir}):
            command = server.build_llama_command(
                {"backend": "rocm"},
                model=self.model,
                port=9999,
                llama_bin_dir=fake_bin_dir,
            )

        self.assertIn("--direct-io", command)

    def test_cuda_command_does_not_enable_direct_io(self) -> None:
        fake_bin_dir = self.root / "cuda-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        command = server.build_llama_command(
            {"backend": "cuda"},
            model=self.model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )

        self.assertNotIn("--direct-io", command)

    def test_fastmtp_rocm_command_enables_direct_io(self) -> None:
        fake_bin_dir = self.root / "fastmtp-rocm-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        command = server.build_llama_command(
            {"backend": "rocm-fastmtp"},
            model=self.model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )

        self.assertIn("--direct-io", command)

    def test_reasoning_budget_is_added_to_command(self) -> None:
        fake_bin_dir = self.root / "bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        command = server.build_llama_command(
            {"reasoning": "on", "reasoning_budget": 512},
            model=self.model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )

        self.assertEqual(command[command.index("--reasoning-budget") + 1], "512")

    def test_reasoning_budget_rejects_values_below_minus_one(self) -> None:
        fake_bin_dir = self.root / "bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        with self.assertRaisesRegex(ValueError, "reasoning_budget"):
            server.build_llama_command(
                {"reasoning_budget": -2},
                model=self.model,
                port=9999,
                llama_bin_dir=fake_bin_dir,
            )

    def test_reasoning_effort_is_validated_and_added_to_command(self) -> None:
        fake_bin_dir = self.root / "reasoning-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        command = server.build_llama_command(
            {"reasoning_effort": "low"},
            model=self.model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )
        self.assertEqual(command[command.index("--reasoning-effort") + 1], "low")

        with self.assertRaisesRegex(ValueError, "reasoning_effort"):
            server.build_llama_command(
                {"reasoning_effort": "extreme"},
                model=self.model,
                port=9999,
                llama_bin_dir=fake_bin_dir,
            )

    def test_reasoning_preserve_is_added_to_command(self) -> None:
        fake_bin_dir = self.root / "reasoning-preserve-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        enabled = server.build_llama_command(
            {"reasoning_preserve": True},
            model=self.model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )
        disabled = server.build_llama_command(
            {"reasoning_preserve": False},
            model=self.model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )

        self.assertIn("--reasoning-preserve", enabled)
        self.assertIn("--no-reasoning-preserve", disabled)

    def test_mtp_auto_detection_adds_speculative_flags(self) -> None:
        model = self.root / "mtp.gguf"
        write_gguf(
            model,
            [
                ("general.architecture", 8, "qwen35"),
                ("qwen35.nextn_predict_layers", 4, 1),
            ],
        )
        settings = server.normalize_backend_settings(
            "mtp.gguf",
            model,
            {"mtp": "auto", "mtp_draft_tokens": 4},
        )
        self.assertTrue(settings["effective_mtp"])

        fake_bin_dir = self.root / "mtp-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        command = server.build_llama_command(
            settings,
            model=model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )

        self.assertEqual(command[command.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(command[command.index("--spec-draft-n-max") + 1], "4")

    def test_external_mtp_draft_model_is_detected_and_added_to_command(self) -> None:
        model = self.root / "gemma4.gguf"
        draft_model = self.root / "mtp-gemma4.gguf"
        write_gguf(model, [("general.architecture", 8, "gemma4")])
        write_gguf(
            draft_model,
            [
                ("general.architecture", 8, "gemma4-assistant"),
                ("gemma4-assistant.nextn_predict_layers", 4, 4),
            ],
        )

        settings = server.normalize_backend_settings(
            "gemma4.gguf",
            model,
            {"mtp": "auto", "mtp_draft_tokens": 3, "gpu_layers": "all"},
        )

        self.assertTrue(settings["effective_mtp"])
        self.assertEqual(settings["mtp_type"], "external")
        self.assertEqual(settings["mtp_draft_path"], str(draft_model.resolve()))

        fake_bin_dir = self.root / "external-mtp-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        command = server.build_llama_command(
            settings,
            model=model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )

        self.assertEqual(command[command.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(command[command.index("--spec-draft-model") + 1], str(draft_model.resolve()))
        self.assertEqual(command[command.index("--spec-draft-ngl") + 1], "all")

    def test_fastmtp_sidecar_requires_fastmtp_backend(self) -> None:
        model = self.root / "qwen.gguf"
        draft_model = self.root / "Qwen-FastMTP-32K.gguf"
        fields = [
            ("general.architecture", 8, "qwen35"),
            ("qwen35.nextn_predict_layers", 4, 1),
        ]
        write_gguf(model, fields)
        write_gguf(draft_model, fields)
        fake_bin_dir = self.root / "fastmtp-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        with patch.object(
            server,
            "LLAMA_BIN_DIRS",
            {"rocm": fake_bin_dir, "rocm-fastmtp": fake_bin_dir},
        ):
            upstream = server.normalize_backend_settings(
                "qwen.gguf",
                model,
                {"backend": "rocm", "mtp": "auto", "gpu_layers": "all"},
            )
            fastmtp = server.normalize_backend_settings(
                "qwen.gguf",
                model,
                {"backend": "rocm-fastmtp", "mtp": "auto", "gpu_layers": "all"},
            )

        self.assertEqual(upstream["mtp_type"], "embedded")
        self.assertEqual(upstream["mtp_draft_path"], "")
        self.assertEqual(fastmtp["mtp_type"], "fastmtp")
        self.assertEqual(fastmtp["mtp_draft_path"], str(draft_model.resolve()))
        self.assertTrue(server.is_mtp_draft_file(draft_model))

        command = server.build_llama_command(
            fastmtp,
            model=model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )
        self.assertEqual(command[command.index("--spec-draft-model") + 1], str(draft_model.resolve()))
        self.assertEqual(command[command.index("--spec-draft-ngl") + 1], "all")
        self.assertEqual(command[command.index("--spec-draft-p-min") + 1], "0")

    def test_qwen4exp_sidecar_requires_rocmfpx_backend(self) -> None:
        model = self.root / "Qwen3.8-Flash-Next-ROCmFP4-FAST-v2-ple16.gguf"
        draft_model = self.root / "Qwen3.8-Flash-Next-MTP-ROCmFP4-FAST.gguf"
        write_gguf(model, [("general.architecture", 8, "qwen4exp")])
        write_gguf(
            draft_model,
            [
                ("general.architecture", 8, "qwen4exp"),
                ("qwen4exp.nextn_predict_layers", 4, 1),
            ],
        )
        fake_bin_dir = self.root / "rocmfpx-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        with patch.object(
            server,
            "LLAMA_BIN_DIRS",
            {"vulkan": fake_bin_dir, "vulkan-rocmfpx": fake_bin_dir},
        ):
            upstream = server.normalize_backend_settings(
                model.name,
                model,
                {"backend": "vulkan", "mtp": "auto"},
            )
            rocmfpx = server.normalize_backend_settings(
                model.name,
                model,
                {
                    "backend": "vulkan-rocmfpx",
                    "mtp": "auto",
                    "gpu_layers": "all",
                    "cache_type_k": "q8_0",
                    "cache_type_v": "q8_0",
                    "flash_attn": "on",
                },
            )

        self.assertFalse(upstream["effective_mtp"])
        self.assertEqual(rocmfpx["mtp_type"], "qwen4exp-external")
        self.assertEqual(rocmfpx["mtp_draft_path"], str(draft_model.resolve()))
        self.assertEqual(rocmfpx["mtp_draft_tokens"], 4)
        self.assertTrue(server.is_mtp_draft_file(draft_model))

        command = server.build_llama_command(
            rocmfpx,
            model=model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )
        self.assertNotIn("--direct-io", command)
        self.assertEqual(command[command.index("--spec-draft-model") + 1], str(draft_model.resolve()))
        self.assertEqual(command[command.index("--spec-draft-ngl") + 1], "all")
        self.assertEqual(command[command.index("--spec-draft-n-min") + 1], "2")
        self.assertEqual(command[command.index("--spec-draft-n-max") + 1], "4")
        self.assertIn("--spec-draft-adaptive", command)
        self.assertEqual(command[command.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(command[command.index("--cache-type-v") + 1], "q8_0")

        with (
            patch("llm_server.models.MODEL_DIR", self.root),
            patch("llm_server.models.LLAMA_BIN_DIRS", {"vulkan-rocmfpx": fake_bin_dir}),
            patch("llm_server.models.DEFAULT_LLAMA_BACKEND", "vulkan-rocmfpx"),
        ):
            options = server.model_options(
                {model.name: {"backend": "vulkan-rocmfpx", "mtp": "auto"}}
            )
            resolved_draft = server.resolve_model_reference(draft_model.name, {})

        names = {item["name"] for item in options}
        self.assertIn(model.name, names)
        self.assertNotIn(draft_model.name, names)
        self.assertIsNone(resolved_draft)

    def test_cache_types_are_validated(self) -> None:
        fake_bin_dir = self.root / "cache-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        with self.assertRaisesRegex(ValueError, "cache_type_k"):
            server.build_llama_command(
                {"cache_type_k": "not-a-cache-type"},
                model=self.model,
                port=9999,
                llama_bin_dir=fake_bin_dir,
            )

    def test_mtp_off_does_not_add_speculative_flags(self) -> None:
        model = self.root / "mtp-off.gguf"
        write_gguf(
            model,
            [
                ("general.architecture", 8, "qwen35"),
                ("qwen35.nextn_predict_layers", 4, 1),
            ],
        )
        settings = server.normalize_backend_settings("mtp-off.gguf", model, {"mtp": "off"})
        self.assertFalse(settings["effective_mtp"])

        fake_bin_dir = self.root / "mtp-off-bin"
        fake_bin_dir.mkdir()
        llama_server = fake_bin_dir / "llama-server"
        llama_server.write_text("#!/bin/sh\n", encoding="ascii")
        llama_server.chmod(0o755)

        command = server.build_llama_command(
            settings,
            model=model,
            port=9999,
            llama_bin_dir=fake_bin_dir,
        )

        self.assertNotIn("--spec-type", command)

    def test_mtp_on_requires_mtp_metadata(self) -> None:
        model = self.root / "chat.gguf"
        write_gguf(model, [("general.architecture", 8, "llama")])
        with self.assertRaisesRegex(ValueError, "no nextn_predict_layers"):
            server.normalize_backend_settings(
                "chat.gguf",
                model,
                {"mtp": "on"},
            )

    def test_mtp_draft_tokens_must_be_positive_integer(self) -> None:
        model = self.root / "mtp-invalid.gguf"
        write_gguf(
            model,
            [
                ("general.architecture", 8, "qwen35"),
                ("qwen35.nextn_predict_layers", 4, 1),
            ],
        )
        for value in (0, -1, 1.5, True, "x"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "mtp_draft_tokens"):
                    server.normalize_backend_settings(
                        "mtp-invalid.gguf",
                        model,
                        {"mtp_draft_tokens": value},
                    )

    def test_backend_selection_is_normalized_and_validated(self) -> None:
        with patch.object(
            server,
            "LLAMA_BIN_DIRS",
            {"cuda": Path("/cuda"), "vulkan": Path("/vulkan"), "rocm": Path("/rocm")},
        ):
            settings = server.normalize_backend_settings(
                "embedding.gguf",
                self.model,
                {"backend": "rocm", "mode": "auto", "pooling": "auto"},
            )
            self.assertEqual(settings["backend"], "rocm")

            settings = server.normalize_backend_settings(
                "embedding.gguf",
                self.model,
                {"backend": "cuda", "mode": "auto", "pooling": "auto"},
            )
            self.assertEqual(settings["backend"], "cuda")

            with self.assertRaisesRegex(ValueError, "backend must be one of"):
                server.normalize_backend_settings(
                    "embedding.gguf",
                    self.model,
                    {"backend": "metal", "mode": "auto", "pooling": "auto"},
                )

    def test_manual_embedding_requires_pooling_when_unknown(self) -> None:
        model = self.root / "unknown.gguf"
        write_gguf(model, [("general.architecture", 8, "llama")])
        with self.assertRaisesRegex(ValueError, "pooling must be set"):
            server.normalize_backend_settings(
                "unknown.gguf",
                model,
                {"mode": "embeddings", "pooling": "auto"},
            )


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_latest_backend_is_filtered_by_purpose(self) -> None:
        registry = server.BackendRegistry()

        class FakeInstance:
            def __init__(self, mode: str, started_at: float) -> None:
                self.effective_mode = mode
                self.started_at = started_at

            def is_active(self) -> bool:
                return True

        chat = FakeInstance("chat", 20)
        embedding = FakeInstance("embeddings", 10)
        registry.instances = {"chat": chat, "embedding": embedding}

        selected = await registry.latest_active_instance(purpose="embeddings")

        self.assertIs(selected, embedding)

    async def test_default_backend_is_used_before_latest_for_unspecified_model(self) -> None:
        registry = server.BackendRegistry()

        class FakeInstance:
            def __init__(self, model_id: str, started_at: float) -> None:
                self.model_id = model_id
                self.effective_mode = "chat"
                self.started_at = started_at
                self.backend_url = f"http://{model_id}"
                self.last_used_at = None
                self.process = object()

            def is_active(self) -> bool:
                return True

            async def wait_ready(self, process) -> bool:
                return process is self.process

            def is_current(self, process) -> bool:
                return process is self.process

        default = FakeInstance("default.gguf", 10)
        latest = FakeInstance("latest.gguf", 20)
        registry.instances = {"default.gguf": default, "latest.gguf": latest}
        registry.default_model_ids = {"chat": "default.gguf"}

        with patch.object(registry, "_persist_settings"):
            selected, error = await registry.backend_for_request(None, purpose="chat")

        self.assertIsNone(error)
        self.assertIs(selected, default)

    async def test_set_default_model_infers_running_model_purpose(self) -> None:
        registry = server.BackendRegistry()
        registry.default_model_ids = {}

        class FakeInstance:
            model_id = "embedding.gguf"
            effective_mode = "embeddings"

            def is_active(self) -> bool:
                return True

        registry.instances = {"embedding.gguf": FakeInstance()}

        with (
            patch.object(
                registry,
                "_resolve",
                return_value=("embedding.gguf", Path("/tmp/embedding.gguf"), None),
            ),
            patch.object(registry, "_persist_settings"),
            patch.object(registry, "status", AsyncMock(return_value={})),
        ):
            result = await registry.set_default_model({"model": "embedding.gguf"})

        self.assertTrue(result["ok"])
        self.assertEqual(registry.default_model_ids, {"embeddings": "embedding.gguf"})

    async def test_startup_profile_save_uses_active_instances_and_defaults(self) -> None:
        registry = server.BackendRegistry()
        registry.default_model_ids = {"chat": "chat.gguf"}

        class FakeInstance:
            def __init__(self, model_id: str, started_at: float, active: bool = True) -> None:
                self.model_id = model_id
                self.started_at = started_at
                self.settings = {"model": model_id, "backend": "rocm", "ctx_size": 4096}
                self._active = active

            def is_active(self) -> bool:
                return self._active

        registry.instances = {
            "stopped.gguf": FakeInstance("stopped.gguf", 0, active=False),
            "second.gguf": FakeInstance("second.gguf", 20),
            "chat.gguf": FakeInstance("chat.gguf", 10),
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            result = await registry.save_startup_profile(Path(temp_dir) / "startup.json")
            payload = json.loads(Path(result["path"]).read_text(encoding="utf-8"))

        self.assertTrue(result["ok"])
        self.assertEqual([item["model"] for item in payload["models"]], ["chat.gguf", "second.gguf"])
        self.assertEqual(payload["default_models"], {"chat": "chat.gguf"})
        self.assertEqual(payload["models"][0]["ctx_size"], 4096)

    async def test_startup_profile_load_starts_models_and_applies_defaults(self) -> None:
        registry = server.BackendRegistry()

        with tempfile.TemporaryDirectory() as temp_dir:
            profile = Path(temp_dir) / "startup.json"
            profile.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "default_models": {"chat": "chat.gguf", "embeddings": "embed.gguf"},
                        "models": [
                            {"model": "chat.gguf", "backend": "vulkan"},
                            {"model": "embed.gguf", "mode": "embeddings"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            start_mock = AsyncMock(return_value={"ok": True, "backend_reachable": True})
            with (
                patch.object(registry, "start", start_mock),
                patch.object(registry, "_persist_settings"),
            ):
                result = await registry.load_startup_profile(profile)

        self.assertTrue(result["ok"])
        self.assertEqual(result["loaded"], 2)
        self.assertEqual(registry.default_model_ids, {"chat": "chat.gguf", "embeddings": "embed.gguf"})
        start_mock.assert_any_await({"model": "chat.gguf", "backend": "vulkan"}, conflict_if_running=False)
        start_mock.assert_any_await({"model": "embed.gguf", "mode": "embeddings"}, conflict_if_running=False)

    def test_capability_errors(self) -> None:
        response = server.model_capability_error("chat.gguf", "chat", "embeddings")
        self.assertIsNotNone(response)
        self.assertEqual(response.status_code, 400)
        payload = json.loads(response.body)
        self.assertEqual(payload["error"]["code"], "model_not_embedding_capable")


class EmbeddingsApiTests(unittest.TestCase):
    def test_dimensions_is_rejected(self) -> None:
        with isolated_lifespan(), TestClient(server.app) as client:
            response = client.post("/v1/embeddings", json={"input": "hello", "dimensions": 128})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["error"]["code"], "unsupported_parameter")

    def test_embedding_response_is_forwarded(self) -> None:
        instance = type("Instance", (), {"model_id": "embedding.gguf", "backend_url": "http://backend", "port": 18080, "engine": None})()
        backend_response = httpx.Response(
            200,
            json={
                "object": "list",
                "model": "embedding.gguf",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json, headers):
                self.url = url
                self.json = json
                return backend_response

        with (
            patch.object(
                server.registry,
                "backend_for_request",
                AsyncMock(return_value=(instance, None)),
            ),
            patch.object(server.httpx, "AsyncClient", return_value=FakeClient()),
            isolated_lifespan(),
            TestClient(server.app) as client,
        ):
            response = client.post(
                "/v1/embeddings",
                json={"model": "embedding.gguf", "input": ["hello"], "encoding_format": "float"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"][0]["embedding"], [0.1, 0.2])

    def test_embedding_exchange_is_logged_by_model(self) -> None:
        instance = type("Instance", (), {"model_id": "nested/embedding.gguf", "backend_url": "http://backend", "port": 18080, "engine": None})()
        backend_response = httpx.Response(
            200,
            json={
                "object": "list",
                "model": "nested/embedding.gguf",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
            },
        )

        class FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc, tb):
                return False

            async def post(self, url, json, headers):
                return backend_response

        with tempfile.TemporaryDirectory() as log_dir:
            request_logger = RequestResponseLogger(Path(log_dir), retention_days=7)
            with (
                patch.object(
                    server.registry,
                    "backend_for_request",
                    AsyncMock(return_value=(instance, None)),
                ),
                patch.object(server.httpx, "AsyncClient", return_value=FakeClient()),
                isolated_lifespan(),
                patch("llm_server.openai_api.request_logger", request_logger),
                TestClient(server.app) as client,
            ):
                response = client.post(
                    "/v1/embeddings",
                    json={"model": "local", "input": ["hello"], "encoding_format": "float"},
                )

            self.assertEqual(response.status_code, 200)
            log_files = list(Path(log_dir).glob("*.jsonl"))
            self.assertEqual(len(log_files), 1)
            self.assertIn("nested_embedding.gguf", log_files[0].name)
            record = json.loads(log_files[0].read_text(encoding="utf-8").strip())
            self.assertEqual(record["endpoint"], "/v1/embeddings")
            self.assertEqual(record["model"], "nested/embedding.gguf")
            self.assertEqual(record["request"]["model"], "nested/embedding.gguf")
            self.assertEqual(record["request"]["input"], ["hello"])
            self.assertEqual(record["response"]["status_code"], 200)
            self.assertEqual(record["response"]["body"]["data"][0]["embedding"], [0.1, 0.2])


class RequestResponseLoggerTests(unittest.TestCase):
    def test_stream_response_body_is_decoded_to_final_message(self) -> None:
        body = (
            b'data: {"id":"chatcmpl-test","choices":[{"index":0,"delta":{"role":"assistant","content":"Hel"}}]}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"content":"lo"}}]}\n\n'
            b'data: {"choices":[{"index":0,"delta":{"reasoning_content":"thinking"},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
            b"data: [DONE]\n\n"
        )

        decoded = decode_response_body(body, "text/event-stream")

        self.assertEqual(decoded["stream"], True)
        self.assertEqual(decoded["done"], True)
        self.assertEqual(decoded["chunks"], 3)
        self.assertEqual(decoded["choices"][0]["message"]["role"], "assistant")
        self.assertEqual(decoded["choices"][0]["message"]["content"], "Hello")
        self.assertEqual(decoded["choices"][0]["message"]["reasoning_content"], "thinking")
        self.assertEqual(decoded["choices"][0]["finish_reason"], "stop")
        self.assertEqual(decoded["usage"]["total_tokens"], 5)

    def test_stream_lines_are_split_only_on_cr_and_lf(self) -> None:
        text = "a\u2028b\u0085c\u2029d"
        body = (
            'data: {"choices":[{"index":0,"delta":{"content":"' + text + '"}}]}\r\n\r\n'
            "data: [DONE]\r\n\r\n"
        )
        decoded = decode_response_body(body.encode(), "text/event-stream")
        self.assertEqual(decoded["chunks"], 1)
        self.assertTrue(decoded["done"])
        self.assertEqual(decoded["choices"][0]["message"]["content"], text)

    def test_existing_stream_logs_are_decoded_before_compaction(self) -> None:
        sse = (
            'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"hello "}}]}\n\n'
            'data: {"choices":[{"index":0,"delta":{"content":"world"},"finish_reason":"stop"}]}\n\n'
            "data: [DONE]\n\n"
        )

        with tempfile.TemporaryDirectory() as log_dir:
            root = Path(log_dir)
            request_logger = RequestResponseLogger(root, retention_days=7)
            now = time.time()
            request_logger.log(
                request_id="stream",
                endpoint="/v1/chat/completions",
                model_id="model.gguf",
                request_payload={"model": "model.gguf", "stream": True},
                status_code=200,
                response_body=sse,
                started_at=now,
                completed_at=now,
                stream=True,
            )

            data = read_request_logs(log_dir=root)
            body = data["records"][0]["record"]["response"]["body"]
            self.assertEqual(body["choices"][0]["message"]["content"], "hello world")
            self.assertNotIn("omitted", body)

    def test_old_daily_logs_are_deleted_on_write(self) -> None:
        with tempfile.TemporaryDirectory() as log_dir:
            root = Path(log_dir)
            today = date.today()
            old_log = root / f"model-000000000000.{(today - timedelta(days=8)).isoformat()}.jsonl"
            kept_log = root / f"model-000000000000.{(today - timedelta(days=6)).isoformat()}.jsonl"
            old_log.write_text("{}\n", encoding="utf-8")
            kept_log.write_text("{}\n", encoding="utf-8")

            request_logger = RequestResponseLogger(root, retention_days=7)
            request_logger.log(
                request_id="req",
                endpoint="/v1/chat/completions",
                model_id="model.gguf",
                request_payload={"model": "model.gguf"},
                status_code=200,
                response_body={"ok": True},
                started_at=0,
                completed_at=0,
            )

            self.assertFalse(old_log.exists())
            self.assertTrue(kept_log.exists())

    def test_request_log_options_and_filters(self) -> None:
        with tempfile.TemporaryDirectory() as log_dir:
            root = Path(log_dir)
            request_logger = RequestResponseLogger(root, retention_days=7)
            now = time.time()
            request_logger.log(
                request_id="ok",
                endpoint="/v1/chat/completions",
                model_id="model.gguf",
                request_payload={"model": "model.gguf", "messages": [{"role": "user", "content": "hello"}]},
                status_code=200,
                response_body={"choices": [{"message": {"content": "hi"}}]},
                started_at=now - 0.1,
                completed_at=now,
            )
            request_logger.log(
                request_id="error",
                endpoint="/v1/embeddings",
                model_id="embedding.gguf",
                request_payload={"model": "embedding.gguf", "input": ["hello"]},
                status_code=500,
                response_body={"error": {"message": "failed"}},
                started_at=now - 0.2,
                completed_at=now + 1,
                error="backend_error_response",
            )

            options = request_log_options(root)
            self.assertEqual(options["total"], 2)
            self.assertIn("/v1/chat/completions", options["endpoints"])
            self.assertEqual(options["status_counts"], {"success": 1, "error": 1})

            data = read_request_logs(log_dir=root, status="success", query="hello")
            self.assertEqual(data["total"], 1)
            record = data["records"][0]["record"]
            self.assertEqual(record["model"], "model.gguf")
            self.assertEqual(record["status"], "success")

    def test_request_log_reader_compacts_large_numeric_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as log_dir:
            root = Path(log_dir)
            request_logger = RequestResponseLogger(root, retention_days=7)
            now = time.time()
            request_logger.log(
                request_id="embedding",
                endpoint="/v1/embeddings",
                model_id="embedding.gguf",
                request_payload={"model": "embedding.gguf", "input": ["hello"]},
                status_code=200,
                response_body={
                    "data": [
                        {
                            "object": "embedding",
                            "index": 0,
                            "embedding": [float(index) for index in range(128)],
                        }
                    ],
                },
                started_at=now,
                completed_at=now,
            )

            data = read_request_logs(log_dir=root)
            embedding = data["records"][0]["record"]["response"]["body"]["data"][0]["embedding"]
            self.assertEqual(embedding["omitted"], "numeric_array")
            self.assertEqual(embedding["length"], 128)


class WebUiTests(unittest.TestCase):
    def test_ui_and_static_assets_are_served(self) -> None:
        with isolated_lifespan(), TestClient(server.app) as client:
            index = client.get("/")
            request_logs = client.get("/request-logs")
            stylesheet = client.get("/static/app.css")
            script = client.get("/static/app.js")
            request_logs_script = client.get("/static/request-logs.js")

        self.assertEqual(index.status_code, 200)
        self.assertEqual(request_logs.status_code, 200)
        self.assertIn('href="/static/app.css?v=', index.text)
        self.assertIn('src="/static/app.js?v=', index.text)
        self.assertIn('href="/request-logs"', index.text)
        self.assertIn('id="requestLogRows"', request_logs.text)
        self.assertIn('src="/static/request-logs.js?v=', request_logs.text)
        self.assertIn('id="settingsDialog"', index.text)
        self.assertIn('id="modelRows"', index.text)
        self.assertNotIn('id="requestLogRows"', index.text)
        self.assertIn('id="defaultChatModel"', index.text)
        self.assertIn('id="startupProfilePath"', index.text)
        self.assertIn('id="mtp"', index.text)
        self.assertIn('id="mtp_draft_tokens"', index.text)
        self.assertEqual(stylesheet.status_code, 200)
        self.assertIn(".settings-dialog", stylesheet.text)
        self.assertIn(".request-log-table", stylesheet.text)
        self.assertEqual(script.status_code, 200)
        self.assertEqual(request_logs_script.status_code, 200)
        self.assertIn("function connectLogStream()", script.text)
        self.assertIn("function loadRequestLogs(", request_logs_script.text)
        self.assertIn("/api/request-logs", request_logs_script.text)
        self.assertIn("function updateModelRow(", script.text)
        self.assertIn("function setDefaultModel(", script.text)
        self.assertIn("/api/default-model", script.text)
        self.assertIn("function saveStartupProfile(", script.text)
        self.assertIn("/api/startup-profile", script.text)
        self.assertIn("function updateMtpControl()", script.text)
        self.assertNotIn("modelRows.innerHTML", script.text)
        self.assertNotIn("recentRows.innerHTML", script.text)
        self.assertNotIn("backendRows.innerHTML", script.text)
        self.assertIn("setInterval(loadStatus, 5000)", script.text)


FAKE_ENGINE = Path(__file__).resolve().parent / "fake_engine.py"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def process_group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def make_request(
    path: str,
    payload: object = None,
    headers: dict[str, str] | None = None,
    *,
    method: str = "POST",
    query: str = "",
) -> Request:
    body = b"" if payload is None else json.dumps(payload).encode()
    raw_headers = [(b"content-type", b"application/json")]
    raw_headers.extend((key.lower().encode(), value.encode()) for key, value in (headers or {}).items())
    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": query.encode(),
        "headers": raw_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }
    sent = False

    async def receive() -> dict[str, object]:
        nonlocal sent
        if sent:
            await asyncio.sleep(3600)
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(scope, receive)


def response_json(response: object) -> dict:
    return json.loads(response.body)


async def wait_until(predicate, timeout: float = 10.0, interval: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(interval)
    return predicate()


class FakeProcessTestCase(unittest.IsolatedAsyncioTestCase):
    """Runs tests/fake_engine.py as real processes behind a fresh registry.

    GGUF models are faked: model resolution and the llama-server command are
    replaced so that each model name maps to a fake engine command line.
    """

    load_timeout = 10.0

    async def asyncSetUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.fake_args: dict[str, list[str]] = {}
        self.port_base = free_port()
        patches = [
            patch("llm_server.backend.BACKEND_PORT", self.port_base),
            patch("llm_server.backend.TERMINATE_TIMEOUT_SECONDS", 1.0),
            patch("llm_server.backend.MODEL_LOAD_TIMEOUT_SECONDS", self.load_timeout),
            patch("llm_server.backend.write_saved_model_settings"),
            patch("llm_server.backend.resolve_model_reference", self._resolve_fake_model),
            patch("llm_server.backend.normalize_backend_settings", self._normalize_fake_settings),
            patch("llm_server.backend.resolve_llama_backend", lambda value: ("fake", Path(self.temp_dir.name))),
            patch("llm_server.backend.build_llama_command", self._fake_llama_command),
            # Keep the fake engines' output out of the test report.
            patch("llm_server.logs.sys", SimpleNamespace(stdout=io.StringIO())),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        self.engines: dict[str, EngineDef] = {}
        item = patch("llm_server.engines.ENGINES", self.engines)
        item.start()
        self.addCleanup(item.stop)
        self.registry = server.BackendRegistry()
        self.registry.saved_settings = {}
        self.registry.recent_model_ids = []
        self.registry.default_model_ids = {}
        for name in ("openai_api", "admin_api"):
            item = patch(f"llm_server.{name}.registry", self.registry)
            item.start()
            self.addCleanup(item.stop)
        self.request_logger = RequestResponseLogger(Path(self.temp_dir.name) / "request-logs", retention_days=7)
        item = patch("llm_server.openai_api.request_logger", self.request_logger)
        item.start()
        self.addCleanup(item.stop)

    async def asyncTearDown(self) -> None:
        pgids = [instance.pgid for instance in self.registry.instances.values() if instance.pgid]
        await asyncio.wait_for(self.registry.stop_all(), timeout=30)
        for pgid in pgids:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)

    def add_fake_model(self, model_id: str, *args: str) -> None:
        self.fake_args[model_id] = list(args)

    def add_fake_engine(
        self,
        engine_id: str,
        *args: str,
        aliases: tuple[str, ...] = (),
        exclusive: bool = False,
        env: dict[str, str] | None = None,
        load_timeout: float | None = None,
    ) -> EngineDef:
        engine = EngineDef(
            id=engine_id,
            label=f"{engine_id} label",
            command=(sys.executable, str(FAKE_ENGINE), "--host", "{host}", "--port", "{port}", "--name", engine_id, *args),
            cwd=Path(self.temp_dir.name),
            env=dict(env or {}),
            aliases=aliases,
            load_timeout=load_timeout or self.load_timeout,
            exclusive=exclusive,
        )
        self.engines[engine_id] = engine
        return engine

    async def engine_debug(self, instance: server.BackendInstance) -> dict:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{instance.backend_url}/debug")
        return response.json()

    async def exit_parent(self, instance: server.BackendInstance) -> None:
        async with httpx.AsyncClient() as client:
            await client.get(f"{instance.backend_url}/exit-parent")

    def _resolve_fake_model(self, model, saved_settings=None):
        if isinstance(model, str) and model in self.fake_args:
            return model, Path(self.temp_dir.name) / model
        return None

    def _normalize_fake_settings(self, model_id, model_path, settings):
        return {
            **settings,
            "model": model_id,
            "backend": "fake",
            "effective_mode": "chat",
            "effective_pooling": None,
            "effective_mtp": False,
        }

    def _fake_llama_command(self, settings, *, model, port, llama_bin_dir=None):
        optional_int(settings, "ctx_size")  # validate like the real command builder
        args = self.fake_args[model.name]
        if args and args[0].startswith("/"):
            return list(args)
        return [
            sys.executable,
            str(FAKE_ENGINE),
            "--host",
            server.BACKEND_HOST,
            "--port",
            str(port),
            "--name",
            model.name,
            *args,
        ]

    async def start_ready(self, model_id: str) -> server.BackendInstance:
        result = await self.registry.start({"model": model_id})
        self.assertIsInstance(result, dict, getattr(result, "body", result))
        self.assertTrue(result["backend_reachable"])
        return self.registry.instances[model_id]


class ProcessManagementTests(FakeProcessTestCase):
    async def test_start_results(self) -> None:
        self.add_fake_model("missing.gguf", "/nonexistent/llm-server-test-binary")
        self.add_fake_model("exits.gguf", "--exit-immediately", "3")
        self.add_fake_model("slow.gguf", "--ready-delay", "60")

        response = await server.api_start(make_request("/api/start", {"model": "missing.gguf"}), None)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response_json(response)["error"]["code"], "backend_start_failed")
        instance, error = await self.registry.backend_for_request("missing.gguf", purpose="chat")
        self.assertIsNone(instance)
        self.assertEqual(error.status_code, 500)
        self.assertEqual(response_json(error)["error"]["code"], "backend_start_failed")

        started = time.monotonic()
        response = await server.api_start(make_request("/api/start", {"model": "exits.gguf"}), None)
        self.assertEqual(response.status_code, 503)
        body = response_json(response)
        self.assertEqual(body["error"]["code"], "model_load_failed")
        self.assertIn("exit code 3", body["error"]["message"])
        instance, error = await self.registry.backend_for_request("exits.gguf", purpose="chat")
        self.assertEqual(error.status_code, 503)
        self.assertLess(time.monotonic() - started, self.load_timeout)
        self.assertFalse(self.registry.instances["exits.gguf"].is_active())

        with patch("llm_server.backend.MODEL_LOAD_TIMEOUT_SECONDS", 1.0):
            response = await server.api_start(make_request("/api/start", {"model": "slow.gguf"}), None)
            self.assertEqual(response.status_code, 200)
            body = response_json(response)
            self.assertTrue(body["ok"])
            self.assertFalse(body["backend_reachable"])
            self.assertTrue(self.registry.instances["slow.gguf"].is_running())
            instance, error = await self.registry.backend_for_request("slow.gguf", purpose="chat")
            self.assertEqual(error.status_code, 503)
            self.assertTrue(self.registry.instances["slow.gguf"].is_running())

        profile = Path(self.temp_dir.name) / "profile.json"
        profile.write_text(
            json.dumps({"version": 1, "models": [{"model": "missing.gguf"}, {"model": "exits.gguf"}]}),
            encoding="utf-8",
        )
        result = await self.registry.load_startup_profile(profile)
        self.assertFalse(result["ok"])
        self.assertEqual(result["loaded"], 0)
        self.assertEqual(len(result["errors"]), 2)

    async def test_stop_removes_children(self) -> None:
        self.add_fake_model("sleep.gguf", "--child", "sleep")
        self.add_fake_model("stubborn.gguf", "--child", "stubborn")
        for model_id in ("sleep.gguf", "stubborn.gguf"):
            with self.subTest(model=model_id):
                instance = await self.start_ready(model_id)
                pgid = instance.pgid
                result = await self.registry.stop({"model": model_id})
                self.assertTrue(result["ok"])
                self.assertNotIn("message", result)
                self.assertFalse(process_group_exists(pgid))
                self.assertFalse(instance.is_active())
                self.assertEqual(instance.log_store.load_state, "stopped")

    async def test_parent_exit_reaps_stubborn_child(self) -> None:
        self.add_fake_model("orphan.gguf", "--parent-exit-immediately", "--child", "stubborn")
        start_task = asyncio.create_task(self.registry.start({"model": "orphan.gguf"}))
        self.assertTrue(await wait_until(lambda: "orphan.gguf" in self.registry.instances
                                         and self.registry.instances["orphan.gguf"].process is not None
                                         and self.registry.instances["orphan.gguf"].process.returncode is not None))
        instance = self.registry.instances["orphan.gguf"]
        pgid = instance.pgid
        self.assertTrue(instance.is_active())
        self.assertTrue(process_group_exists(pgid))
        result = await start_task
        self.assertEqual(result.status_code, 503)
        self.assertFalse(process_group_exists(pgid))
        self.assertFalse(instance.is_active())
        self.assertEqual(instance.log_store.load_state, "error")

    async def test_parent_exit_after_ready_is_detected(self) -> None:
        self.add_fake_model("late.gguf", "--child", "stubborn")
        instance = await self.start_ready("late.gguf")
        pgid = instance.pgid
        await self.exit_parent(instance)
        self.assertTrue(await wait_until(lambda: not instance.is_active(), timeout=10))
        self.assertFalse(process_group_exists(pgid))
        self.assertEqual(instance.log_store.load_state, "error")
        self.assertEqual(instance.last_exit_code, 3)

    async def test_stuck_process_group_fails_stop_and_can_be_retried(self) -> None:
        self.add_fake_engine("stuck")
        self.add_fake_engine("other")
        stuck = await self.start_ready("stuck")
        other = await self.start_ready("other")
        stuck_pgid = stuck.pgid
        real_exists = backend_module._process_group_exists

        def never_gone(pgid: int) -> bool:
            return True if pgid == stuck_pgid else real_exists(pgid)

        with patch("llm_server.backend._process_group_exists", never_gone):
            started = time.monotonic()
            response = await asyncio.wait_for(
                server.api_stop(make_request("/api/stop", {"model": "stuck"}), None),
                timeout=10,
            )
            self.assertLess(time.monotonic() - started, 10)
            self.assertEqual(response.status_code, 500)
            self.assertEqual(response_json(response)["error"]["code"], "backend_stop_failed")
            self.assertTrue(stuck.is_active())
            self.assertEqual(stuck.log_store.load_state, "error")
            self.assertNotEqual(self.registry._allocate_port_locked("127.0.0.1"), stuck.port)

            # Stop all tries every instance and then reports the failure.
            with self.assertRaises(backend_module.BackendStopError):
                await asyncio.wait_for(self.registry.stop_all(), timeout=10)
            self.assertFalse(other.is_active())
            self.assertTrue(stuck.is_active())

        result = await asyncio.wait_for(self.registry.stop({"model": "stuck"}), timeout=10)
        self.assertTrue(result["ok"])
        self.assertFalse(stuck.is_active())
        self.assertFalse(process_group_exists(stuck_pgid))

    async def test_failed_log_reader_does_not_block_reaping(self) -> None:
        self.add_fake_model("a.gguf")

        async def failing_reader(instance, process, run_id):
            raise BrokenPipeError("stdout closed")

        with patch.object(server.BackendInstance, "_read_process_output", failing_reader):
            a = await self.start_ready("a.gguf")
        pgid = a.pgid
        with self.assertLogs("llm_server.backend", level="WARNING") as logs:
            result = await asyncio.wait_for(self.registry.stop({"model": "a.gguf"}), timeout=10)
        self.assertTrue(result["ok"])
        self.assertIn("Log reader for a.gguf failed", "\n".join(logs.output))
        self.assertFalse(a.is_active())
        self.assertFalse(process_group_exists(pgid))
        await self.start_ready("a.gguf")

    async def test_cancelled_stop_still_reaps(self) -> None:
        self.add_fake_model("stubborn.gguf", "--child", "stubborn")
        instance = await self.start_ready("stubborn.gguf")
        pgid = instance.pgid
        stop_task = asyncio.create_task(self.registry.stop({"model": "stubborn.gguf"}))
        await asyncio.sleep(0.2)
        stop_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await stop_task
        self.assertTrue(process_group_exists(pgid))
        await self.registry.stop_all()
        self.assertFalse(process_group_exists(pgid))
        self.assertFalse(instance.is_active())

    async def test_restart_after_other_model_takes_port(self) -> None:
        self.add_fake_model("a.gguf")
        self.add_fake_model("b.gguf")
        a = await self.start_ready("a.gguf")
        first_port = a.port
        await self.registry.stop({"model": "a.gguf"})
        b = await self.start_ready("b.gguf")
        self.assertEqual(b.port, first_port)
        result = await self.registry.restart({"model": "a.gguf"})
        self.assertTrue(result["backend_reachable"])
        self.assertNotEqual(a.port, b.port)
        self.assertTrue(a.is_running() and b.is_running())

    async def test_status_of_stopped_instance_and_concurrent_restart(self) -> None:
        self.add_fake_model("a.gguf")
        self.add_fake_model("b.gguf")
        a = await self.start_ready("a.gguf")
        await self.registry.stop({"model": "a.gguf"})
        b = await self.start_ready("b.gguf")
        self.assertEqual(a.port, b.port)
        self.assertFalse((await a.status())["backend_reachable"])
        self.assertTrue((await b.status())["backend_reachable"])

        entered = asyncio.Event()
        release = asyncio.Event()

        async def blocking_health(url: str) -> bool:
            entered.set()
            await release.wait()
            return True

        with patch("llm_server.backend.check_backend_health", blocking_health):
            status_task = asyncio.create_task(b.status())
            await entered.wait()
        self.fake_args["b.gguf"] = ["--ready-delay", "60"]
        restart_task = asyncio.create_task(self.registry.restart({"model": "b.gguf"}))
        self.assertTrue(await wait_until(lambda: b.is_running() and b.log_store.load_state == "loading"))
        release.set()
        status = await status_task
        self.assertEqual(b.log_store.load_state, "loading")
        # The status is taken again from the new run instead of mixing both runs.
        self.assertEqual(status["pid"], b.process.pid)
        self.assertEqual(status["port"], b.port)
        self.assertEqual(status["backend_url"], b.backend_url)
        self.assertEqual(status["command"], b.command)
        self.assertEqual(status["load_state"], "loading")
        self.assertFalse(status["backend_reachable"])
        await self.registry.stop({"model": "b.gguf"})
        result = await restart_task
        self.assertEqual(result.status_code, 503)

    async def test_restart_completes_and_waits_for_pending_stop(self) -> None:
        self.add_fake_model("a.gguf")
        a = await self.start_ready("a.gguf")
        old_pgid = a.pgid
        restart_task = asyncio.create_task(self.registry.restart({"model": "a.gguf"}))
        await asyncio.sleep(0)
        stop_task = asyncio.create_task(self.registry.stop({"model": "a.gguf"}))
        stop_result = await asyncio.wait_for(stop_task, timeout=20)
        await asyncio.wait_for(restart_task, timeout=20)
        # The stop ran after the restart had started the new process.
        self.assertNotIn("message", stop_result)
        self.assertFalse(a.is_active())
        self.assertFalse(process_group_exists(old_pgid))

    async def test_concurrent_start_of_same_model(self) -> None:
        self.add_fake_model("a.gguf", "--ready-delay", "0.5")
        first, second = await asyncio.gather(
            self.registry.start({"model": "a.gguf"}),
            self.registry.start({"model": "a.gguf"}),
        )
        results = [first, second]
        conflicts = [item for item in results if isinstance(item, JSONResponse)]
        successes = [item for item in results if isinstance(item, dict)]
        self.assertEqual(len(conflicts), 1)
        self.assertEqual(conflicts[0].status_code, 409)
        self.assertEqual(len(successes), 1)
        instance = self.registry.instances["a.gguf"]
        self.assertEqual(successes[0]["status"]["port"], instance.port)
        self.assertEqual(successes[0]["status"]["backend_url"], instance.backend_url)
        self.assertTrue(successes[0]["backend_reachable"])

    async def test_operations_during_load_are_not_blocked(self) -> None:
        self.add_fake_model("slow.gguf", "--ready-delay", "60")
        start_task = asyncio.create_task(self.registry.start({"model": "slow.gguf"}))
        self.assertTrue(await wait_until(lambda: "slow.gguf" in self.registry.instances
                                         and self.registry.instances["slow.gguf"].is_running()))
        status = await asyncio.wait_for(self.registry.status(), timeout=3)
        self.assertEqual(status["backends"][0]["load_state"], "loading")
        self.assertIsNotNone(await asyncio.wait_for(self.registry.logs_for("slow.gguf"), timeout=3))
        await asyncio.wait_for(self.registry.stop({"model": "slow.gguf"}), timeout=5)
        result = await asyncio.wait_for(start_task, timeout=5)
        self.assertEqual(result.status_code, 503)

    async def test_concurrent_stop_and_restart_keep_last_process_monitored(self) -> None:
        self.add_fake_model("a.gguf")
        a = await self.start_ready("a.gguf")
        await asyncio.gather(
            self.registry.stop({"model": "a.gguf"}),
            self.registry.restart({"model": "a.gguf"}),
        )
        self.assertTrue(a.is_running())
        self.assertTrue(await wait_until(lambda: a.log_store.load_state == "ready"))
        snapshot = await a.log_store.snapshot()
        self.assertIn("listening", "".join(entry["text"] for entry in snapshot["entries"]))


class EngineConfigTests(unittest.TestCase):
    def write_toml(self, text: str) -> Path:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "engines.toml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_load_engines(self) -> None:
        path = self.write_toml(
            """
[engines.yasakani-test]
label = "YASAKANI test"
command = ["/opt/yasakani/launch.sh"]
env = { HOST = "{host}", PORT = "{port}", YASAKANI_API_KEY = "" }
load_timeout = 600
exclusive = true

[engines."qwen-test"]
cwd = "/opt/strata"
command = ["python", "server.py", "--host", "{host}", "--port", "{port}"]
aliases = ["qwen-short"]
"""
        )
        engines = load_engines(path)
        self.assertEqual(list(engines), ["yasakani-test", "qwen-test"])
        yasakani = engines["yasakani-test"]
        self.assertEqual(yasakani.label, "YASAKANI test")
        self.assertEqual(yasakani.command, ("/opt/yasakani/launch.sh",))
        self.assertEqual(yasakani.env["YASAKANI_API_KEY"], "")
        self.assertEqual(yasakani.load_timeout, 600)
        self.assertTrue(yasakani.exclusive)
        self.assertEqual(yasakani.cwd, server.BASE_DIR)
        qwen = engines["qwen-test"]
        self.assertEqual(qwen.label, "qwen-test")
        self.assertEqual(qwen.aliases, ("qwen-short",))
        self.assertEqual(qwen.cwd, Path("/opt/strata"))
        self.assertEqual(qwen.load_timeout, server.MODEL_LOAD_TIMEOUT_SECONDS)
        self.assertFalse(qwen.exclusive)

        self.assertEqual(load_engines(path.parent / "missing.toml"), {})

    def test_load_engines_rejects_invalid_definitions(self) -> None:
        cases = {
            "unknown key": '[engines.a]\ncommand = ["x"]\nhealth = "/health"\n',
            "empty command": "[engines.a]\ncommand = []\n",
            "missing command": '[engines.a]\nlabel = "a"\n',
            "duplicate alias": '[engines.a]\ncommand = ["x"]\naliases = ["b"]\n[engines.b]\ncommand = ["x"]\n',
            "alias equals own id": '[engines.a]\ncommand = ["x"]\naliases = ["a"]\n',
            "local id": '[engines.local]\ncommand = ["x"]\n',
            "local alias": '[engines.a]\ncommand = ["x"]\naliases = ["local"]\n',
            "gguf id": '[engines."model.GGUF"]\ncommand = ["x"]\n',
            "gguf alias": '[engines.a]\ncommand = ["x"]\naliases = ["b.gguf"]\n',
            "empty id": '[engines.""]\ncommand = ["x"]\n',
            "zero load_timeout": '[engines.a]\ncommand = ["x"]\nload_timeout = 0\n',
            "nan load_timeout": '[engines.a]\ncommand = ["x"]\nload_timeout = nan\n',
            "inf load_timeout": '[engines.a]\ncommand = ["x"]\nload_timeout = inf\n',
        }
        for name, text in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(RuntimeError):
                    load_engines(self.write_toml(text))

    def test_build_engine_launch(self) -> None:
        engine = EngineDef(
            id="engine-a",
            label="Engine A",
            command=("serve", "--host", "{host}", "--port", "{port}", "--template", "{not_a_placeholder}"),
            cwd=Path("/tmp"),
            env={"PORT": "{port}", "HOST": "{host}", "SHARED": "from-definition"},
            aliases=(),
            load_timeout=10,
            exclusive=False,
        )
        parent_env = {
            "BACKEND_HOST": "0.0.0.0",
            "MODEL_DIR": "/models/from-shell",
            "PROXY_API_KEY": "proxy-secret",
            "CUDA_VISIBLE_DEVICES": "1",
            "SHARED": "from-parent",
        }
        with patch.dict(os.environ, parent_env):
            command, env = build_engine_launch(engine, 9123)

        self.assertEqual(
            command,
            ["serve", "--host", "127.0.0.1", "--port", "9123", "--template", "{not_a_placeholder}"],
        )
        self.assertEqual(env["HOST"], "127.0.0.1")
        self.assertEqual(env["PORT"], "9123")
        self.assertNotIn("MODEL_DIR", env)
        self.assertNotIn("PROXY_API_KEY", env)
        self.assertNotIn("BACKEND_HOST", env)
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(env["SHARED"], "from-definition")

    def test_proxy_env_names_cover_config_and_app(self) -> None:
        package = Path(server.__file__).resolve().parent / "llm_server"
        names: set[str] = set()
        for filename in ("config.py", "app.py"):
            source = (package / filename).read_text(encoding="utf-8")
            names.update(re.findall(r'(?:os\.getenv|required_env)\(\s*"([A-Z0-9_]+)"', source))
        self.assertIn("MODEL_DIR", names)
        self.assertIn("MODEL_STARTUP_FILE", names)
        self.assertEqual(names - server.PROXY_ENV_NAMES, set())

    def run_import(self, env_overrides: dict[str, str]) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env.update(env_overrides)
        return subprocess.run(
            [sys.executable, "-c", "import server; from llm_server.engines import ENGINES; print(len(ENGINES), repr(server.MODEL_DIR))"],
            cwd=Path(server.__file__).resolve().parent,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def test_config_without_llama_backends(self) -> None:
        no_llama = {
            "LLAMA_BIN_DIR": "",
            "LLAMA_BIN_DIR_CUDA": "",
            "LLAMA_BIN_DIR_VULKAN": "",
            "LLAMA_BIN_DIR_ROCM": "",
            "LLAMA_BIN_DIR_ROCM_FASTMTP": "",
            "MODEL_DIR": "",
        }
        path = self.write_toml('[engines.only-engine]\ncommand = ["/bin/true"]\n')
        result = self.run_import({**no_llama, "ENGINES_FILE": str(path)})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "1 None")

        result = self.run_import({**no_llama, "ENGINES_FILE": str(path.parent / "missing.toml")})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No backend is configured", result.stderr)


class EngineResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        server.GGUF_METADATA_CACHE.clear()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        (root / "nested").mkdir()
        write_gguf(root / "nested" / "chat.gguf", [("general.architecture", 8, "llama")])
        engine = EngineDef(
            id="engine-a",
            label="Engine A",
            command=("serve",),
            cwd=root,
            env={},
            aliases=("short-a",),
            load_timeout=10,
            exclusive=True,
        )
        for item in (
            patch("llm_server.models.MODEL_DIR", root),
            patch("llm_server.engines.ENGINES", {"engine-a": engine}),
        ):
            item.start()
            self.addCleanup(item.stop)
        self.registry = server.BackendRegistry()
        self.registry.saved_settings = {}
        self.engine = engine
        self.root = root

    def test_engine_and_gguf_resolution(self) -> None:
        self.assertEqual(self.registry._resolve("engine-a"), ("engine-a", None, self.engine))
        self.assertEqual(self.registry._resolve("short-a"), ("engine-a", None, self.engine))
        chat = (self.root / "nested" / "chat.gguf").resolve()
        self.assertEqual(self.registry._resolve("nested/chat.gguf"), ("nested/chat.gguf", chat, None))
        self.assertEqual(self.registry._resolve("chat.gguf"), ("nested/chat.gguf", chat, None))
        self.assertEqual(self.registry._resolve(str(chat)), ("nested/chat.gguf", chat, None))
        for ref in (None, "", "local", "unknown", 3):
            with self.subTest(ref=ref):
                self.assertIsNone(self.registry._resolve(ref))

    def test_model_lists_include_engines(self) -> None:
        async def fetch() -> tuple[dict, dict]:
            with patch("llm_server.openai_api.registry", self.registry), patch("llm_server.admin_api.registry", self.registry):
                v1 = await server.v1_models(None)
                api = await server.api_models(None)
            self.assertEqual(v1.status_code, 200)
            self.assertEqual(api.status_code, 200)
            return response_json(v1), response_json(api)

        v1, api = asyncio.run(fetch())
        self.assertEqual([item["id"] for item in v1["data"]], ["engine-a", "nested/chat.gguf"])
        self.assertEqual(
            v1["data"][0],
            {
                "id": "engine-a",
                "object": "model",
                "created": 0,
                "owned_by": "local",
                "architecture": None,
                "pooling": None,
                "embedding_dimensions": None,
                "detected_mode": "chat",
                "effective_mode": "chat",
                "capabilities": ["chat"],
            },
        )
        self.assertEqual(api["models"][0]["kind"], "engine")
        self.assertEqual(api["models"][0]["display_name"], "Engine A")
        self.assertTrue(api["models"][0]["exclusive"])
        self.assertEqual(api["models"][1]["relative_path"], "nested/chat.gguf")

        with patch("llm_server.models.MODEL_DIR", None), patch("llm_server.admin_api.MODEL_DIR", None):
            v1, api = asyncio.run(fetch())
        self.assertEqual([item["id"] for item in v1["data"]], ["engine-a"])
        self.assertEqual([item["relative_path"] for item in api["models"]], ["engine-a"])
        self.assertEqual(api["model_dir"], "")


class EngineProcessTests(FakeProcessTestCase):
    async def test_engine_start_forward_and_stop(self) -> None:
        self.add_fake_engine("engine-a", aliases=("short-a",), env={"ENGINE_FLAG": "{port}"})
        with patch.dict(os.environ, {"MODEL_DIR": "/models/from-shell", "PROXY_API_KEY": "x", "KEEP_ME": "1"}):
            response = await server.chat_completions(
                make_request("/v1/chat/completions", {"model": "short-a", "messages": []}),
                None,
            )
        self.assertEqual(response.status_code, 200)
        body = response_json(response)
        self.assertEqual(body["engine"], "engine-a")
        self.assertEqual(body["json"]["model"], "engine-a")
        instance = self.registry.instances["engine-a"]
        self.assertTrue(instance.backend_url.startswith("http://127.0.0.1:"))
        status = await instance.status()
        self.assertEqual(status["kind"], "engine")
        self.assertEqual(status["backend"], "engine")
        self.assertIsNone(status["model_path"])

        debug = await self.engine_debug(instance)
        self.assertEqual(debug["cwd"], self.temp_dir.name)
        self.assertEqual(debug["env"]["ENGINE_FLAG"], str(instance.port))
        self.assertEqual(debug["env"]["KEEP_ME"], "1")
        self.assertNotIn("MODEL_DIR", debug["env"])
        self.assertNotIn("PROXY_API_KEY", debug["env"])
        self.assertEqual(debug["argv"][debug["argv"].index("--host") + 1], "127.0.0.1")

        pgid = instance.pgid
        result = await self.registry.stop({"model": "engine-a"})
        self.assertTrue(result["ok"])
        self.assertFalse(process_group_exists(pgid))

        response = await server.embeddings(
            make_request("/v1/embeddings", {"model": "engine-a", "input": "x"}),
            None,
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response_json(response)["error"]["code"], "model_not_embedding_capable")

    async def test_default_max_tokens_only_for_gguf(self) -> None:
        self.add_fake_engine("engine-a")
        self.add_fake_model("chat.gguf")

        async def forwarded(payload: dict) -> dict:
            response = await server.chat_completions(make_request("/v1/chat/completions", payload), None)
            self.assertEqual(response.status_code, 200, response.body)
            return response_json(response)["json"]

        gguf = await forwarded({"model": "chat.gguf", "messages": []})
        self.assertEqual(gguf["max_tokens"], server.DEFAULT_MAX_TOKENS)
        gguf = await forwarded({"model": "chat.gguf", "messages": [], "grammar": "root ::= \"a\""})
        self.assertEqual(gguf["max_tokens"], server.GRAMMAR_DEFAULT_MAX_TOKENS)
        gguf = await forwarded({"model": "chat.gguf", "messages": [], "max_tokens": 7})
        self.assertEqual(gguf["max_tokens"], 7)
        engine = await forwarded({"model": "engine-a", "messages": []})
        self.assertNotIn("max_tokens", engine)

    async def test_authorization_is_not_forwarded_to_engines(self) -> None:
        self.add_fake_engine("engine-a")
        self.add_fake_model("chat.gguf")
        headers = {"Authorization": "Bearer proxy-secret"}
        with patch("llm_server.responses.PROXY_API_KEY", "proxy-secret"):
            engine = await server.chat_completions(
                make_request("/v1/chat/completions", {"model": "engine-a", "messages": []}, headers),
                headers["Authorization"],
            )
            gguf = await server.chat_completions(
                make_request("/v1/chat/completions", {"model": "chat.gguf", "messages": []}, headers),
                headers["Authorization"],
            )
        self.assertEqual(engine.status_code, 200)
        self.assertNotIn("authorization", response_json(engine)["headers"])
        self.assertEqual(response_json(gguf)["headers"]["authorization"], "Bearer proxy-secret")

    async def test_stream_is_relayed_incrementally(self) -> None:
        self.add_fake_engine("engine-a")
        response = await server.chat_completions(
            make_request(
                "/v1/chat/completions",
                {"model": "engine-a", "messages": [], "stream": True, "fake_wait_release": True},
            ),
            None,
        )
        self.assertEqual(response.status_code, 200)
        # The engine holds the rest of the stream until /release is called, so the
        # first chunk can only arrive here if the proxy relays without buffering.
        body = response.body_iterator
        first = await asyncio.wait_for(anext(body), timeout=5)
        self.assertIn(b"Hel", first)
        self.assertNotIn(b"[DONE]", first)
        async with httpx.AsyncClient() as client:
            await client.get(f"{self.registry.instances['engine-a'].backend_url}/release")
        chunks = [first]
        async for chunk in body:
            chunks.append(chunk)
        self.assertIn(b"[DONE]", b"".join(chunks))
        self.assertEqual(self.registry._held_ports, {})

    async def test_stream_cleanup_when_client_is_gone_before_first_chunk(self) -> None:
        self.add_fake_engine("engine-a")
        opened: list[tuple[httpx.AsyncClient, httpx.Response]] = []
        original_send = httpx.AsyncClient.send

        async def recording_send(client, request, *args, **kwargs):
            response = await original_send(client, request, *args, **kwargs)
            if request.url.path == "/v1/chat/completions":
                opened.append((client, response))
            return response

        with patch.object(httpx.AsyncClient, "send", recording_send):
            response = await server.chat_completions(
                make_request(
                    "/v1/chat/completions",
                    {"model": "engine-a", "messages": [], "stream": True, "fake_delay": 0.5, "fake_tag": "gone"},
                ),
                None,
            )
        self.assertEqual(self.registry._held_ports, {self.registry.instances["engine-a"].port: 1})

        async def receive() -> dict:
            await asyncio.sleep(3600)
            return {"type": "http.disconnect"}

        async def failing_send(message: dict) -> None:
            raise OSError("client went away")

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}}
        with self.assertRaises(Exception):
            await response(scope, receive, failing_send)

        self.assertEqual(self.registry._held_ports, {})
        self.assertEqual(len(opened), 1)
        client, backend_response = opened[0]
        self.assertTrue(backend_response.is_closed)
        self.assertTrue(client.is_closed)
        records = read_request_logs(log_dir=self.request_logger.log_dir)["records"]
        self.assertEqual(records[0]["record"]["error"], "client_disconnected")

    async def test_admin_api_resolution_errors_do_not_stop_models(self) -> None:
        self.add_fake_engine("engine-a")
        instance = await self.start_ready("engine-a")
        for handler, path, payload in (
            (server.api_start, "/api/start", {"model": "missing"}),
            (server.api_restart, "/api/restart", {"model": "missing"}),
            (server.api_stop, "/api/stop", {"model": "missing"}),
            (server.api_default_model, "/api/default-model", {"model": "missing"}),
        ):
            with self.subTest(path=path):
                response = await handler(make_request(path, payload), None)
                self.assertEqual(response.status_code, 400)
                self.assertTrue(instance.is_running())

        await self.registry.set_default_model({"model": "engine-a"})
        self.assertEqual(self.registry.default_model_ids, {"chat": "engine-a"})
        response = await server.api_default_model(make_request("/api/default-model", {"purpose": "chat"}), None)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.registry.default_model_ids, {})

        response = await server.api_stop(make_request("/api/stop"), None)
        self.assertEqual(response.status_code, 200)
        self.assertFalse(instance.is_active())


class ExclusiveStartTests(FakeProcessTestCase):
    async def test_exclusive_engine_stops_other_models(self) -> None:
        self.add_fake_model("chat.gguf")
        self.add_fake_engine("shared")
        self.add_fake_engine("big", exclusive=True)
        gguf = await self.start_ready("chat.gguf")
        shared = await self.start_ready("shared")
        self.assertTrue(gguf.is_running() and shared.is_running())

        big = await self.start_ready("big")
        self.assertFalse(gguf.is_active())
        self.assertFalse(shared.is_active())
        self.assertTrue((await big.status())["exclusive"])

        await self.start_ready("chat.gguf")
        self.assertFalse(big.is_active())
        self.assertTrue(gguf.is_running())

    async def test_invalid_settings_do_not_stop_running_models(self) -> None:
        self.add_fake_engine("big", exclusive=True)
        self.add_fake_model("chat.gguf")
        big = await self.start_ready("big")
        bad = {"model": "chat.gguf", "ctx_size": "abc"}

        response = await server.api_start(make_request("/api/start", bad), None)
        self.assertEqual(response.status_code, 400)
        self.assertTrue(big.is_running())

        self.registry.saved_settings["chat.gguf"] = dict(bad)
        response = await server.chat_completions(
            make_request("/v1/chat/completions", {"model": "chat.gguf", "messages": []}), None
        )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response_json(response)["error"]["code"], "invalid_backend_settings")
        self.assertTrue(big.is_running())
        del self.registry.saved_settings["chat.gguf"]

        chat = await self.start_ready("chat.gguf")
        self.assertFalse(big.is_active())
        pgid = chat.pgid
        response = await server.api_restart(make_request("/api/restart", bad), None)
        self.assertEqual(response.status_code, 400)
        self.assertTrue(chat.is_running())
        self.assertEqual(chat.pgid, pgid)

    async def test_exclusive_start_waits_for_reaping(self) -> None:
        self.add_fake_engine("orphan", "--child", "stubborn")
        self.add_fake_engine("big", exclusive=True)
        orphan = await self.start_ready("orphan")
        pgid = orphan.pgid
        await self.exit_parent(orphan)
        self.assertTrue(await wait_until(lambda: orphan.process is not None and orphan.process.returncode is not None))
        self.assertTrue(orphan.is_active())
        await self.start_ready("big")
        self.assertFalse(process_group_exists(pgid))
        self.assertFalse(orphan.is_active())
        self.assertEqual(orphan.log_store.load_state, "error")

    async def test_switch_after_autostart_ready_does_not_reach_new_engine(self) -> None:
        self.add_fake_engine("a", exclusive=True)
        self.add_fake_engine("b", exclusive=True)
        entered = asyncio.Event()
        release = asyncio.Event()
        original_wait_ready = server.BackendInstance.wait_ready

        async def pausing_wait_ready(instance, process):
            ready = await original_wait_ready(instance, process)
            if instance.model_id == "a" and ready:
                entered.set()
                await release.wait()
            return ready

        with patch.object(server.BackendInstance, "wait_ready", pausing_wait_ready):
            request_task = asyncio.create_task(
                server.chat_completions(make_request("/v1/chat/completions", {"model": "a", "messages": []}), None)
            )
            await asyncio.wait_for(entered.wait(), timeout=10)
            a_port = self.registry.instances["a"].port
            b = await self.start_ready("b")
            self.assertEqual(b.port, a_port)
            release.set()
            response = await asyncio.wait_for(request_task, timeout=10)

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response_json(response)["error"]["code"], "model_load_failed")
        self.assertEqual((await self.engine_debug(b))["received"], [])
        self.assertEqual(self.registry._held_ports, {})

    async def test_switch_while_loading_fails_pending_request(self) -> None:
        self.add_fake_engine("a", "--ready-delay", "60", exclusive=True)
        self.add_fake_engine("b", exclusive=True)
        request_task = asyncio.create_task(
            server.chat_completions(make_request("/v1/chat/completions", {"model": "a", "messages": []}), None)
        )
        self.assertTrue(await wait_until(lambda: "a" in self.registry.instances and self.registry.instances["a"].is_running()))
        b = await self.start_ready("b")
        response = await asyncio.wait_for(request_task, timeout=10)
        self.assertEqual(response.status_code, 503)
        self.assertEqual((await self.engine_debug(b))["received"], [])

    async def test_switch_while_forwarding_does_not_reach_new_engine(self) -> None:
        self.add_fake_engine("a", exclusive=True)
        self.add_fake_engine("b", exclusive=True)
        self.add_fake_engine("c", exclusive=True)
        a = await self.start_ready("a")
        a_port = a.port
        entered = asyncio.Event()
        release = asyncio.Event()
        original_post = httpx.AsyncClient.post

        async def blocking_post(client, url, *args, **kwargs):
            if str(url).endswith("/v1/chat/completions"):
                entered.set()
                await release.wait()
            return await original_post(client, url, *args, **kwargs)

        with patch.object(httpx.AsyncClient, "post", blocking_post):
            request_task = asyncio.create_task(
                server.chat_completions(make_request("/v1/chat/completions", {"model": "a", "messages": []}), None)
            )
            await asyncio.wait_for(entered.wait(), timeout=10)
            c = await self.start_ready("c")
            self.assertNotEqual(c.port, a_port)
            b = await self.start_ready("b")
            self.assertNotEqual(b.port, a_port)
            release.set()
            response = await asyncio.wait_for(request_task, timeout=10)

        self.assertEqual(response.status_code, 503)
        self.assertEqual((await self.engine_debug(b))["received"], [])
        self.assertEqual(self.registry._held_ports, {})
        self.assertEqual(self.registry._allocate_port_locked("127.0.0.1"), a_port)


ANTHROPIC_STREAM = (
    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant",'
    '"model":"engine-a","content":[],"stop_reason":null,"usage":{"input_tokens":5,"output_tokens":0}}}\n\n'
    'event: ping\ndata: {"type":"ping"}\n\n'
    'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}\n\n'
    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hel"}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"lo"}}\n\n'
    'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}\n\n'
    'event: content_block_start\ndata: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{}}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"city\\": "}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"\\"Tokyo\\"}"}}\n\n'
    'event: content_block_stop\ndata: {"type":"content_block_stop","index":2}\n\n'
    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":9}}\n\n'
    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)
RESPONSES_STREAM = (
    'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_1","object":"response","status":"in_progress","output":[]}}\n\n'
    'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"Hel"}\n\n'
    'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"lo"}\n\n'
    'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_1","object":"response","status":"completed",'
    '"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"Hello"}]}],'
    '"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}}\n\n'
)


class StreamDecodeTests(unittest.TestCase):
    def test_anthropic_stream_is_rebuilt(self) -> None:
        decoded = decode_response_body(ANTHROPIC_STREAM.encode(), "text/event-stream", "/v1/messages")
        self.assertTrue(decoded["done"])
        self.assertEqual(decoded["id"], "msg_1")
        self.assertEqual(decoded["stop_reason"], "tool_use")
        self.assertEqual(decoded["usage"], {"input_tokens": 5, "output_tokens": 9})
        self.assertEqual(
            decoded["content"],
            [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "Hello"},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Tokyo"}},
            ],
        )
        self.assertNotIn("error", decoded)
        self.assertIsNone(stream_log_error(decoded, "text/event-stream"))

        first_event = ANTHROPIC_STREAM.split("\n\n")[0] + "\n\n"
        cut = decode_response_body(first_event.encode(), "text/event-stream", "/v1/messages")
        self.assertFalse(cut["done"])
        self.assertEqual(cut["content"], [])
        self.assertEqual(cut["usage"]["input_tokens"], 5)
        self.assertEqual(stream_log_error(cut, "text/event-stream"), "stream_incomplete")

    def test_responses_stream_is_rebuilt(self) -> None:
        decoded = decode_response_body(RESPONSES_STREAM.encode(), "text/event-stream", "/v1/responses")
        self.assertTrue(decoded["done"])
        self.assertEqual(decoded["status"], "completed")
        self.assertEqual(decoded["output"][0]["content"][0]["text"], "Hello")
        self.assertEqual(decoded["usage"]["total_tokens"], 7)
        self.assertNotIn("output_text", decoded)

        cut_text = "\n\n".join(RESPONSES_STREAM.split("\n\n")[:3]) + "\n\n"
        cut = decode_response_body(cut_text.encode(), "text/event-stream", "/v1/responses")
        self.assertFalse(cut["done"])
        self.assertEqual(cut["output_text"], "Hello")
        self.assertEqual(stream_log_error(cut, "text/event-stream"), "stream_incomplete")

    def test_stream_failure_events(self) -> None:
        cases = [
            ("/v1/chat/completions", 'data: {"error":{"message":"boom"}}\n\n'),
            ("/v1/messages", 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"boom"}}\n\n'),
            ("/v1/responses", 'data: {"type":"response.failed","response":{"id":"r","status":"failed","error":{"code":"x","message":"boom"}}}\n\n'),
            ("/v1/responses", 'data: {"type":"error","code":"x","message":"boom"}\n\n'),
        ]
        for endpoint, text in cases:
            with self.subTest(endpoint=endpoint, text=text):
                decoded = decode_response_body(text.encode(), "text/event-stream", endpoint)
                self.assertIn("boom", json.dumps(decoded["error"]))
                self.assertEqual(stream_log_error(decoded, "text/event-stream"), "stream_error_event")


class AuthTests(unittest.TestCase):
    def test_x_api_key_is_accepted_only_by_v1_routes(self) -> None:
        client = TestClient(server.app)
        with (
            patch("llm_server.responses.PROXY_API_KEY", "proxy-secret"),
            patch.object(
                server.registry,
                "backend_for_request",
                AsyncMock(return_value=(None, server.openai_error_response("none", status_code=503))),
            ),
        ):
            self.assertEqual(client.get("/v1/models", headers={"x-api-key": "proxy-secret"}).status_code, 200)
            self.assertEqual(
                client.get("/v1/models", headers={"Authorization": "Bearer proxy-secret"}).status_code, 200
            )
            self.assertEqual(client.get("/v1/models", headers={"x-api-key": "wrong"}).status_code, 401)
            self.assertEqual(client.get("/v1/models").status_code, 401)
            for path in ("/v1/messages", "/v1/messages/count_tokens", "/v1/responses", "/v1/chat/completions"):
                with self.subTest(path=path):
                    ok = client.post(path, json={"model": "x"}, headers={"x-api-key": "proxy-secret"})
                    self.assertEqual(ok.status_code, 503)
                    bearer = client.post(path, json={"model": "x"}, headers={"Authorization": "Bearer proxy-secret"})
                    self.assertEqual(bearer.status_code, 503)
                    wrong = client.post(path, json={"model": "x"}, headers={"x-api-key": "wrong"})
                    self.assertEqual(wrong.status_code, 401)
                    self.assertEqual(wrong.json()["error"]["code"], "invalid_api_key")

            self.assertEqual(client.get("/api/status", headers={"x-api-key": "proxy-secret"}).status_code, 401)

            async def logs_stream(query: str):
                return await server.api_logs_stream(make_request("/api/logs/stream", method="GET", query=query), None)

            self.assertEqual(asyncio.run(logs_stream("api_key=proxy-secret")).status_code, 200)
            self.assertEqual(asyncio.run(logs_stream("api_key=wrong")).status_code, 401)


class PassThroughApiTests(FakeProcessTestCase):
    def log_record(self, tag: str) -> dict:
        records = read_request_logs(log_dir=self.request_logger.log_dir, limit=500)["records"]
        matches = [item["record"] for item in records if item["record"]["request"].get("fake_tag") == tag]
        self.assertEqual(len(matches), 1, tag)
        return matches[0]

    async def post(self, path: str, payload: dict, headers: dict[str, str] | None = None):
        handlers = {
            "/v1/chat/completions": server.chat_completions,
            "/v1/messages": openai_api.messages,
            "/v1/messages/count_tokens": openai_api.messages_count_tokens,
            "/v1/responses": openai_api.create_response,
        }
        return await handlers[path](make_request(path, payload, headers), None)

    async def read_body(self, response) -> bytes:
        if hasattr(response, "body_iterator"):
            return b"".join([chunk async for chunk in response.body_iterator])
        return response.body

    async def direct_body(self, instance: server.BackendInstance, path: str, payload: dict) -> bytes:
        async with httpx.AsyncClient() as client:
            response = await client.post(f"{instance.backend_url}{path}", json=payload)
        return response.content

    async def test_messages_and_responses_are_forwarded_unchanged(self) -> None:
        self.add_fake_engine("engine-a")
        self.add_fake_model("chat.gguf")
        headers = {"anthropic-version": "2023-06-01", "anthropic-beta": "tools-2024"}
        for path in ("/v1/messages", "/v1/responses"):
            for model in ("engine-a", "chat.gguf"):
                with self.subTest(path=path, model=model):
                    payload = {"model": model, "messages": [{"role": "user", "content": "hi"}], "fake_tag": f"{path}{model}"}
                    response = await self.post(path, payload, headers)
                    self.assertEqual(response.status_code, 200)
                    body = response_json(response)
                    self.assertEqual(body["path"], path)
                    self.assertEqual(body["json"], payload)
                    self.assertNotIn("max_tokens", body["json"])
                    self.assertEqual(body["headers"]["anthropic-version"], "2023-06-01")
                    self.assertEqual(body["headers"]["anthropic-beta"], "tools-2024")

                    stream_payload = {**payload, "stream": True, "fake_tag": f"stream{path}{model}"}
                    response = await self.post(path, stream_payload)
                    self.assertEqual(response.status_code, 200)
                    received = await self.read_body(response)
                    instance = self.registry.instances[model]
                    self.assertEqual(received, await self.direct_body(instance, path, stream_payload))
                    record = self.log_record(f"stream{path}{model}")
                    self.assertNotIn("error", record)
                    self.assertEqual(record["status"], "success")
                    self.assertTrue(record["response"]["body"]["done"])
                    self.assertNotIn("max_tokens", record["request"])

        record = self.log_record("/v1/messagesengine-a")
        self.assertEqual(record["endpoint"], "/v1/messages")

    async def test_unsupported_path_error_is_returned_unchanged(self) -> None:
        self.add_fake_engine("engine-a")
        response = await self.post(
            "/v1/messages/count_tokens",
            {"model": "engine-a", "messages": [], "fake_tag": "count"},
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.headers["content-type"], "text/plain; charset=utf-8")
        self.assertEqual(response.body, b"Not Found: fake engine does not support this path")
        record = self.log_record("count")
        self.assertEqual(record["status"], "error")
        self.assertEqual(record["response"]["status_code"], 404)
        self.assertEqual(record["response"]["body"], "Not Found: fake engine does not support this path")

        response = await self.post(
            "/v1/chat/completions",
            {"model": "engine-a", "messages": [], "fake_plain_404": True, "fake_tag": "chat404"},
        )
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertEqual(response_json(response)["error"]["code"], "backend_error")
        self.assertIn("Not Found", response_json(response)["error"]["message"])

    async def test_stream_error_status_cut_mid_body(self) -> None:
        self.add_fake_engine("engine-a")
        response = await self.post(
            "/v1/chat/completions",
            {"model": "engine-a", "messages": [], "stream": True, "fake_cut_error": True, "fake_tag": "cut"},
        )
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response_json(response)["error"]["code"], "backend_error")
        self.assertEqual(self.log_record("cut")["status"], "error")
        self.assertEqual(self.registry._held_ports, {})

    async def test_compressed_stream_is_relayed_decoded(self) -> None:
        self.add_fake_engine("engine-a")
        response = await self.post(
            "/v1/chat/completions",
            {"model": "engine-a", "messages": [], "stream": True, "fake_gzip": True, "fake_tag": "gzip"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertNotIn("content-encoding", response.headers)
        received = await self.read_body(response)
        self.assertTrue(received.startswith(b"data: "), received[:40])
        self.assertIn(b"[DONE]", received)
        record = self.log_record("gzip")
        self.assertEqual(record["status"], "success")
        self.assertEqual(record["response"]["body"]["choices"][0]["message"]["content"], "Hello")

    async def test_stream_failures_and_truncation_are_logged(self) -> None:
        self.add_fake_engine("engine-a")
        cases = [
            ("/v1/chat/completions", "ok", None),
            ("/v1/chat/completions", "error", "stream_error_event"),
            ("/v1/chat/completions", "error_first", "stream_error_event"),
            ("/v1/chat/completions", "truncate", "stream_incomplete"),
            ("/v1/messages", "ok", None),
            ("/v1/messages", "error", "stream_error_event"),
            ("/v1/messages", "error_first", "stream_error_event"),
            ("/v1/messages", "truncate", "stream_incomplete"),
            ("/v1/responses", "ok", None),
            ("/v1/responses", "error", "stream_error_event"),
            ("/v1/responses", "error_first", "stream_error_event"),
            ("/v1/responses", "error_no_key", "stream_error_event"),
            ("/v1/responses", "truncate", "stream_incomplete"),
        ]
        for path, variant, expected_error in cases:
            with self.subTest(path=path, variant=variant):
                tag = f"{path}-{variant}"
                payload = {"model": "engine-a", "messages": [], "stream": True, "fake_stream": variant, "fake_tag": tag}
                response = await self.post(path, payload)
                self.assertEqual(response.status_code, 200)
                received = await self.read_body(response)
                instance = self.registry.instances["engine-a"]
                self.assertEqual(received, await self.direct_body(instance, path, payload))
                record = self.log_record(tag)
                self.assertEqual(record.get("error"), expected_error)
                self.assertEqual(record["status"], "error" if expected_error else "success")
                body = record["response"]["body"]
                if variant in ("ok", "error", "truncate"):
                    text = json.dumps(body)
                    self.assertTrue("Hel" in text or "Hello" in text, text)
        self.assertEqual(self.registry._held_ports, {})


if __name__ == "__main__":
    unittest.main()
