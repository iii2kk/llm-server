"""OpenAI-compatible proxy package for llama.cpp and external inference engines."""

from .app import app, create_app

__all__ = ["app", "create_app"]
