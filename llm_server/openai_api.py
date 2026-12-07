from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from typing import Any, Awaitable, Callable

import httpx
from fastapi import APIRouter, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from .backend import registry
from .config import (
    BACKEND_LABELS,
    DEFAULT_LLAMA_BACKEND,
    GRAMMAR_DIR,
    LLAMA_BIN_DIRS,
    MODEL_DIR,
)
from .engines import engine_options
from .models import grammar_options, model_options
from .request_logs import decode_response_body, request_logger, stream_log_error
from .responses import (
    apply_default_max_tokens,
    backend_error_response,
    expand_grammar_file,
    forward_headers,
    openai_error_response,
    require_auth,
    require_auth_or_query,
    sse_event,
)

router = APIRouter()


def _json_response_body(response: JSONResponse) -> Any:
    return json.loads(response.body.decode("utf-8"))


def _log_exchange(
    *,
    request_id: str,
    endpoint: str,
    model_id: str,
    request_payload: dict[str, Any],
    status_code: int,
    response_body: Any,
    started_at: float,
    stream: bool = False,
    error: str | None = None,
) -> None:
    request_logger.log(
        request_id=request_id,
        endpoint=endpoint,
        model_id=model_id,
        request_payload=request_payload,
        status_code=status_code,
        response_body=response_body,
        started_at=started_at,
        stream=stream,
        error=error,
    )


class _ForwardedStreamResponse(StreamingResponse):
    """StreamingResponse that always runs on_close, even if the body was never iterated.

    Starlette sends the response start before iterating the body; if that send fails
    (client already gone), the generator never starts and its finally never runs.
    """

    def __init__(self, content: Any, *, on_close: Callable[[], Awaitable[None]], **kwargs: Any) -> None:
        super().__init__(content, **kwargs)
        self._on_close = on_close

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._on_close()


async def _read_json_object(
    request: Request,
    authorization: str | None,
    x_api_key: str | None = None,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    auth_error = require_auth(authorization, x_api_key)
    if auth_error:
        return None, auth_error

    try:
        payload = await request.json()
    except json.JSONDecodeError:
        return None, openai_error_response("Request body must be valid JSON", code="invalid_json")

    if not isinstance(payload, dict):
        return None, openai_error_response("Request body must be a JSON object", code="invalid_json")
    return payload, None


async def _forward(
    request: Request,
    instance: Any,
    payload: dict[str, Any],
    *,
    endpoint: str,
    request_id: str,
    started_at: float,
    raw_errors: bool = False,
):
    # Read the target once, right after routing (no await in between), and keep its
    # port reserved until the response is finished so no other start can take it.
    backend_url = instance.backend_url
    port = instance.port
    registry.hold_port(port)
    headers = forward_headers(request)
    if instance.engine is not None:
        # Engines run without an API key on loopback; never pass the proxy key on.
        headers.pop("authorization", None)
    port_released_by_stream = False
    try:
        model_id = instance.model_id
        logged_request_payload = copy.deepcopy(payload)
        stream = bool(payload.get("stream", False))
        backend_endpoint = f"{backend_url}{endpoint}"

        def log_exchange(status_code: int, response_body: Any, error: str | None = None) -> None:
            _log_exchange(
                request_id=request_id,
                endpoint=endpoint,
                model_id=model_id,
                request_payload=logged_request_payload,
                status_code=status_code,
                response_body=response_body,
                started_at=started_at,
                stream=stream,
                error=error,
            )

        def connection_error_response(exc: httpx.HTTPError) -> JSONResponse:
            if isinstance(exc, httpx.ConnectError):
                error_response = openai_error_response(
                    f"Could not connect to backend at {backend_url}",
                    status_code=503,
                    error_type="backend_connection_error",
                    code="backend_unavailable",
                )
                error = "backend_connect_error"
            else:
                error_response = openai_error_response(
                    f"Backend request failed: {exc}",
                    status_code=502,
                    error_type="backend_error",
                    code="backend_error",
                )
                error = str(exc)
            log_exchange(error_response.status_code, _json_response_body(error_response), error)
            return error_response

        def error_status_response(status_code: int, body: bytes, content_type: str | None) -> Response:
            if raw_errors:
                # Return the backend's error unchanged (status, Content-Type and body).
                log_exchange(status_code, decode_response_body(body, content_type), "backend_error_response")
                return Response(
                    content=body,
                    status_code=status_code,
                    headers={"content-type": content_type} if content_type else None,
                )
            error_response = backend_error_response(status_code, body)
            log_exchange(error_response.status_code, _json_response_body(error_response), "backend_error_response")
            return error_response

        if not stream:
            try:
                async with httpx.AsyncClient(timeout=None) as client:
                    response = await client.post(backend_endpoint, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                return connection_error_response(exc)

            if response.status_code >= 400:
                return error_status_response(
                    response.status_code,
                    response.content,
                    response.headers.get("content-type"),
                )
            try:
                response_json = response.json()
            except json.JSONDecodeError:
                error_response = openai_error_response(
                    "Backend returned a non-JSON response",
                    status_code=502,
                    error_type="backend_error",
                    code="backend_non_json_response",
                )
                log_exchange(
                    error_response.status_code,
                    {
                        "proxy_error": _json_response_body(error_response),
                        "backend_body": decode_response_body(
                            response.content,
                            response.headers.get("content-type"),
                        ),
                    },
                    "backend_non_json_response",
                )
                return error_response
            log_exchange(response.status_code, response_json)
            return JSONResponse(status_code=response.status_code, content=response_json)

        client = httpx.AsyncClient(timeout=None)
        try:
            backend_request = client.build_request(
                "POST",
                backend_endpoint,
                json=payload,
                headers=headers,
            )
            backend_response = await client.send(backend_request, stream=True)
        except httpx.HTTPError as exc:
            await client.aclose()
            return connection_error_response(exc)

        if backend_response.status_code >= 400:
            try:
                body = await backend_response.aread()
            except httpx.HTTPError as exc:
                return connection_error_response(exc)
            finally:
                try:
                    await backend_response.aclose()
                finally:
                    await client.aclose()
            return error_status_response(
                backend_response.status_code,
                body,
                backend_response.headers.get("content-type"),
            )

        media_type = backend_response.headers.get("content-type", "text/event-stream")
        chunks: list[bytes] = []
        finished = False

        async def finish_stream(stream_error: str | None) -> None:
            # Runs once, from the generator or from the response wrapper, whichever ends first.
            nonlocal finished
            if finished:
                return
            finished = True
            registry.release_port(port)
            decoded = decode_response_body(b"".join(chunks), media_type, endpoint)
            if stream_error is None:
                stream_error = stream_log_error(decoded, media_type)
            log_exchange(backend_response.status_code, decoded, stream_error)
            try:
                await backend_response.aclose()
            finally:
                await client.aclose()

        async def stream_backend() -> Any:
            stream_error: str | None = None
            try:
                # aiter_bytes() undoes Content-Encoding (httpx asks for gzip); the
                # response sent downstream carries no Content-Encoding header.
                async for chunk in backend_response.aiter_bytes():
                    chunks.append(chunk)
                    yield chunk
            except asyncio.CancelledError:
                stream_error = "client_disconnected"
                raise
            except Exception as exc:
                stream_error = str(exc)
                raise
            finally:
                await finish_stream(stream_error)

        port_released_by_stream = True
        return _ForwardedStreamResponse(
            stream_backend(),
            on_close=lambda: finish_stream("client_disconnected"),
            status_code=backend_response.status_code,
            media_type=media_type,
        )
    finally:
        if not port_released_by_stream:
            registry.release_port(port)


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    request_id = str(uuid.uuid4())
    started_at = time.time()
    payload, error = await _read_json_object(request, authorization, x_api_key)
    if error:
        return error

    uses_grammar = bool(payload.get("grammar") or payload.get("grammar_file"))
    grammar_error = expand_grammar_file(payload)
    if grammar_error:
        return grammar_error

    instance, route_error = await registry.backend_for_request(payload.get("model"), purpose="chat")
    if route_error:
        return route_error
    if instance is None:
        return openai_error_response(
            "No backend selected",
            status_code=503,
            error_type="backend_connection_error",
            code="backend_unavailable",
        )
    if instance.engine is None:
        # Engines apply their own default output length.
        apply_default_max_tokens(payload, uses_grammar)
    payload["model"] = instance.model_id
    return await _forward(
        request,
        instance,
        payload,
        endpoint="/v1/chat/completions",
        request_id=request_id,
        started_at=started_at,
    )


@router.post("/v1/embeddings", response_model=None)
async def embeddings(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    request_id = str(uuid.uuid4())
    started_at = time.time()
    payload, error = await _read_json_object(request, authorization, x_api_key)
    if error:
        return error
    if "dimensions" in payload:
        return openai_error_response(
            "dimensions is not supported by this backend",
            param="dimensions",
            code="unsupported_parameter",
        )
    if payload.get("stream"):
        return openai_error_response(
            "stream is not supported by /v1/embeddings",
            param="stream",
            code="unsupported_parameter",
        )

    instance, route_error = await registry.backend_for_request(payload.get("model"), purpose="embeddings")
    if route_error:
        return route_error
    if instance is None:
        return openai_error_response(
            "No embedding backend selected",
            status_code=503,
            error_type="backend_connection_error",
            code="backend_unavailable",
        )
    payload["model"] = instance.model_id
    return await _forward(
        request,
        instance,
        payload,
        endpoint="/v1/embeddings",
        request_id=request_id,
        started_at=started_at,
    )


async def _forward_unchanged(
    request: Request,
    authorization: str | None,
    x_api_key: str | None,
    endpoint: str,
):
    """Route by model and pass the body through as-is (no max_tokens, no grammar handling)."""
    request_id = str(uuid.uuid4())
    started_at = time.time()
    payload, error = await _read_json_object(request, authorization, x_api_key)
    if error:
        return error
    instance, route_error = await registry.backend_for_request(payload.get("model"), purpose="chat")
    if route_error:
        return route_error
    if instance is None:
        return openai_error_response(
            "No backend selected",
            status_code=503,
            error_type="backend_connection_error",
            code="backend_unavailable",
        )
    payload["model"] = instance.model_id
    return await _forward(
        request,
        instance,
        payload,
        endpoint=endpoint,
        request_id=request_id,
        started_at=started_at,
        raw_errors=True,
    )


@router.post("/v1/messages", response_model=None)
async def messages(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    return await _forward_unchanged(request, authorization, x_api_key, "/v1/messages")


@router.post("/v1/messages/count_tokens", response_model=None)
async def messages_count_tokens(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    return await _forward_unchanged(request, authorization, x_api_key, "/v1/messages/count_tokens")


@router.post("/v1/responses", response_model=None)
async def create_response(
    request: Request,
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
):
    return await _forward_unchanged(request, authorization, x_api_key, "/v1/responses")


@router.get("/v1/models")
async def v1_models(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> JSONResponse:
    auth_error = require_auth(authorization, x_api_key)
    if auth_error:
        return auth_error
    data = [
        {
            "id": engine["relative_path"],
            "object": "model",
            "created": 0,
            "owned_by": "local",
            "architecture": None,
            "pooling": None,
            "embedding_dimensions": None,
            "detected_mode": "chat",
            "effective_mode": "chat",
            "capabilities": ["chat"],
        }
        for engine in engine_options()
    ]
    data += [
        {
            "id": model["relative_path"],
            "object": "model",
            "created": 0,
            "owned_by": "local",
            "architecture": model["architecture"],
            "pooling": model["effective_pooling"],
            "embedding_dimensions": model["embedding_dimensions"],
            "detected_mode": model["detected_mode"],
            "effective_mode": model["effective_mode"],
            "capabilities": model["capabilities"],
        }
        for model in model_options(registry.saved_settings)
    ]
    return JSONResponse({"object": "list", "data": data})
