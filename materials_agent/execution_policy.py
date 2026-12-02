"""Independent resource and access limits for project workloads."""

import os
import re

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Receive, Scope, Send

MAX_REQUEST_BYTES = 25 * 1024 * 1024


class ExecutionPolicy(BaseModel):
    external_files: bool = False
    external_tools: bool = False
    model_context: bool = False
    task_submission: bool = True
    max_request_bytes: int = Field(default=MAX_REQUEST_BYTES, ge=1024, le=MAX_REQUEST_BYTES)


class RequestLimit:
    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app, self.max_bytes = app, max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["method"] in {"GET", "HEAD", "OPTIONS"}:
            await self.app(scope, receive, send)
            return
        content_length = next((value for key, value in scope["headers"] if key == b"content-length"), b"")
        detail = "请求正文超过项目大小上限"
        if content_length.isdigit() and (len(content_length) > 10 or int(content_length) > self.max_bytes):
            await JSONResponse({"detail": detail}, status_code=413)(scope, receive, send)
            return
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_bytes:
                raise HTTPException(413, detail)
            return message

        await self.app(scope, limited_receive, send)


SECRET = re.compile(r"(?i)(\bbearer\s+|\b(?:api[_-]?key|access[_-]?token)\s*[=:]\s*['\"]?)[a-z0-9_+/.=-]{8,}")


def redact_diagnostics(text: str) -> str:
    for name in ("MATERIALS_MODEL_API_KEY", "MATERIALS_API_TOKEN"):
        value = os.getenv(name, "")
        if len(value) >= 8:
            text = text.replace(value, "[redacted]")
    return SECRET.sub(r"\1[redacted]", text)
