"""Opt-in access control for a separately deployed project."""

import re
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from typing import Literal
from urllib.parse import urlencode, urlsplit

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import AnyHttpUrl, BaseModel, Field, model_validator

from .execution_policy import ExecutionPolicy


class Member(BaseModel):
    role: Literal["viewer", "member"]
    token_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class ProjectAccess(BaseModel):
    project_id: str = Field(pattern=r"^[a-z][a-z0-9-]{0,31}$")
    public_origin: AnyHttpUrl
    secure_cookies: bool = True
    max_active_tasks: int = Field(default=16, ge=1, le=1000)
    members: dict[str, Member] = Field(min_length=1, max_length=80)
    permissions: ExecutionPolicy = Field(default_factory=ExecutionPolicy)

    @model_validator(mode="after")
    def validate_origin_and_members(self):
        origin = urlsplit(str(self.public_origin))
        if (origin.username or origin.password or origin.path not in {"", "/"} or origin.query or origin.fragment
                or (self.secure_cookies and origin.scheme != "https")):
            raise ValueError("public_origin must be the project origin, using HTTPS for secure cookies")
        if len({member.token_sha256 for member in self.members.values()}) != len(self.members):
            raise ValueError("Each project member requires a different token")
        return self

    def identify(self, token: str) -> tuple[str, Member] | None:
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", token):
            return None
        digest = sha256(token.encode()).hexdigest()
        return next(((name, member) for name, member in self.members.items()
                     if compare_digest(member.token_sha256, digest)), None)


class Credentials(BaseModel):
    token: str = Field(min_length=32, max_length=128)


def install_project_access(app: FastAPI, access: ProjectAccess, web: Path) -> None:
    cookie = "materials_session_" + access.project_id
    origin = str(access.public_origin).rstrip("/")
    safe_methods = {"GET", "HEAD", "OPTIONS"}
    public_paths = {"/api/health", "/signin"}
    read_only_posts = {"/api/structures/preview", "/api/knowledge/verify", "/api/plans/preview", "/api/plans/replay"}

    @app.middleware("http")
    async def project_membership(request: Request, call_next):
        path, method = request.url.path, request.method
        if path in public_paths or path.startswith("/assets/"):
            return await call_next(request)
        header = request.headers.get("Authorization", "")
        browser_origin = request.headers.get("Origin")
        if method not in safe_methods and browser_origin is not None and browser_origin != origin:
            return JSONResponse({"detail": "请求来源与项目地址不一致"}, status_code=403)
        if path == "/api/session" and method == "POST":
            return await call_next(request)
        token = header[7:] if header.startswith("Bearer ") else request.cookies.get(cookie, "")
        identity = access.identify(token)
        if identity is None:
            if path in {"/", "/agent"} and method == "GET":
                target = path + ("?" + request.url.query if request.url.query else "")
                return RedirectResponse("/signin?" + urlencode({"next": target}), status_code=303)
            return JSONResponse({"detail": "需要项目成员令牌"}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        request.state.member = (identity[0], identity[1].role)
        if (identity[1].role == "viewer" and method not in safe_methods and path != "/api/session"
                and not (method == "POST" and path in read_only_posts)):
            return JSONResponse({"detail": "只读成员没有提交或修改权限"}, status_code=403)
        return await call_next(request)

    @app.get("/signin", include_in_schema=False)
    def signin_page():
        return FileResponse(web / "signin.html")

    @app.post("/api/session", include_in_schema=False)
    def signin(credentials: Credentials, response: Response):
        identity = access.identify(credentials.token)
        if identity is None:
            raise HTTPException(401, "令牌无效")
        response.set_cookie(cookie, credentials.token, httponly=True, secure=access.secure_cookies, samesite="strict")
        response.headers["Cache-Control"] = "no-store"
        return {"project_id": access.project_id, "member": identity[0], "role": identity[1].role}

    @app.get("/api/session", include_in_schema=False)
    def session(request: Request, response: Response):
        response.headers["Cache-Control"] = "no-store"
        name, role = request.state.member
        return {"project_id": access.project_id, "member": name, "role": role}

    @app.delete("/api/session", include_in_schema=False)
    def signout():
        response = Response(status_code=204, headers={"Cache-Control": "no-store"})
        response.delete_cookie(cookie, httponly=True, secure=access.secure_cookies, samesite="strict")
        return response
