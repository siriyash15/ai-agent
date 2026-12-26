"""FastAPI application entrypoint for Twiggy Genie Multilingual AI Ordering."""

from __future__ import annotations

import logging
from typing import Any, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .agent import GenieAgent
from .auth import (
    create_eval_user_and_token,
    get_current_user,
    login_user,
    logout_token,
    sanitize_user,
    signup_user,
    update_user_profile,
)
from .commerce import CommerceService
from .config import get_settings
from .db import db_manager
from .mcp_server import mcp_router
from .models import (
    AuthResponse,
    CartMutationRequest,
    ChatRequest,
    ChatResponse,
    EvalTokenRequest,
    EvalTokenResponse,
    LoginRequest,
    ProfileUpdateRequest,
    SignupRequest,
    TranscribeResponse,
)
from .multilingual_nlp import SUPPORTED_LANGUAGES
from .stt_indicconformer import (
    AudioDecodeError,
    IndicConformerSTTService,
    UnsupportedLanguageError,
)

settings = get_settings()

app = FastAPI(
    title="Twiggy Genie Multilingual AI Ordering",
    version="1.0.0",
    description="Multilingual AI food-ordering assistant with IndicConformer STT, MCP Streamable HTTP server, and backend-enforced safety.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(mcp_router)

genie_agent = GenieAgent()
commerce = CommerceService()
stt_service = IndicConformerSTTService()


@app.on_event("startup")
def on_startup() -> None:
    db_manager.init()
    if settings.indic_conformer_mode == "local":
        try:
            stt_service.load_model()
        except Exception as exc:
            # Log clearly without crashing the rest of the commerce/chat app
            import logging
            logging.getLogger("twiggy_genie.voice").error("Startup IndicConformer load failed: %s", exc)


@app.get("/health")
def health() -> JSONResponse:
    db_health = db_manager.check_health()
    ok = bool(db_health.get("connected"))
    payload = {
        "status": "ok" if ok else "degraded",
        "environment": settings.app_env,
        "database": db_health,
        "inmemory_db": db_manager.is_inmemory if ok else False,
        "indic_conformer_mode": settings.indic_conformer_mode,
    }
    return JSONResponse(payload, status_code=200 if ok else 503)


@app.post("/api/auth/signup", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def auth_signup(req: SignupRequest) -> AuthResponse:
    token, user = signup_user(req)
    return AuthResponse(token=token, user=user)


@app.post("/api/auth/login", response_model=AuthResponse)
def auth_login(req: LoginRequest) -> AuthResponse:
    token, user = login_user(req)
    return AuthResponse(token=token, user=user)


@app.post("/api/auth/logout")
def auth_logout(
    authorization: Optional[str] = Header(default=None),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    if authorization and authorization.lower().startswith("bearer "):
        logout_token(authorization.split(" ", 1)[1].strip())
    return {"success": True}


@app.get("/api/auth/profile")
def auth_get_profile(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return sanitize_user(user)


@app.put("/api/auth/profile")
def auth_update_profile(
    req: ProfileUpdateRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    return update_user_profile(user["user_id"], req)


@app.post("/api/eval/token", response_model=EvalTokenResponse)
def issue_eval_token(req: EvalTokenRequest) -> EvalTokenResponse:
    """Create a fresh isolated user and return a usable Bearer token for /mcp and /api/*."""
    token = create_eval_user_and_token(req)
    return EvalTokenResponse(token=token)


@app.get("/api/profile")
def get_profile(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return sanitize_user(user)


@app.get("/api/languages")
def list_languages() -> dict[str, Any]:
    return {"languages": SUPPORTED_LANGUAGES}


@app.post("/api/voice/transcribe", response_model=TranscribeResponse)
async def transcribe_voice(
    audio: Optional[UploadFile] = File(default=None),
    language: str = Form(default="auto"),
    conversation_id: Optional[str] = Form(default=None),
    hint_text: Optional[str] = Form(default=None),
    user: dict[str, Any] = Depends(get_current_user),
) -> TranscribeResponse:
    audio_bytes = await audio.read() if audio else b""
    if len(audio_bytes) > settings.max_audio_file_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio file exceeds {settings.max_audio_file_bytes // (1024 * 1024)} MB limit.",
        )
    filename = audio.filename if audio and audio.filename else "audio.wav"
    mime_type = audio.content_type if audio and audio.content_type else "audio/wav"
    try:
        res = await stt_service.transcribe(
            audio_bytes=audio_bytes,
            language=language,
            filename=filename,
            mime_type=mime_type,
            hint_text=hint_text,
        )
        return TranscribeResponse(**res)
    except (AudioDecodeError, UnsupportedLanguageError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@app.post("/api/chat", response_model=ChatResponse)
def chat_with_genie(
    req: ChatRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> ChatResponse:
    res = genie_agent.handle_message(
        user_profile=user,
        message=req.message,
        session_id=req.session_id,
        explicit_language=req.language,
        confirmation_id=req.confirmation_id,
        high_value_confirmed=req.high_value_confirmed,
    )
    return ChatResponse(**res)


@app.get("/api/menu/{restaurant_id}/compare")
def compare_restaurant_dishes(
    restaurant_id: str,
    dish_name: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    return commerce.compare_menu_options(restaurant_id=restaurant_id, dish_name=dish_name, user_profile=user)


@app.get("/api/cart")
def get_user_cart(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return commerce.view_cart(user["user_id"])


@app.post("/api/cart/add")
def mutate_user_cart(
    req: CartMutationRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    from .mcp_server import execute_mcp_tool
    res = execute_mcp_tool(
        "add_to_cart",
        {"dish_id": req.dish_id, "quantity": req.quantity, "restaurant_id": req.restaurant_id},
        user,
    )
    if "error" in res:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=res["error"])
    return execute_mcp_tool("view_cart", {}, user)


@app.post("/api/cart/clear")
def clear_user_cart(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return commerce.clear_cart(user["user_id"])


@app.get("/api/orders")
def list_user_orders(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"orders": commerce.list_orders(user["user_id"])}


@app.post("/api/orders/{order_id}/advance")
def advance_order(order_id: str, user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return commerce.advance_order_status(user["user_id"], order_id)
