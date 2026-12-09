import asyncio
import hmac
import io
import logging
from datetime import timedelta
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from jinja2 import Environment, FileSystemLoader, select_autoescape
from pydantic import BaseModel, Field, field_validator
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from config.settings import Settings
from core.learning_pipeline import LearningPipeline
from core.rag_engine import RAGEngine
from database.db import Database, utc_now
from telegram_client.userbot import UserBot

logger = logging.getLogger(__name__)
security = HTTPBasic(auto_error=False)
template_environment = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    autoescape=select_autoescape(["html", "xml"]),
)


def extract_pdf_text(raw: bytes) -> str:
    reader = PdfReader(io.BytesIO(raw))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


class KnowledgeInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)

    @field_validator("title", "content")
    @classmethod
    def strip_nonempty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be blank")
        return value


class ApprovalInput(BaseModel):
    answer: str = Field(min_length=1)
    add_to_knowledge: bool = False

    @field_validator("answer")
    @classmethod
    def strip_answer(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Answer must not be blank")
        return value


class EscalationReplyInput(BaseModel):
    answer: str = Field(min_length=1)
    add_to_knowledge: bool = False

    @field_validator("answer")
    @classmethod
    def strip_answer(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Answer must not be blank")
        return value


def create_app(
    settings: Settings,
    database: Database,
    rag: RAGEngine,
    learning: LearningPipeline,
    userbot: UserBot,
) -> FastAPI:
    app = FastAPI(
        title="Customer Service Admin",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    def require_admin(
        credentials: HTTPBasicCredentials | None = Depends(security),
    ) -> str:
        expected_password = settings.admin_password.get_secret_value()
        if not expected_password:
            raise HTTPException(
                status_code=503,
                detail="Set ADMIN_PASSWORD before using the admin panel",
            )
        if credentials is None:
            raise HTTPException(
                status_code=401,
                detail="Authentication required",
                headers={"WWW-Authenticate": "Basic"},
            )
        username_ok = hmac.compare_digest(
            credentials.username.encode("utf-8"),
            settings.admin_username.encode("utf-8"),
        )
        password_ok = hmac.compare_digest(
            credentials.password.encode("utf-8"),
            expected_password.encode("utf-8"),
        )
        if not username_ok or not password_ok:
            raise HTTPException(
                status_code=401,
                detail="Invalid credentials",
                headers={"WWW-Authenticate": "Basic"},
            )
        return credentials.username

    @app.api_route("/healthz", methods=["GET", "HEAD"], include_in_schema=False)
    async def health_check(request: Request) -> Response:
        if request.method == "HEAD":
            return Response(status_code=200, headers={"Cache-Control": "no-store"})
        return JSONResponse(
            {"status": "ok"},
            headers={"Cache-Control": "no-store"},
        )

    @app.api_route(
        "/status",
        methods=["GET", "HEAD"],
        response_class=HTMLResponse,
        include_in_schema=False,
    )
    async def service_status(request: Request) -> Response:
        if request.method == "HEAD":
            return Response(status_code=200, headers={"Cache-Control": "no-store"})
        template = template_environment.get_template("status.html")
        return HTMLResponse(
            template.render(),
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/", response_class=HTMLResponse)
    async def index(_: str = Depends(require_admin)) -> HTMLResponse:
        template = template_environment.get_template("index.html")
        return HTMLResponse(template.render())

    @app.get("/api/knowledge")
    async def list_knowledge(_: str = Depends(require_admin)) -> list[dict[str, str]]:
        return await rag.list_knowledge()

    @app.post("/api/knowledge", status_code=201)
    async def create_knowledge(
        body: KnowledgeInput,
        _: str = Depends(require_admin),
    ) -> dict[str, str]:
        source_id = await rag.add_knowledge(body.title.strip(), body.content.strip())
        return {"id": source_id}

    @app.put("/api/knowledge/{source_id}")
    async def update_knowledge(
        source_id: str,
        body: KnowledgeInput,
        _: str = Depends(require_admin),
    ) -> dict[str, str]:
        await rag.add_knowledge(body.title.strip(), body.content.strip(), source_id=source_id)
        return {"id": source_id}

    @app.delete("/api/knowledge/{source_id}", status_code=204)
    async def delete_knowledge(source_id: str, _: str = Depends(require_admin)) -> None:
        await rag.delete_knowledge(source_id)

    @app.post("/api/knowledge/upload", status_code=201)
    async def upload_knowledge(
        file: UploadFile = File(...),
        _: str = Depends(require_admin),
    ) -> dict[str, str]:
        filename = Path(file.filename or "upload.txt")
        suffix = filename.suffix.lower()
        if suffix not in {".txt", ".md", ".pdf"}:
            raise HTTPException(status_code=400, detail="Only .txt, .md, and .pdf files are supported")
        raw = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(raw) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured size limit")
        try:
            if suffix == ".pdf":
                content = await asyncio.to_thread(extract_pdf_text, raw)
            else:
                content = raw.decode("utf-8-sig")
        except (UnicodeDecodeError, ValueError, PdfReadError) as exc:
            raise HTTPException(status_code=400, detail="Could not read uploaded document") from exc
        if not content.strip():
            raise HTTPException(status_code=400, detail="Uploaded document contains no readable text")
        source_id = await rag.add_knowledge(filename.stem[:200] or "Uploaded document", content)
        return {"id": source_id}

    @app.get("/api/escalations")
    async def list_escalations(_: str = Depends(require_admin)) -> list[dict[str, Any]]:
        return await database.list_escalations()

    @app.get("/api/chats/paused")
    async def list_paused_chats(_: str = Depends(require_admin)) -> list[dict[str, Any]]:
        return await database.list_paused_chats()

    @app.get("/api/feedback")
    async def list_feedback(_: str = Depends(require_admin)) -> list[dict[str, Any]]:
        return await database.list_feedback()

    @app.post("/api/escalations/{escalation_id}/reply")
    async def reply_to_escalation(
        escalation_id: int,
        body: EscalationReplyInput,
        _: str = Depends(require_admin),
    ) -> dict[str, object]:
        try:
            result = await learning.save_human_escalation_reply(
                escalation_id,
                body.answer.strip(),
                body.add_to_knowledge,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await database.pause_chat(
            int(result["chat_id"]),
            "human_takeover",
            utc_now() + timedelta(minutes=settings.human_takeover_cooldown_minutes),
        )
        try:
            await userbot.send_staff_reply(int(result["chat_id"]), body.answer.strip())
        except Exception:
            logger.exception("Could not deliver approved human reply for escalation %s", escalation_id)
            raise HTTPException(status_code=502, detail="Reply was recorded but Telegram delivery failed")
        return {"status": "sent", "feedback_id": result["feedback_id"]}

    @app.post("/api/feedback/{feedback_id}/approve")
    async def approve_feedback(
        feedback_id: int,
        body: ApprovalInput,
        _: str = Depends(require_admin),
    ) -> dict[str, str]:
        try:
            item = await learning.approve_correction(
                feedback_id,
                body.answer.strip(),
                body.add_to_knowledge,
            )
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await database.pause_chat(
            int(item["chat_id"]),
            "human_takeover",
            utc_now() + timedelta(minutes=settings.human_takeover_cooldown_minutes),
        )
        try:
            await userbot.send_staff_reply(int(item["chat_id"]), body.answer.strip())
        except Exception as exc:
            logger.exception("Approved reply for feedback %s could not be delivered", feedback_id)
            raise HTTPException(
                status_code=502,
                detail="Answer was approved and saved, but Telegram delivery failed; send it manually.",
            ) from exc
        return {"status": "sent"}

    @app.post("/api/chats/{chat_id}/resume")
    async def resume_chat(chat_id: int, _: str = Depends(require_admin)) -> dict[str, str]:
        await database.resume_chat(chat_id)
        return {"status": "resumed"}

    @app.get("/api/feedback/export")
    async def export_feedback(_: str = Depends(require_admin)) -> FileResponse:
        path = Path(settings.database_path).parent / "approved_finetune.jsonl"
        count = await learning.export_approved(path)
        logger.info("Exported %s approved examples to %s", count, path)
        return FileResponse(path, filename="approved_finetune.jsonl", media_type="application/jsonl")

    return app

