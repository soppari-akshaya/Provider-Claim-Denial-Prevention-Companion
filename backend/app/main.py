import json
import uuid
from datetime import date

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import (
    AI_PROVIDER,
    AUTH_COOKIE_NAME,
    AUTH_TOKEN_TTL_SECONDS,
    FRONTEND_DIR,
    IS_PRODUCTION,
    OLLAMA_EMBED_MODEL,
    OLLAMA_MODEL,
    PORT,
)
from .auth import (
    create_access_token,
    get_current_user,
    get_optional_user,
    require_admin,
)
from .risk_model import predict
from . import db
from .rag import (
    retrieve,
    list_policy_documents,
    rag_available
)

from .llm import (
    chat,
    chat_stream,
    get_active_model,
    is_ai_enabled,
    is_llm_available,
    is_ollama_available,
    model_available,
    warm_up
)


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="ClaimGuard AI API",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# STARTUP - WARM UP OLLAMA
# ============================================================

@app.on_event("startup")
def _startup():
    try:
        db.ensure_database_initialized()
    except Exception as exc:
        print(f"[ClaimGuard DB WARNING] {exc}", flush=True)
    warm_up()


# ============================================================
# AUTH MODELS
# ============================================================

class LoginRequest(BaseModel):
    email: str
    password: str
    remember: bool = False


class RegisterRequest(BaseModel):
    full_name: str
    email: str
    password: str


# ============================================================
# CLAIM MODEL
# ============================================================

class ClaimRequest(BaseModel):
    patient_id: str | None = None
    patient_name: str | None = None
    patient_age: int = Field(default=0, ge=0, le=120)

    date_of_birth: date | None = None
    gender: str | None = None

    insurance: str | None = None
    insurance_type: str | None = None
    payer: str | None = None
    member_id: str | None = None
    policy_number: str | None = None
    plan_type: str | None = None

    diagnosis: str | None = None
    diagnosis_code: str | None = None

    procedure: str | None = None
    procedure_name: str | None = None
    procedure_code: str | None = None

    place: str | None = None
    place_of_service: str | None = None
    service_date: date | None = None

    amount: float = 0
    claim_amount: float | None = None

    provider_id: str | None = None
    facility: str | None = None

    previous_denials: int = 0
    claim_type: str = "Outpatient"

    authorization: str | None = None
    prior_authorization: str | None = None

    documentation: str | None = None
    documentation_complete: str | None = None

    eligibility: str | None = None
    insurance_eligibility: str | None = None
    eligibilityStatus: str | None = None

    medical_necessity: str = "Yes"
    provider_network_status: str = "In-Network"
    required_referral: str = "No"
    coding_valid: str = "Yes"
    duplicate_claim: str = "No"
    coverage_status: str = "Covered"

    # Optional result passed by the frontend so the explanation endpoint
    # does not run the ML model a second time for the same claim.
    analysis_risk_percent: float | None = None
    analysis_risk_level: str | None = None
    analysis_risk_factors: list | None = None


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    claim: dict | None = None


# ============================================================
# HELPERS
# ============================================================

def _payload(req: ClaimRequest):
    return req.model_dump(mode="json")


def _sse(payload: dict) -> str:
    """
    Format a dict as a single Server-Sent Events message.
    """
    return f"data: {json.dumps(payload)}\n\n"


def _build_chat_prompt(user_message: str, claim: dict):
    """
    Shared logic for both /api/chat and /api/chat/stream:
    decides whether this is a policy question, runs RAG retrieval
    if so, and returns (system_prompt, user_prompt, sources, is_policy_question).
    """

    policy_terms = (
        "claim", "policy", "coverage", "covered", "denied",
        "denial", "deductible", "authorization", "eligibility",
        "documentation", "medical necessity", "procedure",
        "diagnosis", "payer", "insurance", "referral",
        "network", "coding", "risk", "fraud", "appeal"
    )
    is_policy_question = bool(claim) or any(
        term in user_message.lower() for term in policy_terms
    )

    sources = []
    context = ""

    if is_policy_question:
        query = user_message
        if claim:
            query += (
                f"\nCurrent claim:"
                f" diagnosis={claim.get('diagnosis_code', claim.get('diagnosis'))},"
                f" procedure={claim.get('procedure_code', claim.get('procedureCode'))},"
                f" authorization={claim.get('prior_authorization', claim.get('authorization'))},"
                f" documentation={claim.get('documentation_complete', claim.get('documentation'))},"
                f" eligibility={claim.get('insurance_eligibility', claim.get('eligibility'))}."
            )

        try:
            sources = retrieve(query, 3)
            context = "\n\n".join(
                f"--- Policy source ({(x.get('metadata') or {}).get('source', 'policy')}) ---\n{x['text']}"
                for x in sources
            )
        except Exception as e:
            print(f"[Claimy RAG ERROR] {type(e).__name__}: {e}", flush=True)
            context = ""

    if is_policy_question:
        system_prompt = """You are Claimy, the AI assistant for ClaimGuard.
Answer the user's insurance-claim question in clear, natural language using the supplied policy context.
Synthesize the policy rules into a helpful answer rather than quoting raw chunks verbatim.
Do not invent policy rules. If the policy context does not contain the answer,
say that the available policy documents do not provide enough information.
If a current claim is supplied, explain specifically why that claim may be at risk or what needs attention.
Be concise and helpful (2-4 sentences)."""
        claim_summary = ""
        if claim:
            claim_summary = (
                f"\nCurrent claim details: "
                f"diagnosis={claim.get('diagnosis_code', claim.get('diagnosis'))}, "
                f"procedure={claim.get('procedure_code', claim.get('procedureCode'))}, "
                f"prior_authorization={claim.get('prior_authorization', claim.get('authorization'))}, "
                f"documentation_complete={claim.get('documentation_complete', claim.get('documentation'))}, "
                f"insurance_eligibility={claim.get('insurance_eligibility', claim.get('eligibility'))}, "
                f"provider_network={claim.get('provider_network_status')}, "
                f"duplicate_claim={claim.get('duplicate_claim')}."
            )
        user_prompt = f"Question: {user_message}{claim_summary}\n\nPolicy context:\n{context or '[No policy context was retrieved.]'}"
    else:
        system_prompt = """You are Claimy, the friendly AI assistant for ClaimGuard.
You can have normal conversations and answer general questions.
For casual greetings, respond naturally and warmly.
Do not pretend that every question is an insurance question.
Keep simple conversational replies concise."""
        user_prompt = user_message

    return system_prompt, user_prompt, sources, is_policy_question


# ============================================================
# HEALTH
# ============================================================

@app.get("/api/health")
def health():

    result = {
        "api": "ok",
        "mysql": False,
        "rag": False,
        "ai_enabled": is_ai_enabled(),
        "ai_provider": AI_PROVIDER,
        "ai_model": get_active_model(),
        "llm_available": False,
        "ollama": False,
        "ollama_chat_model": False,
        "ollama_embed_model": False,
        "rag_documents": 0
    }

    # -----------------------------
    # MySQL
    # -----------------------------
    try:
        result["mysql"] = db.health()
    except Exception as exc:
        result["mysql"] = False
        result["mysql_error"] = db.format_db_error(exc)

    # -----------------------------
    # ChromaDB
    # -----------------------------
    try:
        result["rag"] = rag_available()
        if result["rag"]:
            from .rag import _get_collection
            result["rag_documents"] = _get_collection().count()
    except Exception:
        result["rag"] = False

    # -----------------------------
    # AI / Ollama
    # -----------------------------
    try:
        result["llm_available"] = is_llm_available()
        if AI_PROVIDER == "ollama":
            result["ollama"] = is_ollama_available()
            if result["ollama"]:
                result["ollama_chat_model"] = model_available(OLLAMA_MODEL)
                result["ollama_embed_model"] = model_available(OLLAMA_EMBED_MODEL)
    except Exception:
        result["llm_available"] = False
        result["ollama"] = False

    return result


# ============================================================
# AUTH - REGISTER
# ============================================================

@app.post("/api/auth/register")
def register(req: RegisterRequest):

    full_name = req.full_name.strip()
    email = req.email.strip().lower()
    password = req.password

    if not full_name:
        raise HTTPException(
            status_code=400,
            detail="Full name is required."
        )

    if not email:
        raise HTTPException(
            status_code=400,
            detail="Email is required."
        )

    if "@" not in email or "." not in email.split("@", 1)[1]:
        raise HTTPException(
            status_code=400,
            detail="Please enter a valid email address."
        )

    if not password:
        raise HTTPException(
            status_code=400,
            detail="Password is required."
        )

    if len(password) < 6:
        raise HTTPException(
            status_code=400,
            detail="Password must contain at least 6 characters."
        )

    try:

        # Check whether email already exists
        existing = db.get_user_by_email(email)

        if existing:
            raise HTTPException(
                status_code=409,
                detail="An account with this email already exists."
            )

        user = db.create_user(
            full_name=full_name,
            email=email,
            password=password,
            role="provider",
        )

        return {
            "success": True,
            "message": "Account created successfully.",
            "user": user
        }

    except HTTPException:
        raise

    except ValueError as e:
        msg = str(e)
        status = 409 if "already exists" in msg.lower() else 400
        raise HTTPException(status_code=status, detail=msg)

    except db.DatabaseConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))

    except Exception as e:

        error_text = str(e)

        if (
            "Duplicate" in error_text
            or "duplicate" in error_text
            or "1062" in error_text
        ):
            raise HTTPException(
                status_code=409,
                detail="An account with this email already exists."
            )

        raise HTTPException(
            status_code=500,
            detail=f"Database error: {db.format_db_error(e)}"
        )


# ============================================================
# AUTH - LOGIN
# ============================================================

@app.post("/api/auth/login")
def login(req: LoginRequest, response: Response):

    email = req.email.strip().lower()
    password = req.password

    if not email:
        raise HTTPException(
            status_code=400,
            detail="Email is required."
        )

    if not password:
        raise HTTPException(
            status_code=400,
            detail="Password is required."
        )

    try:

        user = db.authenticate_user(
            email=email,
            password=password
        )

        if not user:
            raise HTTPException(
                status_code=401,
                detail="Invalid email or password."
            )

        token = create_access_token(user, remember=req.remember)
        max_age = AUTH_TOKEN_TTL_SECONDS if req.remember else min(AUTH_TOKEN_TTL_SECONDS, 86400)
        response.set_cookie(
            key=AUTH_COOKIE_NAME,
            value=token,
            httponly=True,
            samesite="lax",
            secure=IS_PRODUCTION,
            max_age=max_age,
            path="/",
        )

        return {
            "success": True,
            "message": "Login successful.",
            "user": user,
            "access_token": token,
        }

    except HTTPException:
        raise

    except db.DatabaseConnectionError as e:
        raise HTTPException(status_code=503, detail=str(e))

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Database authentication failed: {db.format_db_error(e)}"
        )


# ============================================================
# AUTH - LOGOUT
# ============================================================

@app.post("/api/auth/logout")
def api_logout(response: Response):
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    return {"success": True, "message": "Logged out successfully."}


# ============================================================
# CURRENT USER
# ============================================================

@app.get("/api/auth/me")
def current_user(user: dict | None = Depends(get_optional_user)):
    if not user:
        return {
            "authenticated": False,
            "user": None,
        }
    return {
        "authenticated": True,
        "user": user,
    }


# ============================================================
# PREDICTION
# ============================================================

@app.post("/api/predict")
def api_predict(req: ClaimRequest, user: dict = Depends(get_current_user)):

    payload = _payload(req)

    try:
        data, result = predict(payload)

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {str(e)}"
        )

    claim_id = f"CLM-{uuid.uuid4().hex[:8].upper()}"

    result["claim_id"] = claim_id

    try:

        db.save_claim(
            claim_id,
            payload,
            result,
            user_id=user["id"],
        )

    except Exception as e:

        result["database_warning"] = str(e)

    return result


# ============================================================
# CLAIM ANALYSIS
# ============================================================

@app.post("/api/claim/analyze")
def analyze(req: ClaimRequest, user: dict = Depends(get_current_user)):

    payload = _payload(req)

    try:

        data, result = predict(payload)

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {str(e)}"
        )

    claim_id = (
        f"CLM-{uuid.uuid4().hex[:8].upper()}"
    )

    result["claim_id"] = claim_id

    try:

        db.save_claim(
            claim_id,
            payload,
            result,
            user_id=user["id"],
        )

    except Exception as e:

        result["database_warning"] = str(e)

    return {
        **result,
        "ai_pending": True,
        "answer": "",
        "sources": []
    }


# ============================================================
# EXPLAIN
# ============================================================

def _build_fallback_explanation(result: dict) -> str:
    risk = float(result.get("risk_percent", 0) or 0)
    factors = result.get("risk_factors") or []
    names = []
    for factor in factors[:3]:
        name = factor if isinstance(factor, str) else factor.get("name")
        if name and "no material" not in str(name).lower():
            names.append(str(name))

    if names:
        return (
            f"The claim has a {risk:.0f}% denial risk. "
            f"The main factors identified are {', '.join(names)}. "
            "Review these items before submission."
        )
    if risk < 30:
        return f"The claim has a low denial risk ({risk:.0f}%) and no material risk factors were identified."
    return f"The claim has a {risk:.0f}% denial risk. Review the recommended actions before submission."


@app.post("/api/claim/explain")
def explain(req: ClaimRequest, user: dict = Depends(get_current_user)):

    payload = _payload(req)

    if req.analysis_risk_percent is not None:
        result = {
            "risk_percent": float(req.analysis_risk_percent),
            "risk_level": req.analysis_risk_level or "Low",
            "risk_factors": req.analysis_risk_factors or []
        }
        data = payload
    else:
        try:
            data, result = predict(payload)
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Model prediction failed: {str(e)}"
            )

    query = (
        f"claim denial {data.get('diagnosis_code', '')} "
        f"{data.get('procedure_code', '')} "
        f"authorization documentation eligibility coverage medical necessity"
    )

    sources = []
    try:
        sources = retrieve(query, 1)
    except Exception:
        sources = []

    serialized_sources = [
        {"text": x["text"], "metadata": x["metadata"]}
        for x in sources
    ]

    if not is_ai_enabled():
        return {
            "success": True,
            "answer": _build_fallback_explanation(result),
            "sources": serialized_sources,
            "fallback": True,
        }

    try:
        context = "\n".join(x["text"] for x in sources)
        answer = chat(
            """Explain why a claim may be denied in 1-2 sentences.
Use ONLY provided policy context.
Keep risk percentage as stated.""",
            f"""Risk: {result['risk_percent']}%\nFactors: {result['risk_factors']}\nPolicy: {context}"""
        )
    except Exception as e:
        print(f"[ClaimGuard EXPLANATION WARNING] {type(e).__name__}: {e}", flush=True)
        return {
            "success": True,
            "answer": _build_fallback_explanation(result),
            "sources": serialized_sources,
            "ai_warning": str(e),
            "fallback": True,
        }

    return {
        "success": True,
        "answer": answer,
        "sources": serialized_sources,
    }


# ============================================================
# CHAT (non-streaming - kept as a fallback)
# ============================================================

def _safe_save_chat(session_id: str, role: str, message: str, user_id: int | None = None, claim_id: str | None = None):
    try:
        db.save_chat(session_id, role, message, user_id=user_id, claim_id=claim_id)
    except Exception as exc:
        print(f"[Claimy CHAT HISTORY WARNING] {type(exc).__name__}: {exc}", flush=True)


def _verified_claim_id_for_chat(claim: dict, user_id: int) -> str | None:
    raw_cid = str((claim or {}).get("claim_id") or "").strip()
    if not raw_cid:
        return None
    try:
        row = db.get_claim(raw_cid, user_id=user_id)
        return raw_cid if row else None
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception:
        return None


@app.post("/api/chat")
def api_chat(req: ChatRequest, background_tasks: BackgroundTasks, user: dict = Depends(get_current_user)):

    session = req.session_id or uuid.uuid4().hex
    user_message = (req.message or "").strip()

    if not user_message:
        raise HTTPException(status_code=400, detail="Message is required.")

    claim = req.claim or {}
    verified_claim_id = _verified_claim_id_for_chat(claim, user["id"])

    system_prompt, user_prompt, sources, is_policy_question = _build_chat_prompt(
        user_message, claim
    )

    if not is_ai_enabled():
        raise HTTPException(
            status_code=503,
            detail=(
                "AI assistant is disabled or not configured. "
                "Set AI_ENABLED=true and configure OLLAMA_HOST (with llama3.2) or OPENAI_API_KEY."
            )
        )

    try:
        answer = chat(system_prompt, user_prompt)
    except Exception as e:
        print(f"[Claimy LLM ERROR] {type(e).__name__}: {e}", flush=True)
        raise HTTPException(
            status_code=503,
            detail=str(e)
        )

    if not answer:
        raise HTTPException(
            status_code=503,
            detail="LLM returned an empty response."
        )

    background_tasks.add_task(_safe_save_chat, session, "user", user_message, user["id"], verified_claim_id)
    background_tasks.add_task(_safe_save_chat, session, "assistant", answer, user["id"], verified_claim_id)

    return {
        "session_id": session,
        "answer": answer,
        "sources": [
            {
                "text": x["text"],
                "metadata": x["metadata"],
                "distance": x.get("distance")
            }
            for x in sources
        ],
        "mode": "rag" if is_policy_question else "chat"
    }


# ============================================================
# CHAT - STREAMING (SSE)
# ============================================================

@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest, user: dict = Depends(get_current_user)):

    session = req.session_id or uuid.uuid4().hex
    user_message = (req.message or "").strip()

    if not user_message:
        raise HTTPException(status_code=400, detail="Message is required.")

    claim = req.claim or {}
    verified_claim_id = _verified_claim_id_for_chat(claim, user["id"])

    # RAG retrieval happens before the stream opens - it's fast
    # and the frontend needs sources up front anyway.
    system_prompt, user_prompt, sources, is_policy_question = _build_chat_prompt(
        user_message, claim
    )

    serialized_sources = [
        {
            "text": x["text"],
            "metadata": x["metadata"],
            "distance": x.get("distance")
        }
        for x in sources
    ]

    def event_generator():

        full_answer = ""

        try:
            yield _sse({
                "type": "start",
                "session_id": session,
                "sources": serialized_sources,
                "mode": "rag" if is_policy_question else "chat"
            })

            if not is_ai_enabled():
                yield _sse({
                    "type": "error",
                    "detail": (
                        "AI assistant is disabled or not configured. "
                        "Set AI_ENABLED=true and configure OLLAMA_HOST (with llama3.2) or OPENAI_API_KEY."
                    )
                })
            else:
                for piece in chat_stream(system_prompt, user_prompt):
                    full_answer += piece
                    yield _sse({"type": "chunk", "text": piece})

                if not full_answer:
                    yield _sse({
                        "type": "error",
                        "detail": "LLM returned an empty response."
                    })
                else:
                    yield _sse({"type": "done"})

        except Exception as e:
            print(f"[Claimy STREAM ERROR] {type(e).__name__}: {e}", flush=True)
            yield _sse({"type": "error", "detail": str(e)})

        finally:
            if full_answer:
                _safe_save_chat(session, "user", user_message, user["id"], verified_claim_id)
                _safe_save_chat(session, "assistant", full_answer, user["id"], verified_claim_id)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.get("/api/chat/history")
def chat_history(session_id: str, limit: int = 100, user: dict = Depends(get_current_user)):
    try:
        return {
            "messages": db.list_chat_messages(
                session_id,
                user_id=user["id"],
                limit=max(1, min(int(limit), 200)),
            )
        }
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"MySQL unavailable: {str(e)}"
        )


# ============================================================
# POLICY RULES
# ============================================================

@app.get("/api/policy/rules")
def policy_rules(limit: int = 100):

    try:

        return {
            "rules": list_policy_documents(
                max(1, min(int(limit), 200))
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=503,
            detail=f"RAG policy store unavailable: {str(e)}"
        )


# ============================================================
# CLAIM UPDATE (Fix Claim — corrects and re-scores in place)
# ============================================================

@app.put("/api/claims/{claim_id}")
def update_claim(claim_id: str, req: ClaimRequest, user: dict = Depends(get_current_user)):

    payload = _payload(req)

    try:

        data, result = predict(payload)

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {str(e)}"
        )

    result["claim_id"] = claim_id

    try:

        db.update_claim(
            claim_id,
            payload,
            result,
            user_id=user["id"],
        )

    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))

    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=503,
            detail=f"MySQL unavailable: {str(e)}"
        )

    return {
        **result,
        "ai_pending": True,
        "answer": "",
        "sources": []
    }


# ============================================================
# DASHBOARD STATS (User-scoped)
# ============================================================

@app.get("/api/dashboard/stats")
def dashboard_stats(user: dict = Depends(get_current_user)):
    try:
        return db.get_dashboard_stats(user_id=user["id"])
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail=f"MySQL unavailable: {str(e)}"
        )


# ============================================================
# CLAIM LIST (User-scoped)
# ============================================================

@app.get("/api/claims")
def claims(limit: int = 50, user: dict = Depends(get_current_user)):

    try:

        return {
            "claims": db.list_claims(
                user_id=user["id"],
                limit=max(1, min(int(limit), 200)),
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=503,
            detail=f"MySQL unavailable: {str(e)}"
        )


# ============================================================
# CLAIM DETAIL (User-scoped)
# ============================================================

@app.get("/api/claims/{claim_id}")
def claim_detail(claim_id: str, user: dict = Depends(get_current_user)):

    try:

        row = db.get_claim(claim_id, user_id=user["id"])

        if not row:

            raise HTTPException(
                status_code=404,
                detail="Claim not found"
            )

        return row

    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=503,
            detail=f"MySQL unavailable: {str(e)}"
        )


# ============================================================
# CLAIM DOCUMENTS & NOTIFICATIONS (User-scoped)
# ============================================================

@app.get("/api/claims/{claim_id}/documents")
def claim_documents(claim_id: str, user: dict = Depends(get_current_user)):
    try:
        return {
            "documents": db.list_claim_documents(claim_id, user_id=user["id"])
        }
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"MySQL unavailable: {str(e)}")


@app.get("/api/notifications")
def notifications(limit: int = 50, user: dict = Depends(get_current_user)):
    try:
        return {
            "notifications": db.list_notifications(
                user_id=user["id"],
                limit=max(1, min(int(limit), 200)),
            )
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"MySQL unavailable: {str(e)}")


# ============================================================
# ADMIN ROUTES (Authorized Admin Role Only)
# ============================================================

@app.get("/api/admin/claims")
def admin_claims(limit: int = 100, admin_user: dict = Depends(require_admin)):
    try:
        return {"claims": db.list_all_claims_admin(limit=limit)}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"MySQL unavailable: {str(e)}")


@app.get("/api/admin/users")
def admin_users(limit: int = 100, admin_user: dict = Depends(require_admin)):
    try:
        return {"users": db.list_users_admin(limit=limit)}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"MySQL unavailable: {str(e)}")


# ============================================================
# FRONTEND - LOGIN PAGE
# ============================================================

@app.get("/")
def index():

    login_page = FRONTEND_DIR / "login.html"

    if login_page.is_file():
        return FileResponse(login_page)

    raise HTTPException(
        status_code=404,
        detail="login.html not found"
    )


# ============================================================
# DASHBOARD
# ============================================================

@app.get("/dashboard")
def dashboard():

    dashboard_page = FRONTEND_DIR / "index.html"

    if dashboard_page.is_file():
        return FileResponse(dashboard_page)

    raise HTTPException(
        status_code=404,
        detail="Dashboard not found"
    )


# ============================================================
# STATIC FRONTEND FILES
# ============================================================

@app.get("/{path:path}")
def frontend(path: str):

    if not path:
        return index()

    target = FRONTEND_DIR / path

    if target.is_file():
        return FileResponse(target)

    login_page = FRONTEND_DIR / "login.html"

    if login_page.is_file():
        return FileResponse(login_page)

    raise HTTPException(
        status_code=404,
        detail="Frontend file not found"
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=PORT,
    )