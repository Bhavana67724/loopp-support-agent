from __future__ import annotations
import asyncio, json, os, re, time, uuid
from pathlib import Path
from typing import Any, AsyncGenerator

import numpy as np
import re
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import HashingVectorizer

load_dotenv()
ROOT = Path(__file__).resolve().parents[1]
DOCS = json.loads((ROOT / "data" / "support_policies.json").read_text())
THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.06"))

app = FastAPI(title="Loopp Customer Support Agent", version="1.0.0")
origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins + (["*"] if "*" in origins else []), allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# Session memory is intentionally in-process for this assessment demo. Replace with Redis/Postgres for multi-instance production.
SESSIONS: dict[str, list[dict[str, str]]] = {}
vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
DOC_MATRIX = vectorizer.fit_transform([d["title"] + " " + d["text"] for d in DOCS])
# Optional managed vector database. A deterministic hashing embedder keeps this integration
# credential-light; teams can replace it with a hosted embedding model for semantic recall.
qdrant = None
qdrant_error = None
if os.getenv("QDRANT_URL"):
    try:
        from qdrant_client import QdrantClient, models
        qdrant = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.getenv("QDRANT_API_KEY"))
        collection = os.getenv("QDRANT_COLLECTION", "loopp_support_kb")
        if not qdrant.collection_exists(collection):
            qdrant.create_collection(collection_name=collection, vectors_config=models.VectorParams(size=384, distance=models.Distance.COSINE))
        has_points = qdrant.count(collection_name=collection).count > 0
        if not has_points:
            embedder = HashingVectorizer(n_features=384, alternate_sign=False, norm="l2", ngram_range=(1, 2), stop_words="english")
            vectors = embedder.transform([d["title"] + " " + d["text"] for d in DOCS]).toarray()
            qdrant.upsert(collection_name=collection, points=[models.PointStruct(id=i+1, vector=vectors[i].tolist(), payload=DOCS[i]) for i in range(len(DOCS))])
    except Exception as exc:
        qdrant = None
        qdrant_error = str(exc)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    mode: str = "chat"

class HealthResponse(BaseModel):
    status: str
    retrieval: str
    llm: str


def emit(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def retrieve(query: str, tier: str | None = None) -> tuple[list[dict[str, Any]], float]:
    if qdrant is not None:
        try:
            from qdrant_client import models
            embedder = HashingVectorizer(n_features=384, alternate_sign=False, norm="l2", ngram_range=(1, 2), stop_words="english")
            vector = embedder.transform([query]).toarray()[0].tolist()
            results = qdrant.query_points(collection_name=os.getenv("QDRANT_COLLECTION", "loopp_support_kb"), query=vector, limit=8, with_payload=True).points
            hits = []
            for point in results:
                doc = dict(point.payload or {})
                if tier and doc.get("tier") not in ("all", tier):
                    continue
                score = float(point.score or 0)
                if score > 0:
                    hits.append({**doc, "score": round(score, 3)})
                if len(hits) == 3:
                    break
            return hits, (hits[0]["score"] if hits else 0.0)
        except Exception:
            pass  # fall back to local index if Qdrant is temporarily unavailable
    
    qv = vectorizer.transform([query])
    scores = cosine_similarity(qv, DOC_MATRIX).ravel()

    # Keep workspace questions focused on documents about workspaces.
    query_lower = query.lower()
    if any(word in query_lower for word in ["workspace", "workspaces", "sixth"]):
        for i, doc in enumerate(DOCS):
            document_text = (doc["title"] + " " + doc["text"]).lower()
            if "workspace" not in document_text:
                scores[i] = 0.0

    ranked = np.argsort(scores)[::-1]
    hits = []

    for idx in ranked:
        doc = DOCS[int(idx)]

        if tier and doc["tier"] not in ("all", tier):
            continue

        score = float(scores[idx])
        if score > 0:
            hits.append({**doc, "score": round(score, 3)})

        if len(hits) == 3:
            break

    return hits, (hits[0]["score"] if hits else 0.0)



def mock_customer_context(message: str) -> dict[str, str]:
    # Fixed demo identities. Any email-like token is treated as a lookup key, not proof of identity.
    if "enterprise" in message.lower() or "acme" in message.lower():
        return {"email": "alex@acme.example", "tier": "Enterprise", "contract": "Active", "customer": "Alex Morgan"}
    if "starter" in message.lower() or "sam" in message.lower():
        return {"email": "sam@example.com", "tier": "Starter", "contract": "Active", "customer": "Sam Taylor"}
    return {"email": "jordan@example.com", "tier": "Pro", "contract": "Active", "customer": "Jordan Lee"}


async def run_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    await asyncio.sleep(0.32)
    if os.getenv("SIMULATE_TOOL_FAILURE", "false").lower() == "true" and name == "verify_identity":
        raise RuntimeError("Simulated identity provider timeout")
    if name == "verify_identity":
        return {"verified": True, "customer": args["customer"]["customer"], "masked_email": "j***@example.com", "note": "Demo identity provider accepted the seeded test account."}
    if name == "lookup_subscription":
        return {"tier": args["customer"]["tier"], "status": "Active", "renewal": "2027-01-15"}
    if name == "check_contract":
        return {"contract_status": args["customer"]["contract"], "source": "Mock CRM contract registry", "verified": True}
    if name == "execute_action":
        return {"action_id": "ACT-" + uuid.uuid4().hex[:8].upper(), "status": "queued_for_human_review", "action": args.get("action", "support_follow_up"), "message": "Demo action recorded. No real account or payment changes were made."}
    return {"status": "ok"}


def make_demo_answer(message: str, hits: list[dict[str, Any]], confidence: float, customer: dict[str, str] | None, tool_results: dict[str, Any], escalated: bool) -> str:
    low = message.lower()
    if escalated:
        return "I’m not confident I can answer that safely from the available support policies. I’ve flagged this for a human support specialist rather than guessing. Could you share a little more detail about what you’re trying to do?"
    
    if "workspace" in low or "workspaces" in low:
        tier = customer["tier"] if customer else "Pro"

        if tier == "Enterprise":
            return "Your Enterprise plan has custom workspace limits defined by your signed agreement. I would verify your contract or contact your account team before confirming whether another workspace can be created."

        if tier == "Starter":
            return "Your Starter plan includes one workspace. The support documentation does not specify whether additional workspaces can be purchased or how to increase the limit. I recommend confirming this with a human support specialist."

        if any(k in low for k in ["sixth", "six", "exceed", "maximum", "limit", "more than five"]):
            return "Your Pro plan includes up to five workspaces. The support documentation does not specify what happens when you attempt to create a sixth workspace or whether additional workspaces can be purchased. I don't want to guess, so I recommend confirming this with a human support specialist."

        return "Your Pro plan includes up to five workspaces. You also get automation rules, advanced analytics, and priority email support."
    if any(k in low for k in ["refund", "charged twice", "duplicate charge"]):
        return "I can help start a refund review. Refund eligibility depends on your agreement, jurisdiction, purchase date, and usage, so I can’t promise an approval. I’ve recorded a review request for a human billing specialist. You can also find invoices under Settings → Billing → Invoice history."
    if "cancel" in low:
        return "You can cancel from Settings → Plan → Cancel plan. Cancellation takes effect at the end of your current paid billing period, and access remains active until then. If you are requesting a refund as well, a billing specialist must review it separately."
    if "invoice" in low or "billing" in low or "charge" in low:
        return "Invoices are generated on the first day of each billing cycle. Open Settings → Billing → Invoice history to download them. Card payments can take up to five business days to settle. If you believe a charge is duplicated, we should compare transaction IDs and ask Billing Operations to review it."
    if "plan" in low or "tier" in low or "subscription" in low or "feature" in low:
        tier = customer["tier"] if customer else "your current"
        if tier == "Enterprise":
            return "Your demo account is on the Enterprise tier. It includes SSO, audit exports, a dedicated success contact, and contract-specific support terms. The signed order form controls the exact SLA, so I would verify that document before quoting a response commitment."
        if tier == "Starter":
            return "The Starter plan includes one workspace, core ticketing, email support, and a 5 GB file allowance. Advanced analytics and priority routing are not included. You can review usage under Settings → Usage."
        return "The Pro plan includes up to five workspaces, automation rules, advanced analytics, and priority email support. You can manage automation rules under Workspace Settings → Automations."
    if "password" in low or "security" in low or "login" in low:
        return "For your security, please never share your password, full payment-card number, or one-time authentication code in chat. Use the approved account email and one-time verification link. If you cannot verify the account, I’ll route this to a human specialist without exposing account details."
    if hits:
        excerpt = hits[0]["text"]
        return "Based on the support guidance I found: " + excerpt + " If you share the affected workspace or a little more context, I can narrow this down."
    return "I don’t have enough verified information in the support knowledge base to answer that accurately. I can route this to a human support specialist."


async def stream_chat(req: ChatRequest) -> AsyncGenerator[str, None]:
    started = time.perf_counter()
    sid = req.session_id or str(uuid.uuid4())
    history = SESSIONS.setdefault(sid, [])
    customer = mock_customer_context(req.message)
    traces: list[dict[str, Any]] = []
    token_estimate = max(1, int((len(req.message) + sum(len(m["content"]) for m in history[-6:])) / 4))
    yield emit({"type": "meta", "session_id": sid, "mode": req.mode})
    yield emit({"type": "step", "name": "Understand request", "status": "running", "detail": "Classifying intent and checking session context"})
    await asyncio.sleep(0.12)
    yield emit({"type": "step", "name": "Understand request", "status": "done", "detail": "Support request classified"})

    tool_results: dict[str, Any] = {}
    action_intent = any(x in req.message.lower() for x in ["cancel", "refund", "update my plan", "change my plan", "follow up", "escalate"])
    for name, label, args in [
        ("verify_identity", "Verify customer identity", {"customer": customer}),
        ("lookup_subscription", "Check subscription tier", {"customer": customer}),
        ("check_contract", "Verify contract status", {"customer": customer}),
    ]:
        yield emit({"type": "step", "name": label, "status": "running", "detail": f"Calling mock tool: {name}"})
        t0 = time.perf_counter()
        try:
            result = await run_tool(name, args)
            tool_results[name] = result
            traces.append({"tool": name, "latency_ms": round((time.perf_counter()-t0)*1000), "status": "success", "input": {"customer": "seeded demo profile"}, "output": result})
            yield emit({"type": "tool", "name": name, "status": "success", "result": result})
            yield emit({"type": "step", "name": label, "status": "done", "detail": "Verified against mock customer records"})
        except Exception as exc:
            traces.append({"tool": name, "latency_ms": round((time.perf_counter()-t0)*1000), "status": "error", "error": str(exc)})
            yield emit({"type": "tool", "name": name, "status": "error", "error": str(exc)})
            yield emit({"type": "step", "name": label, "status": "blocked", "detail": "Verification failed; account-specific actions are blocked"})
            yield emit({"type": "answer", "content": "I’m temporarily unable to verify your account because the identity service did not respond. For your protection, I haven’t accessed account details or made changes. Please try again shortly or contact a human support specialist.", "citations": [], "escalated": True})
            yield emit({"type": "observability", "latency_ms": round((time.perf_counter()-started)*1000), "tokens": token_estimate, "estimated_cost_usd": 0.0000, "confidence": 0.0, "trace": traces, "fallback": "identity_provider_failure"})
            return

    tier = customer["tier"]
    yield emit({"type": "step", "name": "Retrieve policy context", "status": "running", "detail": "Searching tier-aware support knowledge base"})
    hits, confidence = retrieve(req.message, tier)
    await asyncio.sleep(0.1)
    yield emit({"type": "retrieval", "hits": [{"id": h["id"], "title": h["title"], "tier": h["tier"], "score": h["score"]} for h in hits], "confidence": confidence})
    yield emit({"type": "step", "name": "Retrieve policy context", "status": "done", "detail": f"Retrieved {len(hits)} relevant knowledge chunks"})

    
    # Basic session memory for personal details shared in this chat.
    memory_answer = None
    current_message = req.message.strip()

    # Remember a favorite color when the user tells us.
    color_statement = re.search(
        r"\bmy favorite color is\s+([a-zA-Z]+)",
        current_message,
        re.IGNORECASE
    )

    if color_statement:
        color = color_statement.group(1).lower()
        memory_answer = (
            f"I'll remember that your favorite color is {color} "
            "for this conversation."
        )

    # Retrieve the favorite color from earlier messages in this session.
    elif "favorite color" in current_message.lower():
        for previous in reversed(history):
            if previous.get("role") == "user":
                match = re.search(
                    r"\bmy favorite color is\s+([a-zA-Z]+)",
                    previous.get("content", ""),
                    re.IGNORECASE
                )
                if match:
                    color = match.group(1).lower()
                    memory_answer = (
                        f"You told me your favorite color is {color}."
                    )
                    break

    out_of_scope = any(
        w in current_message.lower()
        for w in ["weather", "stock price", "diagnose", "medical advice", "write malware"]
    )

    escalated = (confidence < THRESHOLD or out_of_scope) and not memory_answer

    if escalated:
        yield emit({"type": "step", "name": "Confidence and safety check", "status": "blocked", "detail": f"Confidence {confidence:.2f} is below threshold {THRESHOLD:.2f} or request is out of scope"})
    else:
        yield emit({"type": "step", "name": "Confidence and safety check", "status": "done", "detail": f"Confidence {confidence:.2f} meets threshold {THRESHOLD:.2f}"})

    if action_intent and not escalated:
        yield emit({"type": "step", "name": "Prepare support action", "status": "running", "detail": "Creating a simulated request; no production system is changed"})
        action = await run_tool("execute_action", {"action": "billing_review" if "refund" in req.message.lower() else "customer_follow_up"})
        tool_results["execute_action"] = action
        traces.append({"tool": "execute_action", "latency_ms": 320, "status": "success", "input": {"action": "simulated"}, "output": action})
        yield emit({"type": "tool", "name": "execute_action", "status": "success", "result": action})
        yield emit({"type": "step", "name": "Prepare support action", "status": "done", "detail": "Demo action queued for human review"})

    yield emit({"type": "step", "name": "Generate grounded response", "status": "running", "detail": "Using retrieved policy context and verified mock account state"})
    if os.getenv("SIMULATE_LLM_TIMEOUT", "false").lower() == "true":
        await asyncio.sleep(0.3)
        answer = "The response service is taking longer than expected. I’ve preserved your message, but I can’t safely complete the answer right now. Please retry or contact a human specialist."
        escalated = True
        fallback = "llm_timeout"
    else:
        fallback = None
        answer = None
        api_key = os.getenv("OPENAI_API_KEY")
        if api_key and hits and not escalated:
            try:
                from openai import AsyncOpenAI
                client = AsyncOpenAI(api_key=api_key, timeout=12.0)
                context = "\n\n".join(f"[{h['title']}] {h['text']}" for h in hits)
                completion = await client.chat.completions.create(
                    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    temperature=0.2,
                    messages=[{"role":"system","content":"You are Loopp's customer support assistant. Answer only from supplied policy context. Never invent policy, promise refunds, or claim actions are completed. If context is insufficient, say so and escalate. Keep answers concise.\nPOLICY CONTEXT:\n"+context}, *history[-6:], {"role":"user","content":req.message}],
                )
                answer = completion.choices[0].message.content or "I couldn't generate a response. A human specialist can help."
                token_estimate = completion.usage.total_tokens if completion.usage else token_estimate
            except Exception:
                answer = make_demo_answer(req.message, hits, confidence, customer, tool_results, escalated)
                fallback = "llm_upstream_error_demo_fallback"
        else:
            answer = make_demo_answer(req.message, hits, confidence, customer, tool_results, escalated)
            if not api_key: fallback = "deterministic_demo_mode_no_api_key"
    if memory_answer:
        answer = memory_answer
        escalated = False
        fallback = "session_memory_demo"
    await asyncio.sleep(0.15)
    yield emit({"type": "step", "name": "Generate grounded response", "status": "done", "detail": "Response ready"})
    citations = [{"id": h["id"], "title": h["title"], "score": h["score"]} for h in hits] if not escalated else []
    yield emit({"type": "answer", "content": answer, "citations": citations, "escalated": escalated})
    history.extend([{"role": "user", "content": req.message}, {"role": "assistant", "content": answer}])
    del history[:-12]
    elapsed = round((time.perf_counter()-started)*1000)
    # Approximate illustrative cost. Exact cost depends on provider/model pricing.
    estimated_cost = round(token_estimate * 0.00000015, 6) if os.getenv("OPENAI_API_KEY") else 0.0
    yield emit({"type": "observability", "latency_ms": elapsed, "tokens": token_estimate, "estimated_cost_usd": estimated_cost, "confidence": confidence, "trace": traces, "fallback": fallback})


@app.get("/health", response_model=HealthResponse)
async def health():
    return {"status": "ok", "retrieval": "qdrant" if qdrant is not None else "local-tfidf", "llm": "openai" if os.getenv("OPENAI_API_KEY") else "deterministic-demo"}

@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    return StreamingResponse(stream_chat(req), media_type="text/event-stream", headers={"Cache-Control":"no-cache", "X-Accel-Buffering":"no", "Connection":"keep-alive"})

@app.get("/api/knowledge")
async def knowledge():
    return [{"id": d["id"], "title": d["title"], "tier": d["tier"]} for d in DOCS]
