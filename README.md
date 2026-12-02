# Loopp Customer Support AI Agent

A full-stack assessment demo for customer support workflows: streaming chat, browser voice input/output, interruption controls, multi-tool orchestration, tier-aware RAG, confidence-based escalation, session memory, and a live observability drawer.

> **Demo safety:** Customer profiles, subscription data, contracts, and action execution are seeded mocks. No real account is accessed or changed. The built-in no-key mode is deterministic so reviewers can run the project without an LLM key.

## Architecture

```text
React + Vite (SSE client, Web Speech API, SpeechSynthesis)
                  |
                  | POST /api/chat/stream (Server-Sent Events)
                  v
FastAPI orchestration loop
  ├─ verify_identity (mock identity service)
  ├─ lookup_subscription (mock billing service)
  ├─ check_contract (mock CRM contract service)
  ├─ tier-aware retrieval over support policy chunks
  ├─ confidence + out-of-scope guardrails
  ├─ execute_action (simulated, human-review queue only)
  └─ OpenAI response (optional) / deterministic fallback
                  |
                  v
SSE events -> workflow steps, tool traces, retrieved sources,
             answer, latency, estimated tokens and cost
```

### Streaming and voice

- The API emits Server-Sent Events for each workflow transition, tool result, retrieval result, final answer, and observability payload.
- The UI incrementally consumes SSE and updates the workflow panel while the agent runs.
- Voice uses the browser Web Speech API (`SpeechRecognition` / `webkitSpeechRecognition`) for speech-to-text and `SpeechSynthesis` for spoken responses. The waveform is a live state indicator, not a microphone amplitude meter.
- Stop/interrupt cancels in-flight fetch or speech synthesis. Starting a new turn also cancels current speech.
- Browser speech recognition support varies; use a current Chromium browser and allow microphone access.

### RAG and grounding

- The sample knowledge base is `backend/data/support_policies.json`.
- Documents are pre-chunked into small policy units (one topic per record) with `id`, `title`, `tier`, and `text` metadata. This keeps retrieval citations understandable and lets plan-specific material be filtered before ranking.
- Local retrieval uses TF-IDF word/bigram vectors and cosine similarity so the demo runs without external credentials. `CONFIDENCE_THRESHOLD` defaults to `0.06`; low-scoring or out-of-scope requests are escalated rather than answered from guesswork.
- For a production deployment, replace the local retriever with Qdrant Cloud (the environment template reserves `QDRANT_URL`, `QDRANT_API_KEY`, and `QDRANT_COLLECTION`) and dense embeddings. The included default path intentionally favors reproducibility over pretending a remote vector database is configured.
- Optional OpenAI generation receives only retrieved policy text and is instructed not to invent policies, promise refunds, or claim simulated actions are complete. If the provider times out, deterministic fallback messaging is used.

### Tool orchestration

The custom async state machine calls at least three mock tools in order:
1. `verify_identity`
2. `lookup_subscription`
3. `check_contract`

For cancellation/refund/follow-up intent, it additionally calls `execute_action`, which returns a simulated `queued_for_human_review` result. Identity failure blocks downstream account-specific work. This is intentionally a deterministic orchestration loop rather than an opaque autonomous agent framework so reviewers can inspect every transition.

### Observability

The drawer exposes workflow step states, tool traces and payloads, retrieval hits and scores, end-to-end latency, estimated token count, illustrative cost, and active fallback mode. Cost is an estimate only; provider pricing and token accounting vary by model.

## Run locally

Requirements: Python 3.11+, Node.js 20+.

### 1. Start the API

```bash
cd backend
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
cp .env.example .env  # Windows: copy .env.example .env
uvicorn app.main:app --reload --port 8000
```

Health check: http://localhost:8000/health

### 2. Start the UI (new terminal)

```bash
cd frontend
npm install
cp .env.example .env  # Windows: copy .env.example .env
npm run dev
```

Open http://localhost:5173.

### Optional real LLM

Add `OPENAI_API_KEY` to `backend/.env`. The demo works without it. Do not commit `.env` or paste secrets into GitHub. `OPENAI_MODEL` defaults to `gpt-4o-mini`.

### Failure-mode demos

Set one of these in `backend/.env`, restart the API, and submit a chat:

```env
SIMULATE_TOOL_FAILURE=true  # identity tool fails; account actions are blocked
SIMULATE_LLM_TIMEOUT=true   # response service timeout fallback
```

Restore both to `false` for the standard walkthrough.

## Deploy

### Backend: Render

1. Push this repository to GitHub.
2. In Render, create a **Web Service** from the repository.
3. Set Root Directory to repository root. The included `backend/render.yaml` describes the Docker service; alternatively set Dockerfile path to `backend/Dockerfile` and Docker context to `.`.
4. Add environment variables: `CORS_ORIGINS=https://YOUR-FRONTEND.vercel.app`, `OPENAI_API_KEY` (optional), `OPENAI_MODEL=gpt-4o-mini`.
5. Deploy and confirm `https://YOUR-API.onrender.com/health` returns `{"status":"ok",...}`.

### Frontend: Vercel

1. Import the same GitHub repository into Vercel.
2. Set Root Directory to `frontend`.
3. Add `VITE_API_URL=https://YOUR-API.onrender.com`.
4. Deploy. Add the final Vercel URL to backend `CORS_ORIGINS` and redeploy the backend.
5. Test chat, voice, workflow progress, sources, and failure handling on the public URL.

For a persistent multi-instance production deployment, move in-memory sessions to Redis/Postgres, configure a managed vector database with embeddings, add authentication and rate limiting, and use a dedicated speech provider if cross-browser voice parity is required.

## API

- `GET /health` — service status and active modes.
- `GET /api/knowledge` — sample policy chunk metadata.
- `POST /api/chat/stream` — request body `{ "message": "...", "session_id": null, "mode": "chat" }`; response is `text/event-stream`.

SSE event types: `meta`, `step`, `tool`, `retrieval`, `answer`, `observability`.

## Assessment walkthrough (5–8 minutes)

1. **0:00–0:40 — Product overview:** explain the customer support use case and show the chat/voice toggle.
2. **0:40–1:50 — Streaming workflow:** ask “What features are included in my plan?” Show the identity, subscription, contract, retrieval, and generation steps updating live.
3. **1:50–2:40 — Grounding:** expand Retrieval & Sources, point to policy title, tier, and similarity score; ask an invoice or cancellation question and show citations.
4. **2:40–3:40 — Tool orchestration:** ask “I was charged twice. Can you start a refund review?” Show the four tools and clarify the action is simulated and routed for human review.
5. **3:40–4:50 — Voice:** enable voice, speak a short billing question, show the transcript and spoken answer. Interrupt speech using the Interrupt control or start a new message.
6. **4:50–5:50 — Guardrails:** ask an unrelated/out-of-scope question and show escalation. Optionally turn on `SIMULATE_TOOL_FAILURE` and show identity failure blocks account work.
7. **5:50–6:30 — Observability and trade-offs:** show latency, token estimate, cost estimate, traces, TF-IDF local fallback, and explain the production Qdrant/Redis upgrades.

## Quality checklist before submission

- [ ] `GET /health` works on deployed API.
- [ ] Public UI can send a chat and receive an SSE response.
- [ ] A plan question returns tier-aware information and source evidence.
- [ ] Refund/cancellation request runs the simulated action and states that no real change was made.
- [ ] Voice input/output works in the browser and interruption stops speech.
- [ ] Out-of-scope and low-confidence requests escalate.
- [ ] README has no secrets and `.env.example` is committed.
- [ ] GitHub repository is public or reviewer has access.
- [ ] Loom link is viewable by anyone with the link.
