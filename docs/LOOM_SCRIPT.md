# 6-minute Loom walkthrough script

## Before recording

- Start the API and UI locally, or open your deployed frontend.
- Use a Chromium browser and allow microphone access.
- Make sure `SIMULATE_TOOL_FAILURE=false` and `SIMULATE_LLM_TIMEOUT=false`.
- Keep the observability drawer open.
- Use the seeded demo customer only; all records and actions are simulated.

## 0:00–0:40 — Introduction

“Hi, I’m Bhavana. This is my full-stack customer support AI agent for the Loopp technical assessment. I focused on four things: grounded answers from support policies, verified customer context through tools, real-time streaming updates, and safe escalation when confidence is low. The demo data and actions are mocked, so it never changes a real customer account.”

## 0:40–1:45 — Streaming chat and orchestration

Ask: **“What features are included in my plan?”**

“As the request comes in, the frontend receives Server-Sent Events from FastAPI. You can see the state machine verify identity, look up the subscription, and check contract status. These are separate mock tools with explicit results. Only after verification does the agent retrieve policy context and generate an answer.”

Point to the workflow and tool traces drawer.

## 1:45–2:35 — RAG and citations

Ask: **“How do I download my invoice?”**

“The knowledge base is split into small topic-level chunks. Each chunk has an ID, title, tier metadata, and policy text. I use TF-IDF word and bigram vectors with cosine similarity in the local demo; when configured, the same retrieval interface can use Qdrant. I filter by the verified customer tier and return source titles and scores. The answer is grounded in the retrieved billing policy.”

Expand Retrieval & Sources and show the billing policy hit.

## 2:35–3:25 — Simulated action

Ask: **“I was charged twice. Can you start a refund review?”**

“The orchestration loop recognizes that this needs an action, but the action is deliberately not a direct refund. It creates a simulated billing review request that is queued for human review. The policy guardrail explicitly prevents the agent from promising refund eligibility.”

Show `execute_action` and the answer language.

## 3:25–4:30 — Voice and interruption

Enable voice mode, press Talk, and ask: **“Can you explain how cancellation works?”**

“The voice interface uses browser speech recognition for input and speech synthesis for output. The transcript appears in the interface, and the same backend session is used for chat and voice. If the assistant is speaking, I can interrupt playback; sending another message also cancels the current speech.”

Use the Interrupt button while speech is playing, or send a follow-up message.

## 4:30–5:20 — Guardrails and fallback

Ask: **“What will the weather be tomorrow?”**

“This is outside the product support knowledge base, so the confidence and scope checks route it to a human instead of guessing. Identity verification failure and LLM timeout can also be simulated through environment flags. An identity failure blocks account-specific tools.”

## 5:20–6:10 — Observability and trade-offs

“Finally, the observability drawer exposes end-to-end latency, estimated token count and cost, retrieval similarity, tool traces, and fallback mode. I chose a transparent custom state machine rather than a framework abstraction so the execution path is easy to inspect. For production, I would persist sessions in Redis or Postgres, use a managed vector database with a semantic embedding model, add authentication and rate limits, and use a dedicated speech service for consistent browser support.”

## Closing

“That’s the walkthrough. The repository includes setup instructions, environment examples, the policy chunks, deployment steps, and the trade-offs. Thank you for reviewing my submission.”
