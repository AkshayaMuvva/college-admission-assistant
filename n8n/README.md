# n8n Workflow (TN College Chatbot)

This folder contains an importable n8n workflow:

- `tn-college-chatbot-workflow.json`

## What it does

1. Receives chat requests at a webhook (`POST /webhook/tn-college-chat`).
2. Normalizes `message` and optional `session_id`.
3. Validates input.
4. Calls your local API endpoint (`POST http://host.docker.internal:8000/chat`).
5. Returns JSON response to caller.

## Setup Steps

1. Start your Python API server:
   - `uvicorn app:app --reload --port 8000`
2. In n8n, import `tn-college-chatbot-workflow.json`.
3. Open node `Call RAG API` and verify URL:
   - Docker n8n -> Python on host: `http://host.docker.internal:8000/chat`
   - Local n8n process -> Python local: `http://localhost:8000/chat`
4. Activate the workflow.
5. Use the webhook URL from n8n in the frontend (see `frontend/app.js`).

## Request Body Example

```json
{
  "message": "What are documents required for Anna University?",
  "session_id": "optional-session-id"
}
```

## Response Example

```json
{
  "session_id": "...",
  "answer": "...",
  "intent": "documents",
  "college_filter": "Anna University, Chennai",
  "needs_clarification": false,
  "clarification_question": ""
}
```
