# Telegram AI Customer Service

An async starter system for customer support on a Telegram **user account** (Telethon), with a ChromaDB knowledge base, an SQLite audit trail, and a password-protected FastAPI admin dashboard.

## Safety and operating mode

- The system defaults to **approval-first** (`APPROVAL_REQUIRED=true`). Suggested answers are kept in the staff dashboard and are not sent to customers. An escalation's safe holding message is sent immediately and the chat remains active unless an admin explicitly pauses it in the dashboard.
- To enable automatic replies after evaluating the system, set `APPROVAL_REQUIRED=false`. Keep `ADMIN_HOST=127.0.0.1` unless access is restricted by a trusted network proxy/firewall.
- Configure a strong `ADMIN_PASSWORD` before starting. The dashboard and its API use HTTP Basic authentication.
- AI replies are only sent to a customer who has messaged the account. The assistant does not initiate conversations.
- Standalone greetings, thanks, and brief acknowledgements are answered by the configured LLM in the customer's language. Amharic written with Latin letters is answered in Amharic Fidel script; company questions remain grounded in the verified knowledge base.
- Staff messages sent manually from the connected Telegram account are logged and can resolve open escalations, but do not pause AI replies. Only an explicit dashboard pause stops AI replies.
- The model is instructed to use verified knowledge only, must cite retrieved chunk IDs internally, and escalates when retrieval confidence or source support is inadequate. No LLM-based grounding check can guarantee truth; keep approval mode on until measured against your own support cases.
- Historical chat data is sensitive. Get permission to process it, remove personal identifiers where practical, and secure local database/vector files and backups.

## Requirements and setup

Python 3.11+ is required. Install dependencies in a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`:

1. Create Telegram API credentials at [my.telegram.org](https://my.telegram.org) and set `TELEGRAM_API_ID`, `TELEGRAM_API_HASH`, and optionally `TELEGRAM_PHONE`.
2. Set `LLM_PROVIDER=openai` with `OPENAI_API_KEY`, or `LLM_PROVIDER=google` with `GOOGLE_API_KEY`. Optional `GOOGLE_API_KEY2` through `GOOGLE_API_KEY5` are tried on quota exhaustion. The default Google chat model is `gemini-3.6-flash`; fallback models are configured by `GOOGLE_CHAT_FALLBACK_MODELS`.
   Google requests default to 20 seconds per attempt (minimum 10 seconds), with model/key fallback bounded to 75 seconds. Supported Gemini 3 chat models use minimal thinking, and Gemini 4 Hydrogen uses low thinking. Keep `GOOGLE_EMBEDDING_MODEL` fixed so stored vectors remain compatible. Google keys in the same project share quota, so backups only add capacity when they have independent quotas.
3. Set a unique `ADMIN_PASSWORD`. Optionally set `TELEGRAM_ADMIN_CHAT_ID` to a staff group/user to receive handoff and draft notifications.
4. Review the debounce, retrieval similarity, and upload-size settings.
5. Customize the company name, opening greeting, voice, and localized holding messages in `config/persona.yaml`.

Start the application from the project directory:

```powershell
python main.py
```

On the first local run, Telethon may ask for your phone verification code and (if enabled) two-step verification password. The session file grants access to the Telegram account: keep it private and never commit or share it.

For a non-interactive host such as Render, authenticate locally and store the resulting StringSession as a secret environment variable:

```powershell
python -m scripts.generate_telegram_session
```

Enter the Telegram verification code and 2FA password only in your local PowerShell prompt. Copy the printed session string into Render's `TELEGRAM_SESSION_STRING` environment variable; do not paste it into chat or commit it. The admin panel is at `http://127.0.0.1:8000/`.

### Render uptime monitoring

The service provides a public status page at `/status` and a lightweight JSON health check at `/healthz`. Configure an HTTP uptime monitor to request `https://<your-service>.onrender.com/healthz` every 5 minutes; it should receive HTTP 200 with `{"status":"ok"}`. The staff dashboard at `/` remains protected by HTTP Basic authentication.

Health checks can help reveal availability, but Render may still spin down a free service or change how monitor traffic is treated. For guaranteed always-on operation, use a Render plan that includes it. The checked-in `render.yaml` currently specifies the `starter` plan, so confirm the deployed service's plan in the Render dashboard.

## Production persistence

Set `DATABASE_URL` in Render to a PostgreSQL/Neon connection URL to persist conversations, incoming-message deduplication receipts, paused chats, escalations, feedback, staff-managed knowledge sources, and style examples across deploys. The bot uses SQLite at `DATABASE_PATH` when `DATABASE_URL` is empty. Configure the URL as a Render secret. On first startup with a relational database, existing local Chroma knowledge and style records are migrated once; later startups rebuild the Chroma index from relational records and bundled starter files.

ChromaDB is a derived local index under `data/` and can be rebuilt from the relational database and `knowledge_base_ready/` files, so staff-added knowledge and style examples do not depend on a persistent Render disk when `DATABASE_URL` is configured. File-based Telegram sessions remain under `data/`; use `TELEGRAM_SESSION_STRING` for deployments without persistent session storage.

## Architecture

- `telegram_client/userbot.py`: private-message handling, persisted event deduplication, per-chat serialized processing, takeover checks, draft/auto-reply flow, and optional staff notifications.
- `telegram_client/humanizer.py`: coalesces message bursts with a history cutoff and sends a typing action before replies.
- `core/llm_client.py`: async OpenAI and Google GenAI adapters for chat completion and multilingual embeddings.
- `core/rag_engine.py`: persistent `company_knowledge` and `chat_style_examples` Chroma collections. Knowledge is chunked and embedded; style examples are never treated as factual evidence.
- On startup, `.txt` and `.md` files in `knowledge_base_ready/` are idempotently synced into the knowledge collection, including updates when a source file changes.
- `core/anti_hallucination.py`: contextual retrieval for follow-ups, strict company-context-only answers, retrieval similarity gate, citation validation, language selection, and localized escalation response.
- `database/db.py`: SQLite/Postgres conversation log, incoming-message deduplication, paused-chat state, escalations, learning feedback, durable knowledge/style records, and Chroma migration metadata.
- `admin_panel/`: authenticated dashboard and API for knowledge editing/uploads, escalations, draft approvals, and AI resume controls.
- `core/learning_pipeline.py`: approved-answer ingestion and JSONL export.

SQLite and Chroma data are created under `data/` by default. Back them up and restrict filesystem access.

## Student analytics dashboard (Vercel + Neon)

The optional analytics service is maintained separately so Vercel's Node runtime does not replace the Telegram bot's Python runtime. See the [analytics setup and deployment guide](vercel-analytics/README.md). To send processed questions to Neon, configure `ANALYTICS_INGEST_URL` and `ANALYTICS_INGEST_TOKEN` in the Python environment; the bot hashes Telegram student identifiers before ingestion.

## Staff workflow

1. Add trusted facts/FAQs or upload `.txt`, `.md`, and text-based `.pdf` files in the dashboard.
2. Review drafts in approval-first mode; edit and approve the answer to send it to the customer. This does not pause AI. Optionally add the approved Q&A to verified knowledge.
3. For an escalation, write and send the human reply in the dashboard. The answer is recorded as feedback; optionally add it to the knowledge base. The AI remains active unless explicitly paused.
4. Use **Pause AI** or **Resume AI** in the dashboard to control a chat's pause state. Approved examples can be exported from the dashboard as JSONL.

## Import historical chat examples

CSV and JSON inputs must contain text columns/keys for customer questions and agent answers (default: `question` and `answer`):

```powershell
python -m scripts.import_historical_chats .\support_examples.csv
python -m scripts.import_historical_chats .\support_examples.json --question-column customer --answer-column agent
```

Imported examples inform tone only, not company facts. Review and sanitize records before importing. A JSON file may be an array of objects or an object containing a `conversations` array.

## Limitations

- Language identification and multilingual quality depend on the selected model; localized fallback strings are configured in `config/persona.yaml`.
- Similarity thresholds require calibration against representative support questions and an evaluation set.
- The dashboard is intentionally a small single-admin interface, not a multi-user permissions or audit-management system. Do not expose it directly to the public internet.
- PDF ingestion extracts selectable text only; scanned documents need OCR before upload.
