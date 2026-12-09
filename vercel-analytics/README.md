# FutureX Student Analytics

This is an isolated TypeScript/Vercel analytics service alongside the existing Python Telethon customer-support app. It uses Neon PostgreSQL for persistent analytics and serves the responsive dashboard from `public/index.html`; existing chatbot behavior is retained.

## Plan and architecture

- **Database:** `schema.sql` defines indexed `student_questions` and `weekly_reports` tables. `scripts/setup-db.ts` applies the schema; `scripts/seed.ts` inserts repeatable synthetic activity for dashboard preview.
- **Vercel APIs:** `/api/analytics` returns daily activity, KPIs, topic groups, activity heatmap, top repeated question groups, and unanswered/flagged items. `/api/questions` provides authenticated search/filter/pagination, CSV export, and a separately authenticated ingest endpoint. `/api/health` checks Neon connectivity and required tables without exposing credentials.
- **Reports:** `/api/reports/generate` creates a JSON weekly brief with Gemini when questions exist for the previous complete week; it rejects empty weeks instead of inventing insights. Temporary Gemini failures retry fallback keys/models within the Vercel function deadline. `/api/cron/weekly-report` is protected by `CRON_SECRET` and runs weekly as configured in `vercel.json`. Reports are upserted by week.
- **Dashboard:** Static responsive UI with activity charts, topic distribution, rankings, heatmap, question explorer/detail drawer, report history/generation, CSV export, print/PDF, demo preview, and light/dark mode.
- **Chatbot integration:** If `ANALYTICS_INGEST_URL` and `ANALYTICS_INGEST_TOKEN` are configured in the Python app, processed Telegram questions are sent to this API. Telegram chat identifiers are HMAC-pseudonymized before they leave the Python service.

## Local setup

Use Node.js 22+ and a Neon database:

```powershell
cd .\vercel-analytics
npm install
Copy-Item .env.example .env.local
```

Set `DATABASE_URL`, `ANALYTICS_API_TOKEN`, `ANALYTICS_INGEST_TOKEN`, `GEMINI_API_KEY`, and `CRON_SECRET` in `.env.local`. Add `GEMINI_API_KEY2` through `GEMINI_API_KEY5` as optional backups. Use separate long random values for each token. On quota exhaustion, each key is tried in order before moving to the next model. `GEMINI_MODELS` controls model fallback order; the default uses Gemini 3.8 Flash, 3.6 Flash, 3.5 Flash-Lite, 3.1 Flash-Lite, and 3 Flash Preview. Keys belonging to the same Google project share its quota. Gemini 2.5 Flash is deprecated and 3.8 Flash-Lite is TTS-only, so neither is used for text generation. Then:

```powershell
npm run db:setup
npm run db:seed
npm test
npm run build
npm run dev
```

The seed command deletes only records whose `student_id` starts with `demo-student-`, then recreates 30 days of clearly synthetic sample data. Do not use demo seed data in a live student reporting database. If Neon is not configured, the dashboard displays a visibly labeled local demo preview; APIs do not fabricate live data.

After starting `vercel dev` with the seeded Neon database and `ANALYTICS_API_TOKEN` in `.env.local`, run `npm run smoke:api` to check the daily aggregation, ranked questions, seeded question feed, and report history endpoints. Optionally set `SMOKE_API_URL` to target a deployed preview. Report generation calls Gemini and should be tested separately only when you intend to use the configured API key.

## Vercel deployment

1. Import the repository and set the Vercel **Root Directory** to `vercel-analytics`.
2. Set `DATABASE_URL` to Neon’s pooled connection string, plus `ANALYTICS_API_TOKEN`, `ANALYTICS_INGEST_TOKEN`, `GEMINI_API_KEY`, and `CRON_SECRET` in Preview/Production environment settings. Add `GEMINI_API_KEY2` through `GEMINI_API_KEY5` only if you have separate Gemini projects/quotas.
3. Run `npm run db:setup` and (only for a demo environment) `npm run db:seed` against the intended Neon database.
4. Deploy. The dashboard requires the exact `ANALYTICS_API_TOKEN` value configured for that Vercel environment; enter it when prompted. If `/api/health` reports missing tables, run `npm run db:setup` against the same `DATABASE_URL`. Vercel Cron invokes the prior complete Monday–Sunday week at 00:00 UTC each Monday.
5. To connect the Python Telegram service on Render, set `ANALYTICS_INGEST_URL` to `https://<deployment>/api/questions` (the endpoint path is exactly `/api/questions`) and set `ANALYTICS_INGEST_TOKEN` to the same secret configured in Vercel. The bot sends `POST` requests with `Authorization: Bearer <ANALYTICS_INGEST_TOKEN>` and JSON fields `student_id`, `question_text`, `topic_category`, `ai_answer_summary`, `is_answered`, `is_flagged`, and `source_message_id`. Staff resolutions use the same endpoint with `?action=resolve` and JSON fields `student_id` and `answer_summary`. Without these Render settings the dashboard remains empty.

All data APIs require bearer-token authentication. The ingestion route uses its own token, and the cron route accepts only `CRON_SECRET`. `/api/health` reports whether configuration exists without disclosing credentials. SQL values use Neon’s parameterized tagged-template API.

## API outline

- `GET /api/health`: safe configuration status (no credentials).
- `GET /api/analytics?period=7|14|30` (or `from=YYYY-MM-DD&to=YYYY-MM-DD`): authenticated aggregates.
- `GET /api/questions?q=&category=&unanswered=true&page=1&limit=25`: authenticated question feed; append `format=csv` to export.
- `POST /api/questions`: ingestion token + JSON question event; add `?action=resolve` for the staff-resolution payload.
- `GET /api/reports?week_start=YYYY-MM-DD`: report history.
- `POST /api/reports/generate`: generate and save last complete week's AI report.
- `GET /api/cron/weekly-report`: Vercel Cron-only generation endpoint.

## Data handling notes

The analytics API stores question text and pseudonymous student identifiers; this is still sensitive educational data. Restrict Vercel/Neon access, use TLS, define retention and access policies, and get required consent before exporting interaction text to Gemini. The weekly-report prompt requests aggregate-grounded summaries and excludes student identifiers. Verify Gemini and Neon data-processing terms for your jurisdiction before production use.

The frequency grouping is a deterministic normalization of words, common education/support synonyms, and number words—not an embedding-based semantic classifier. It can be extended with a reviewed topic taxonomy or multilingual classifier once representative, consented data is available. The project never invents live counts when Neon is unavailable.
