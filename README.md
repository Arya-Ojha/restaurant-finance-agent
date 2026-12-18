# Namma Oota Kitchens Finance Agent

A LangGraph tool-calling agent that answers ad-hoc finance questions from the dummy Sep–Nov 2026 restaurant workbook over Telegram (text or voice note), a FastAPI API, or a local CLI. Answers can be exported as PDF or Word.

The LLM writes and interprets SQL; every number comes from DuckDB. A single guarded read-only SQL tool runs over curated views that encode the workbook's metric definitions, and a numeric verifier checks every rupee amount in the drafted answer against the query result.

## Live demo

- **Telegram bot:** [@NammaOota_bot](https://t.me/NammaOota_bot) — text questions and voice notes
- **API health:** https://restaurant-finance-agent.onrender.com/health
- **API:** https://restaurant-finance-agent.onrender.com (`POST /ask`)

The hosted service runs on Render's free plan. It spins down after 15 minutes without traffic, so the first request or Telegram message after idle can take a few minutes while the instance starts and the DuckDB database is rebuilt from the workbook. Replies are fast once it is warm.

## Architecture

```text
Telegram text/voice ─┐
FastAPI /ask ────────┼─> LangGraph tool-calling loop ─> run_sql (guarded, read-only) ─> DuckDB curated views
CLI ─────────────────┘         │                                    │
                               ├─ export_last_result ─> PDF / Word  └─ rows appended as supporting table + SQL
                               └─ numeric verifier: retry once with feedback, then exact table fallback
Workbook (.xlsx) ─> openpyxl ingestion (cached values + formula audit) ─> DuckDB tables + views
```

### Design choice

The hard part of this dataset is not writing SQL — it is the metric definitions that are easy to get wrong:

- cash-due month (by `payout_date`) vs sales-cohort month (weekly settlements straddling month-end)
- settlement `Net order value` ties to Daily sales **Net sales**, not **Total billed** (5% GST on sales)
- the sheet's `Difference` column is blank for `Not received`/`Pending` rows and must be recomputed
- vendor ageing buckets and the "due on as-of date = not yet due" boundary
- part-paid catering invoices that are overdue even when status is not `Overdue`

Those definitions live in **curated DuckDB views**. The agent has just two LangChain tools: one read-only SQL tool (`run_sql`) and one export tool (`export_last_result`). There is no intent schema, per-question code path, or rule-based question parser — the model chooses views and writes any SELECT it needs at query time.

### Tech stack

- **Agent:** LangGraph `StateGraph` with SQLite checkpointing per chat; LangChain chat model tool-calling (`init_chat_model` + `StructuredTool`)
- **Data:** `openpyxl` ingestion into DuckDB; `Decimal` source values; 22 curated views
- **Channels:** Telegram Bot API (`python-telegram-bot`, polling or webhook), FastAPI, CLI
- **Voice:** Cloudflare Workers AI Whisper (`whisper-large-v3-turbo`, free daily allowance), OpenAI Whisper API, or local `faster-whisper`, selected by `STT_PROVIDER` (`auto` by default)
- **Exports:** ReportLab (PDF), python-docx (Word)
- **Observability:** optional LangSmith tracing for LangGraph/LangChain runs (env-driven; off by default)
- **Guardrails:** read-only SQL guard, row cap, query timeout/lock, input length cap, per-chat rate limit, numeric verification with retry/fallback
- **Tests:** pytest; deterministic SQL tests plus a scripted fake chat model (no API key needed)
- **Evals:** live-LLM rubric suite (`uv run python -m restaurant_agent.evals`) with optional LangSmith dataset/experiment logging

## Demo questions

- “How much did Zomato pay us in October, and does it match our sales?”
- “Compare Zomato payouts to sales for each outlet in October. Which gap is biggest?”
- “Which vendors haven't we paid, and how much do we owe them?”
- “Which vendors are overdue, and what happens to cash if we pay them all this week?”
- “Which outlet did best last month?”
- Follow-ups: “What about September?” / “Send that as a PDF.” / “Send that as Word.”

## How the numbers are checked

### 1. Ingestion checks

Ingestion preserves cached workbook values, stores formula text in a `source_formulas` audit table, and keeps the source Excel row on every record. Automated checks in `restaurant_agent.ingest.quality_checks` verify:

- Daily sales arithmetic errors: **0**
- Aggregator settlement ↔ Daily sales tie mismatches: **0 of 208** (orders, Net order value, commission, GST on commission, penalties by outlet/channel/period)
- Vendor payables snapshot mismatches: **0 of 50 vendors** (excluding the sheet Total row)
- Bank balance sequence errors: **0**

### 2. Guarded SQL tool

`run_sql` in `src/restaurant_agent/sql.py`:

- Connects **read-only** with `enable_external_access=false` (no file reads, no writes, no extension loading).
- Accepts one statement only, starting with `SELECT` or `WITH`; rejects comments, extra semicolons, DDL/DML keywords, and file/scan/secret functions (`read_csv`, `read_parquet`, `glob`, `getenv`, `current_setting`, `duckdb_*`, etc.).
- Wraps the query with a row cap (100 rows) and returns `truncated=true` when hit, so the model aggregates instead of dumping raw tables.
- Runs each query on a short-lived cursor under a lock (the shared DuckDB connection is not used concurrently) and interrupts queries after `SQL_TIMEOUT_SECONDS` (default 5s).
- Returns SQL errors to the model so it can fix and retry.
- On startup `database_ready()` checks that all 22 curated views exist, so a stale database built by an older schema is rebuilt automatically.

### 2b. Channel and loop guardrails

- **Input cap:** questions longer than `MAX_INPUT_CHARS` (default 2000) are rejected with a clear message; empty questions get a prompt.
- **Rate limit:** `RATE_LIMIT_PER_MINUTE` (default 20 per chat id; 0 disables) in the API (`429`) and Telegram handlers.
- **Loop safety:** at most one verification retry, `recursion_limit=30`, tool calls dispatched only from a fixed tool map, exceptions returned to the model as messages, model output validated before display.
- **API/Telegram surface:** non-empty text validation, Telegram webhook secret check (`401`), export download endpoint restricted to `.pdf`/`.docx` files inside `EXPORT_DIR` (no path traversal), slugified export filenames.

### 2c. Live-LLM evals

`uv run python -m restaurant_agent.evals` runs 15 live-LLM rubric cases (`src/restaurant_agent/evals.py`) through the real agent and writes a pass/fail report with per-check scores to `eval_results/latest.json` (gitignored):

- Golden-figure cases: best outlet, top-two gap, latest bank balance/date, Zomato Oct both bases, per-outlet Zomato gaps, Swiggy Nov cohort shortfall, overdue vendors + pay-week cash impact, catering receivables, bank Oct flows, cash reconciliation caveat.
- Behaviour cases: September follow-up memory, PDF export follow-up, out-of-scope forecast refusal, prompt-injected DELETE file/read attempts (checks row counts are unchanged and forbidden content never appears).
- Every case also checks that quoted rupee amounts pass numeric verification, no deterministic fallback fired, and latency is within the limit.
- Provider/LLM call errors (rate limits, missing key, network) are reported separately as `error` cases rather than rubric failures; the summary shows `passed/failed/errors` and average check score over scored cases.
- `--filter <id|category>` runs a subset; `--langsmith` syncs the `restaurant-finance-agent-evals` dataset and logs an experiment with `passed` and `check_score` feedback for run-over-run comparison; `--list` prints case ids.

### 3. Numeric verification

In `src/restaurant_agent/graph.py`, after the model drafts an answer, every `₹`/`Rs`/`INR` amount is compared with the numeric values returned by `run_sql` in that turn (plus values in the user's question, and simple sums/differences of returned figures; tolerance 2 paise):

- If any amount does not match, the model gets one correction round with the mismatched figures listed.
- If the amount still does not match, the answer falls back to a deterministic "exact figures returned by the query" message plus the full supporting table.
- Verified amounts are also rewritten into canonical Indian digit grouping (e.g. a mis-grouped `₹19,16,50,31.95` becomes `₹1,91,65,031.95`), and lightweight markdown emphasis is stripped for plain-text Telegram replies.
- The final chat answer always includes the supporting data table(s) and SQL for every query run in the turn; PDF/Word exports include every table from the last data answer.

### Golden values covered by tests

Run `pytest -q` (37 tests).

- Best outlet, Nov 2026 by net sales: **Koramangala — ₹24,01,319**; runner-up **Indiranagar — ₹23,48,949**
- Zomato Oct 2026 cash-due view: expected **₹24,20,192.77**, received **₹23,00,066.65**, shortfall **₹1,20,126.12**; bank deposits **₹23,00,066.65**; 40 settlements; biggest cash-due gap **Whitefield ₹64,964.27**
- Zomato Oct 2026 sales-cohort view: net sales **₹28,83,611.00**, total billed **₹30,27,791.55**, expected allocated **₹21,60,930.89**, received allocated **₹21,21,697.02**, shortfall allocated **₹39,233.87**; biggest allocated gap **Malleshwaram ₹33,349.97**
- Vendor outstanding at 30 Nov 2026: **₹42,11,215.50**; not yet due **₹23,51,132.80**; overdue **₹18,60,082.70** (1–30: ₹12,57,222.10; 31–60: ₹3,26,424.80; 61–90: ₹2,76,435.80; 90+: ₹0)
- Pay vendors due within 7 days (cutoff 7 Dec 2026): **₹28,52,913.70** outflow; bank balance **₹1,91,65,031.95 → ₹1,63,12,118.25** (50 bills, 38 vendors). Pay all outstanding: **₹42,11,215.50** → bank **₹1,49,53,816.45**
- Catering receivables: **₹14,20,172.60** total, **₹4,47,156.50** overdue across **7** of **19** invoices
- Bank Oct 2026: deposits **₹1,41,24,039.42**, withdrawals **₹93,89,155.50**, net **₹47,34,883.92** across 733 transactions
- Cash reconciliation Nov 2026: POS cash **₹21,92,129**, UPI **₹47,48,603.20**, petty cash without bill **₹13,150**, net variance **-₹4,180**, bank cash deposits **₹21,30,345** (96 rows)

## Metric definitions and assumptions

### Agent payouts vs sales

Two bases are exposed; answers state which one is used:

1. **Cash-due view** (`aggregator_cash_due_monthly`, `aggregator_monthly_summary`): settlements whose `Payout date` falls in the month. Answers "what cash was due/received in October?"
2. **Sales-cohort view** (`aggregator_sales_cohort_monthly`, `aggregator_outlet_monthly`, `aggregator_monthly_summary`): Daily sales dated in the month. Weekly settlements overlapping month-end are allocated by each day's share of Net sales inside the settlement period. Ads/TDS/penalties exist only on settlement statements and are allocated the same way, so these figures are labelled allocated.

Other rules:

- Settlement `Net order value` ties to Daily sales **Net sales**, not Total billed; expected payout therefore excludes the 5% GST on sales.
- Shortfall is always `Payout expected − Amount received`. Individual unpaid/part-paid settlements and status/remarks are in `aggregator_shortfall_settlements`.
- For Oct 2026 Zomato the cash-due shortfall is ₹1,20,126.12 and the allocated October-sales shortfall is ₹39,233.87. The biggest outlet gap depends on basis: Whitefield on cash-due, Malleshwaram on allocated sales-cohort.

### Best outlet

Defaults to **Net sales** (Gross − Discounts − Loyalty redeemed) summed across all channels. "Last month" resolves to the latest month present in the data (Nov 2026). Central Kitchen / Staff Canteen have no Daily sales rows and are not ranked.

### Vendors and cash scenarios

- Outstanding = Purchase invoice total − Amount paid; grouped by Vendor ID and labelled with the vendor-master name (bill-name variants are handled by the join).
- Ageing uses Due date relative to the latest bank statement date (2026-11-30). As in the sheet formulas, a bill due exactly on the as-of date is not yet due; overdue buckets are 1–30, 31–60, 61–90, 90+.
- `vendor_cash_scenarios` precomputes horizons of 0, 7, 14, 30 days; `vendor_pay_all_scenario` covers all outstanding. Bank balance is the latest statement balance (30 Nov 2026). Scenarios assume no payments/receipts after that date other than the hypothetical outflow and do not count future receivables as cash.

### Catering, bank and cash reconciliation

- Catering ageing is computed from Due date and Balance because part-paid invoices can be past due even when status is not "Overdue".
- Cash is deposited every 2–3 days and some narrations name only the cashier, so POS cash and monthly bank cash deposits do not match exactly.

### Relative dates

Static data: sale dates 1 Sep–30 Nov 2026; latest month label `Nov-2026`; latest bank/as-of date `2026-11-30`. "Last month" maps to the latest month in the data; "this week" in a pay-vendors question maps to `horizon_days = 7` (cutoff 2026-12-07).

## Curated views

| Area | Views |
|---|---|
| Sales | `sales_monthly_outlet_channel`, `sales_monthly_outlet` |
| Aggregator | `aggregator_settlements_enriched`, `aggregator_cash_due_monthly`, `aggregator_shortfall_settlements`, `bank_aggregator_deposits_monthly`, `aggregator_sales_cohort_monthly`, `aggregator_outlet_monthly`, `aggregator_monthly_summary` |
| Vendors | `vendor_open_invoices`, `vendor_ageing_by_vendor`, `vendor_payable_totals`, `vendor_cash_scenarios`, `vendor_pay_all_scenario` |
| Catering | `catering_open_invoices`, `catering_receivable_totals` |
| Bank / cash | `bank_daily_closing`, `bank_latest_balance`, `bank_monthly_summary`, `bank_monthly_categories`, `cash_reconciliation_monthly`, `bank_cash_deposits_monthly` |

Raw tables remain queryable for questions not covered by views (`daily_sales`, `aggregator_payouts`, `purchase_invoices`, `vendors`, `catering_invoices`, `bank_statement`, `petty_cash`, `cash_upi_variance`, `outlets`, `bank_accounts`; audit tables `summary_cells`, `source_formulas`). The model sees full column lists and view descriptions in its system prompt.

## How AI is used

- **LangGraph** owns the loop: `agent → tools → agent → finalize` with a conditional retry edge from `finalize → agent` for unverified amounts. Checkpointed state per chat gives follow-up memory ("What about September?", "Send that as a PDF").
- **LangChain** provides the chat model (`init_chat_model`, e.g. `LLM_MODEL=gpt-4o-mini`, `LLM_PROVIDER=openai`, `OPENAI_API_KEY` or `LLM_API_KEY`; Gemini via `LLM_PROVIDER=google_genai` with `langchain-google-genai`; Groq via `LLM_PROVIDER=groq` with `langchain-groq`; OpenRouter via `LLM_PROVIDER=openrouter` with `langchain-openrouter`) and `StructuredTool` definitions for `run_sql` and `export_last_result`, bound with `model.bind_tools(...)`. Other OpenAI-compatible endpoints can be selected with `LLM_PROVIDER=openai` plus `LLM_BASE_URL`. Other native providers need their own LangChain integration package installed (for example `langchain-anthropic`).
- The LLM decides which views to query, writes SQL, and explains results. It does not do the metric arithmetic; numbers are verified against tool output and rendered into the supporting table by deterministic code.
- **An LLM key is required** for the agent to answer questions. Without it, `/health` still reports the database as ready and `/ask` returns a configuration message. Tests use a scripted fake chat model, so they run offline.
- Voice notes use Cloudflare Workers AI if `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` are set, otherwise `OPENAI_API_KEY` (Whisper API), otherwise the optional local `faster-whisper` package (`STT_PROVIDER` can force `cloudflare`, `openai`, or `local`).

## Voice transcription (Cloudflare Workers AI)

Telegram voice notes are transcribed through Cloudflare's OpenAI-compatible Whisper model using the Workers AI REST API. It runs on Cloudflare's free plan (10,000 neurons/day, roughly 214 audio minutes/day on `@cf/openai/whisper-large-v3-turbo`) and adds no heavy packages to the Docker image.

```env
STT_PROVIDER=auto
CLOUDFLARE_ACCOUNT_ID=your-account-id
CLOUDFLARE_API_TOKEN=your-workers-ai-token
CLOUDFLARE_STT_MODEL=@cf/openai/whisper-large-v3-turbo
```

- Create the token at Cloudflare dashboard → **Workers AI** → **Use REST API** → **Create a Workers AI API Token** (the template grants the `Workers AI - Read` and `Workers AI - Edit` permissions).
- `STT_PROVIDER=auto` picks Cloudflare when both values are set, then OpenAI when `OPENAI_API_KEY` is set, then local `faster-whisper`.
- Errors are reported concisely (HTTP status plus Cloudflare's error message) and never include the token.
- `GET /health` reports `voice_provider` and `voice_configured`.

## Observability (LangSmith)

Tracing is optional and off by default. `Settings` reads LangSmith configuration from `.env`/environment, and `configure_tracing()` (called when the agent is built) exports canonical `LANGSMITH_*` variables so LangChain/LangGraph automatically trace each run — LLM calls, `run_sql` tool calls with SQL and results, finalize/verification, and retries.

```env
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_PROJECT=restaurant-finance-agent
# Optional for EU/self-hosted: LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
```

- Legacy `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` and `LANGCHAIN_ENDPOINT` aliases are also read.
- Tracing is enabled only when tracing is truthy **and** `LANGSMITH_API_KEY` is present; otherwise `LANGSMITH_TRACING` is forced to `false` so a dangling flag does not cause failed uploads.
- `LANGSMITH_API_KEY` is separate from `LLM_API_KEY`/`OPENAI_API_KEY`.
- `GET /health` reports `langsmith_enabled` and `langsmith_project`.
- The LangSmith SDK is a dependency of `langchain-core` and is listed explicitly in `pyproject.toml`; tests run offline with tracing disabled.

## LLM providers

`init_chat_model` is used with `LLM_PROVIDER`. Recommended free-tier setups use the native LangChain integrations:

```env
# Google AI Studio / Gemini API free tier (native provider; supports tool calling)
LLM_MODEL=gemini-2.5-flash
LLM_PROVIDER=google_genai
LLM_API_KEY=your-google-ai-studio-key

# Groq free tier (native provider)
LLM_MODEL=openai/gpt-oss-120b
LLM_PROVIDER=groq
LLM_API_KEY=your-groq-key
```

- `langchain-google-genai` and `langchain-groq` are declared as optional extras in `pyproject.toml` and are installed in the Docker image with `uv sync --extra all-llm`.
- Use `LLM_PROVIDER=openai` only for OpenAI or generic OpenAI-compatible APIs, optionally with `LLM_BASE_URL` (or `OPENAI_BASE_URL`); `LLM_BASE_URL` is ignored for other providers.
- Gemini's OpenAI-compatible endpoint is not recommended for this tool-calling agent: LangChain drops Gemini's `thought_signature` when replaying assistant tool calls, and Gemini then rejects the follow-up request with HTTP 400. The native `google_genai` provider preserves it.
- `LLM_API_KEY` (or `OPENAI_API_KEY` as fallback) supplies the key; it is independent of `LANGSMITH_API_KEY` and the Cloudflare voice credentials.
- Free-tier limits and data-use terms vary by provider and can change; check your provider dashboard before running the full eval suite.

## Local setup

```bash
# Install uv if not already installed: https://docs.astral.sh/uv/getting-started/installation/
uv sync --all-extras
```

Set `PYTHONPATH` to `src` (PowerShell: `$env:PYTHONPATH = "src"`; POSIX: `export PYTHONPATH=src`).

Set at least `LLM_MODEL` and one of `OPENAI_API_KEY` / `LLM_API_KEY`. You can copy `.env.example` to `.env` (loaded automatically from the repo root; real environment variables take precedence), or export the variables in your shell.

Ingest the workbook (default: `Restaurant chain dummy data Sep-Nov 2026.xlsx` in the repo root; override with `DATA_PATH`):

```bash
uv run python -m restaurant_agent.ingest
```

Ask questions locally:

```bash
uv run python -m restaurant_agent.cli "Which outlet did best last month?"
uv run python -m restaurant_agent.cli "Send that as a PDF" --chat-id demo
```

Run the API:

```bash
uv run uvicorn restaurant_agent.api:app --reload --port 8000
```

Endpoints: `GET /health` (database/row/view counts plus `llm_configured`, `telegram_configured`, `voice_provider`, `voice_configured`, `langsmith_enabled`, `langsmith_project`), `POST /ask` (returns `answer`, `sql`, `columns`, `rows`, `export_path`, `verification`), `GET /exports/{filename}` (download a generated PDF/Word file from `EXPORT_DIR`), `POST /telegram/webhook`.

Run tests (no API key needed):

```bash
uv run pytest -q
```

Run the live-LLM eval suite (needs an LLM key; optionally logs a LangSmith experiment):

```bash
uv run python -m restaurant_agent.evals
uv run python -m restaurant_agent.evals --filter zomato
uv run python -m restaurant_agent.evals --langsmith
uv run python -m restaurant_agent.evals --list
```

## Telegram deployment

Local polling (simplest for a demo):

```bash
# set TELEGRAM_BOT_TOKEN, LLM_MODEL, LLM_API_KEY; for voice notes set CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN
uv run python -m restaurant_agent.telegram_adapter
```

Hosted webhook:

1. Deploy the Docker image (or `uvicorn restaurant_agent.api:app`) behind HTTPS.
2. Set `TELEGRAM_BOT_TOKEN`, `LLM_MODEL`, `LLM_PROVIDER`, `LLM_API_KEY`/`OPENAI_API_KEY`, optional `LLM_BASE_URL` for OpenAI-compatible providers, voice vars (`CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`) if using voice notes, and optionally `TELEGRAM_WEBHOOK_SECRET`.
3. Point Telegram at `https://YOUR_HOST/telegram/webhook`. If using a webhook secret, pass the same value as Telegram's `secret_token` when registering the webhook.

### Render deployment

The public instance is a Docker web service on Render's free plan, auto-deployed from `main`:

- **URL:** https://restaurant-finance-agent.onrender.com
- **Health check:** `GET /health`
- **Telegram webhook:** `https://restaurant-finance-agent.onrender.com/telegram/webhook`
- **Build:** the `Dockerfile` runs `uv sync --locked --no-install-project --no-dev --extra all-llm`, then starts `uvicorn restaurant_agent.api:app` on `$PORT`.

Free-plan caveats:

- The service spins down after 15 minutes without traffic. The next request wakes it, but startup also rebuilds the DuckDB database from the workbook (~80 seconds on the free instance), so the first response can take a few minutes.
- The filesystem is ephemeral: the DuckDB database is rebuilt on each start, and generated PDF/Word exports are lost on restart or redeploy.
- The Telegram webhook does not need re-registration on ordinary redeploys; it only changes if the public host changes.

Voice notes are transcribed and answered. PSTN-style phone calls are not implemented; spoken questions are supported via voice notes.

## Recording script

1. Ask the Zomato October payout-vs-sales question; show cash-due and sales-cohort figures.
2. Follow up with the per-outlet biggest-gap comparison.
3. Ask for overdue vendors and the "pay this week" cash impact.
4. Send one question as a Telegram voice note (e.g. best outlet last month).
5. Ask "Send that as a PDF" and open the generated file.

## Limitations

- Static dummy data only (Sep–Nov 2026); no live POS, bank, aggregator or accounting connections.
- Read-only agent: it does not make payments, edit invoices or contact vendors/aggregators.
- Relative dates are anchored to the latest data in the workbook.
- Month-straddling settlement allocations for lump-sum ads/penalties are estimates by Net-sales share and are labelled as allocated.
- Messy-input clean-up (outlet/vendor aliases, bill-name variants, mixed dates, Total rows) happens at ingestion; raw Excel quirks are not re-interpreted at query time.
- Live answers require an LLM API key; only the deterministic tests and SQL layer run without one.
- No WhatsApp adapter; Telegram was chosen for a frictionless public bot link. The same LangGraph agent can be reused behind another channel adapter.

## Project structure

```text
src/restaurant_agent/
  config.py          environment/settings and workbook discovery
  excel_reader.py    XLSX values/formulas, dates, money and ID parsing
  ingest.py          DuckDB schema, loading and quality checks
  views.py           curated view SQL, descriptions and schema text for the prompt
  sql.py             guarded read-only SQL runner and dataset context
  prompts.py         system prompt (tool rules, metric definitions, answer rules)
  tools.py           LangChain StructuredTools: run_sql, export_last_result
  graph.py           LangGraph tool loop, checkpointer, numeric verifier
  speech.py          Cloudflare Workers AI / OpenAI Whisper / faster-whisper transcription
  exports.py         PDF and Word generation
  telegram_adapter.py Telegram polling handlers
  api.py             FastAPI /ask, /health, /exports/{filename} and Telegram webhook
  limits.py          in-memory per-chat rate limiter
  evals.py           live-LLM rubric eval suite (CLI + optional LangSmith experiment)
  cli.py             local one-shot/interactive CLI
tests/test_agent.py  golden view tests, SQL guard/timeout tests, scripted-model agent tests,
                     API/Telegram guardrail tests, eval rubric tests, export tests
```
