# Namma Oota Kitchens Finance Agent

A LangGraph agent that answers restaurant finance questions from the dummy Sep–Nov 2026 workbook over Telegram (text or voice note), a small FastAPI API, or a local CLI. It can also return the answer as a PDF or Word document.

The LLM/LangChain layer handles language, intent and conversation state only. Every financial figure is produced by deterministic Python/DuckDB tools and then formatted from the tool result.

## Demo questions

Try:

- “How much did Zomato pay us in October, and does it match our sales?”
- “Compare Zomato payouts to sales for each outlet in October. Which gap is biggest?”
- “Which vendors haven't we paid, and how much do we owe them?”
- “Which vendors are overdue, and what happens to cash if we pay them all this week?”
- “Which outlet did best last month?”
- Follow-ups such as “What about September?” or “Send that as a PDF.”

## Architecture

```text
Telegram text/voice ─┐
FastAPI /ask ────────┼─> LangGraph agent ─> structured intent ─> deterministic DuckDB tools ─> verifier ─> formatter ─> chat reply / PDF / Word
Local CLI ───────────┘        ▲
                              └─ checkpointed conversation state (follow-ups)
Workbook (.xlsx) ─> openpyxl ingestion (cached values + formula audit) ─> DuckDB tables/views ─┘
```

### Tech stack

- **Backend:** Python 3.11+, FastAPI, Pydantic v2, Uvicorn
- **Agent:** LangGraph state graph with SQLite checkpointing; LangChain structured outputs and `StructuredTool`s
- **Channel:** Telegram Bot API (`python-telegram-bot`) — polling locally or webhook when hosted
- **Data:** `openpyxl` ingestion into DuckDB; `Decimal` money handling
- **Voice:** OpenAI Whisper API (`whisper-1`) if `OPENAI_API_KEY` is set, otherwise local `faster-whisper` if installed
- **Exports:** ReportLab (PDF), python-docx (Word)
- **Tests:** pytest golden reconciliation tests

## How the numbers are checked

Ingestion preserves the workbook’s cached values, stores formula text in a `source_formulas` audit table, and keeps the source Excel row on every record. Derived sheet values are not trusted at query time; metrics are recomputed from the underlying transaction sheets.

Automated checks in `restaurant_agent.ingest.quality_checks` currently verify:

- Daily sales arithmetic errors: **0**
- Aggregator settlement ↔ Daily sales tie mismatches: **0 of 208**  
  (orders, Net order value, commission, GST on commission and penalties by outlet/channel/period)
- Vendor payables snapshot mismatches: **0 of 50 vendors**, excluding the sheet’s Total row
- Bank balance sequence errors: **0**
- All 190 received aggregator payouts match bank deposits by date and amount
- All 720 card settlements equal 98.2% of prior-day POS Card sales; all 720 UPI settlements equal prior-day POS/app-report UPI

Headline golden values used in tests include:

- Best outlet, Nov 2026 by net sales: **Koramangala — ₹24,01,319**
- Zomato October cash received (Payout date basis): **₹23,00,066.65**; expected due that month **₹24,20,192.77**
- Zomato October sales net: **₹28,83,611**
- Vendor outstanding at 30 Nov 2026: **₹42,11,215.50**; overdue **₹18,60,082.70**
- Bank closing balance 30 Nov 2026: **₹1,91,65,031.95**

Run:

```bash
pytest -q
```

## Metric definitions and assumptions

### Agent payouts vs sales

Two bases are shown because weekly settlements straddle months:

1. **Cash-due view:** settlements whose `Payout date` falls in the month. This answers “what cash was due/received in October?”
2. **Sales-cohort view:** Daily sales dated in the month. Overlapping settlements are allocated by daily Net-sales share inside the settlement period. This answers “what payout belongs to October sales?”

Other rules:

- Settlement `Net order value` ties to Daily sales **Net sales**, not Total billed. Expected payout therefore excludes the 5% GST-on-sales difference.
- Ads/promotions and TDS exist only on settlement statements, so they are allocated to straddling sales periods by Net-sales share.
- Shortfall is recomputed as `Payout expected − Amount received`. The sheet `Difference` column is blank for “Not received” and “Pending” rows and must not be summed blindly.

For Oct 2026 Zomato, the cash-due shortfall is ₹1,20,126.12. The largest outlet gap depends on basis: Whitefield on the cash-due basis; Malleshwaram on the allocated October-sales basis. The answer states the basis for each figure.

### Best outlet

“Best” defaults to **Net sales** (Gross − Discounts − Loyalty redeemed) across all channels. “Last month” is resolved to the latest complete month present in the data if no later data exists; for a December 2026 ask that is Nov 2026. Central Kitchen has no sales rows and is excluded from the outlet ranking.

### Vendors and cash scenarios

- Outstanding = Purchase invoice total − Amount paid.
- Rows are grouped by Vendor ID; bill-name variants are handled by joining to the vendor master.
- Ageing is computed from Due date. As in the sheet formulas, a bill due exactly on the as-of date is “not yet due”.
- Cash scenarios use the latest bank balance on or before the as-of date (30 Nov 2026 by default). They assume no payments/receipts after that date other than the hypothetical outflow, and do not count future receivables as cash until collected.

### Catering and cash reconciliation

- Catering ageing is computed from Due date and Balance, because some part-paid invoices are past due even though their sheet status is not “Overdue”.
- Cash questions reconcile POS cash/UPI, petty-cash withdrawals before deposit, Cash-UPI variance remarks and bank cash deposits. Exact same-day matching is not expected because deposits lag by 2–3 days and some bank narrations name only the cashier.

## How AI is used

- **LangGraph** owns the workflow: parse intent → execute tool → verify → compose → optional export, with checkpointed state per chat for follow-ups.
- **LangChain** provides structured intent extraction (when an LLM key/model is configured) and registers the financial functions as `StructuredTool`s.
- If no LLM is configured, a deterministic rule-based intent parser is used, so the agent still runs locally and in tests.
- The model never calculates amounts and is not asked to write free-form SQL against raw tables. Final figures are rendered by deterministic formatting code from tool JSON.

Optional LangSmith tracing can be enabled by the user’s environment; it is not required.

## Local setup

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# POSIX: source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt   # optional: pytest + faster-whisper
```

Set `PYTHONPATH` to `src` (PowerShell: `$env:PYTHONPATH = "src"`; POSIX: `export PYTHONPATH=src`).

Ingest the workbook (default: `Restaurant chain dummy data Sep-Nov 2026.xlsx` in the repo root; override with `DATA_PATH`):

```bash
python -m restaurant_agent.ingest
```

Ask questions locally:

```bash
python -m restaurant_agent.cli "Which outlet did best last month?"
python -m restaurant_agent.cli "Send that as a PDF" --chat-id demo
```

Run the API:

```bash
uvicorn restaurant_agent.api:app --reload --port 8000
```

Endpoints: `GET /health`, `POST /ask`, `POST /telegram/webhook`.

Run tests:

```bash
pytest -q
```

## Telegram deployment

Local polling (simplest for a demo):

```bash
# set TELEGRAM_BOT_TOKEN (and optionally OPENAI_API_KEY for Whisper API)
python -m restaurant_agent.telegram_adapter
```

Hosted webhook:

1. Deploy the Docker image (or `uvicorn restaurant_agent.api:app`) behind HTTPS.
2. Set `TELEGRAM_BOT_TOKEN`, `LLM_MODEL`, `LLM_API_KEY`/`OPENAI_API_KEY`, and optionally `TELEGRAM_WEBHOOK_SECRET`.
3. Point Telegram at `https://YOUR_HOST/telegram/webhook`. If using a webhook secret, pass the same value as Telegram’s `secret_token` when registering the webhook.

Voice notes are transcribed and answered. PSTN-style phone calls are not implemented; spoken questions are supported via voice notes.

## Recording script

1. Ask the Zomato October payout-vs-sales question; show cash-due and sales-cohort figures.
2. Follow up with the per-outlet biggest-gap comparison.
3. Ask for overdue vendors and the “pay this week” cash impact.
4. Send one question as a Telegram voice note (e.g. best outlet last month).
5. Ask “Send that as a PDF” and open the generated file.

## Limitations

- Static dummy data only (Sep–Nov 2026); no live POS, bank, aggregator or accounting connections.
- Read-only agent: it does not make payments, edit invoices or contact vendors/aggregators.
- Relative dates are anchored to the latest data available in the workbook.
- Month-straddling settlement allocations for lump-sum ads/penalties are estimates by Net-sales share and are labelled as allocated.
- No WhatsApp adapter is included; Telegram was chosen for a frictionless public bot link. The same LangGraph agent can be reused behind another channel adapter.

## Project structure

```text
src/restaurant_agent/
  config.py          environment/settings and workbook discovery
  excel_reader.py    XLSX values/formulas, dates, money and ID parsing
  ingest.py          DuckDB schema, loading, views and quality checks
  tools.py           deterministic finance metric tools + LangChain StructuredTools
  intents.py         structured intent schema, LLM extraction and rule fallback
  graph.py           LangGraph workflow and checkpointed follow-up state
  speech.py          Whisper API / faster-whisper transcription
  exports.py         PDF and Word generation
  telegram_adapter.py Telegram polling handlers
  api.py             FastAPI /ask, /health and Telegram webhook
  cli.py             local interactive/one-shot CLI
tests/test_agent.py  golden reconciliation, follow-up and export tests
```
