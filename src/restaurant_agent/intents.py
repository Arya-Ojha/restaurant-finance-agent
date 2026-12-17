from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from .config import Settings
from .excel_reader import MONTH_ABBR, normalize_key
from .tools import month_label_from_yyyymm

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "sept": 9, "october": 10,
    "november": 11, "december": 12,
}
OUTLET_ALIASES = {
    "indira nagar": "Indiranagar",
    "indiranagar": "Indiranagar",
    "mallaswaram": "Malleshwaram",
    "malleshwaram": "Malleshwaram",
    "kormangala": "Koramangala",
    "koramangala": "Koramangala",
    "hsr": "HSR Layout",
}


class Intent(BaseModel):
    action: str = "unknown"
    aggregator: str | None = None
    month_label: str | None = None
    outlet_name: str | None = None
    channel: str | None = None
    vendor_id: str | None = None
    asof_date: str | None = None
    horizon_days: int = 7
    include_all: bool = False
    overdue_only: bool = False
    export_format: str | None = None
    basis: str | None = None
    compare_outlets: bool = False


def _context_value(context: dict[str, Any] | None, key: str, default: Any = None) -> Any:
    return (context or {}).get(key, default)


def _find_month(text: str, context: dict[str, Any] | None) -> str | None:
    match = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", text)
    if match:
        return month_label_from_yyyymm(match.group(0))
    latest_label = _context_value(context, "latest_month_label")
    latest_year = 2026
    if latest_label and "-" in str(latest_label):
        try:
            latest_year = int(str(latest_label).split("-")[-1])
        except ValueError:
            pass
    if "last month" in text or "previous month" in text:
        return str(latest_label) if latest_label else None
    if "this month" in text:
        return str(latest_label) if latest_label else None
    month_pattern = "|".join(sorted(MONTHS, key=len, reverse=True))
    match = re.search(rf"\b({month_pattern})(?:\s+(20\d{{2}}))?\b", text)
    if match:
        month = MONTHS[match.group(1)]
        year = int(match.group(2)) if match.group(2) else latest_year
        return f"{MONTH_ABBR[month - 1]}-{year}"
    return None


def _find_outlet(text: str, context: dict[str, Any] | None) -> str | None:
    code_match = re.search(r"\bblr0?[1-8]\b", text, flags=re.IGNORECASE)
    if code_match:
        code = code_match.group(0).upper()
        if len(code) == 4:
            code = code[:3] + "0" + code[3:]
        return {"BLR01": "Koramangala", "BLR02": "Indiranagar", "BLR03": "HSR Layout", "BLR04": "Whitefield", "BLR05": "Jayanagar", "BLR06": "JP Nagar", "BLR07": "Malleshwaram", "BLR08": "Electronic City"}.get(code)
    normalized = normalize_key(text)
    outlets = _context_value(context, "outlets", []) or []
    for alias, canonical in sorted(OUTLET_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", normalized):
            return canonical
    for outlet in outlets:
        if normalize_key(outlet) in normalized:
            return str(outlet)
    return None


def _find_aggregator(text: str) -> str | None:
    lower = text.lower()
    if "zomato" in lower:
        return "Zomato"
    if "swiggy" in lower:
        return "Swiggy"
    return None


def _find_channel(text: str) -> str | None:
    lower = text.lower()
    if "dine" in lower:
        return "Dine-in"
    if "takeaway" in lower or "take away" in lower:
        return "Takeaway"
    if "catering" in lower:
        return "Catering"
    return None


def _find_export_format(text: str) -> str | None:
    lower = text.lower()
    if re.search(r"\bpdf\b", lower):
        return "pdf"
    if re.search(r"\b(word|docx)\b", lower):
        return "word"
    return None


def _default_asof(context: dict[str, Any] | None) -> str | None:
    for key in ("latest_bank_date", "max_sale_date"):
        value = _context_value(context, key)
        if value:
            return str(value)[:10]
    return "2026-11-30"


def parse_intent_rule(
    text: str,
    last_intent: dict[str, Any] | Intent | None = None,
    context: dict[str, Any] | None = None,
) -> Intent:
    raw = text or ""
    lower = raw.lower()
    month_label = _find_month(lower, context)
    outlet_name = _find_outlet(raw, context)
    aggregator = _find_aggregator(raw)
    channel = _find_channel(raw)
    export_format = _find_export_format(raw)
    asof_date = _default_asof(context)

    intent = Intent(
        month_label=month_label,
        outlet_name=outlet_name,
        aggregator=aggregator,
        channel=channel,
        export_format=export_format,
        asof_date=asof_date,
    )

    stripped = lower.strip(" .!?")
    if stripped in {"hi", "hello", "hey", "namaste"}:
        intent.action = "greeting"
        return intent
    if "help" in lower or stripped in {"menu", "options"}:
        intent.action = "help"
        return intent

    financial_keywords = (
        "sale", "sales", "payout", "paid", "pay", "vendor", "owe", "outstanding", "overdue",
        "outlet", "best", "bank", "cash", "catering", "receivable", "zomato", "swiggy",
    )
    if export_format and not any(word in lower for word in financial_keywords):
        intent.action = "export"
        return merge_followup(intent, last_intent, raw, context)

    vendor_words = any(word in lower for word in ("vendor", "vendors", "supplier", "suppliers"))
    pay_words = any(word in lower for word in ("pay ", "paid", "payable", "payables", "payment"))
    if "pay" in lower and ("this week" in lower or "what happens" in lower or "pay them" in lower or "pay all" in lower):
        intent.action = "pay_vendors_scenario"
        intent.horizon_days = 7
        intent.include_all = "all outstanding" in lower or "pay everything" in lower or "pay all vendors" in lower
        intent.overdue_only = "overdue" in lower
        return intent
    if vendor_words or "owe" in lower or "outstanding" in lower or "payables" in lower or "haven't we paid" in lower or "havent we paid" in lower or "not paid" in lower:
        intent.action = "vendor_aging"
        intent.overdue_only = "overdue" in lower
        return intent
    if pay_words and ("which" in lower or "who" in lower):
        intent.action = "vendor_aging"
        intent.overdue_only = "overdue" in lower
        return intent

    if aggregator and any(word in lower for word in ("paid", "pay", "payout", "match", "sales", "received", "compare", "gap", "short")):
        intent.action = "aggregator_payout_vs_sales"
        intent.compare_outlets = any(word in lower for word in ("compare", "each outlet", "every outlet", "gap", "biggest", "which outlet"))
        intent.month_label = intent.month_label or _context_value(context, "latest_month_label")
        return intent

    if any(word in lower for word in ("petty cash", "cash-upi", "cash upi", "cashier", "variance", "shortage", "cash short")):
        intent.action = "cash_reconciliation"
        intent.month_label = intent.month_label or _context_value(context, "latest_month_label")
        return intent

    if "catering" in lower or "receivable" in lower or "clients owe" in lower or "client payments" in lower:
        intent.action = "catering_receivables"
        return intent

    if "bank balance" in lower or "cash in bank" in lower or "cash position" in lower or "how much cash" in lower:
        intent.action = "bank_summary"
        return intent

    if outlet_name and any(word in lower for word in ("best", "top", "largest", "highest", "did best", "perform")):
        intent.action = "best_outlet"
        intent.month_label = intent.month_label or _context_value(context, "latest_month_label")
        return intent
    if "best outlet" in lower or "which outlet did best" in lower or "top outlet" in lower or "largest outlet" in lower:
        intent.action = "best_outlet"
        intent.month_label = intent.month_label or _context_value(context, "latest_month_label")
        return intent

    if aggregator:
        intent.channel = aggregator
    if any(word in lower for word in ("sales", "channel", "outlet")) or intent.month_label or intent.outlet_name or intent.channel:
        intent.action = "sales_summary"
        if not intent.month_label and not intent.outlet_name and not intent.channel:
            intent.month_label = _context_value(context, "latest_month_label")
        return intent

    return merge_followup(intent, last_intent, raw, context)


def merge_followup(
    intent: Intent,
    last_intent: dict[str, Any] | Intent | None,
    raw_text: str,
    context: dict[str, Any] | None = None,
) -> Intent:
    if not last_intent:
        return intent
    last = Intent.model_validate(last_intent) if isinstance(last_intent, dict) else last_intent
    lower = raw_text.lower()
    short = len(raw_text.split()) <= 9
    followup_starts = lower.startswith(("what about", "how about", "which", "only", "show", "send", "yes", "and "))
    if intent.action not in ("unknown", "export") and not short and not followup_starts:
        return intent

    merged = last.model_copy(deep=True)
    if intent.action not in ("unknown", "export"):
        merged.action = intent.action
    elif intent.action == "export":
        merged.action = "export"
    for field in ("aggregator", "month_label", "outlet_name", "channel", "vendor_id", "asof_date", "export_format", "basis"):
        value = getattr(intent, field)
        if value:
            setattr(merged, field, value)
    if intent.export_format:
        merged.export_format = intent.export_format
    if intent.compare_outlets:
        merged.compare_outlets = True
    if "gap" in lower or "biggest" in lower:
        if merged.action == "aggregator_payout_vs_sales":
            merged.compare_outlets = True
    if "overdue" in lower and merged.action in ("vendor_aging", "pay_vendors_scenario"):
        merged.overdue_only = True
    if "all outstanding" in lower and merged.action == "pay_vendors_scenario":
        merged.include_all = True
    return merged


def parse_intent(
    text: str,
    last_intent: dict[str, Any] | Intent | None = None,
    context: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> Intent:
    if settings and settings.llm_configured:
        try:
            from langchain.chat_models import init_chat_model
            from langchain_core.messages import HumanMessage, SystemMessage

            last_text = ""
            if last_intent:
                last = Intent.model_validate(last_intent) if isinstance(last_intent, dict) else last_intent
                last_text = last.model_dump_json()
            model = init_chat_model(
                model=settings.llm_model,
                model_provider=settings.llm_provider,
                api_key=settings.effective_llm_key,
                temperature=0,
            )
            structured_model = model.with_structured_output(Intent)
            prompt = (
                "Extract a finance question intent. Use only fields supported by the schema. "
                "Resolve follow-ups against last_intent. Data latest_month_label is the latest complete month in the dataset; "
                "asof_date should default to latest_bank_date unless the user gives another date. "
                f"Context: {context or {}}. Last intent: {last_text or 'none'}. Question: {text}"
            )
            result = structured_model.invoke([SystemMessage(content="You extract structured intents for a restaurant finance agent."), HumanMessage(content=prompt)])
            parsed = Intent.model_validate(result)
            return merge_followup(parsed, last_intent, text, context)
        except Exception:
            return parse_intent_rule(text, last_intent, context)
    return parse_intent_rule(text, last_intent, context)
