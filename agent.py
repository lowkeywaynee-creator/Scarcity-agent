import json
import os
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

import feedparser
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

# --- Free-Tier Config & Quotas ---
MODEL = "gemini-3.5-flash-lite"
MAX_NEW_SIGNALS_PER_RUN = 4  # Keeps you comfortably inside free RPM/RPD limits
DATA_DIR = Path("data")
CATALOGUE_FILE = DATA_DIR / "catalogue.json"
AUDIT_FILE = DATA_DIR / "audit_log.jsonl"
SEEN_FILE = DATA_DIR / "seen_urls.json"

RSS_FEEDS = [
    "https://techcrunch.com/feed/",
    "https://news.ycombinator.com/rss",
    "https://yourstory.com/feed",
]

WEIGHTS = {
    "compounding_pricing": 20.0,
    "scarcity_whitespace": 15.0,
    "ai_execution_moat": 15.0,
    "india_arbitrage": 15.0,
    "urgency_frugal_fit": 15.0,
    "shock_resilience": 10.0,
    "founder_accessibility": 10.0,
}

# --- Structured Output Schema (All Gates + Sub-Scores in 1 Call) ---
class EvaluatedCandidate(BaseModel):
    is_relevant: bool = Field(description="True only if this signals a real bottleneck, startup failure/arbitrage, scarce skill, or urgent frugal problem.")
    title: str
    leaderboard: Literal["A_VENTURE", "B_SKILL", "C_FRUGAL_FRONTIER"]
    core_mechanism: str
    demand_horizon: Literal["CURRENT", "IMPENDING_LATENT"]
    bottleneck_type: Literal["TRUE_SUPPLY", "LOW_PAY_BAD_UX_CHURN"]
    gap_type: Literal["MONETISABLE", "FRUGAL_PUBLIC_GOOD"]
    foreign_failure_mode: Literal["PRODUCT_MARKET_FIT", "GTM_UNIT_ECONOMICS", "NOT_APPLICABLE"]
    start_now_wedge: str = ""
    scale_engine: str = ""
    single_biggest_threat: str = ""
    delivery_subsidy_model: str = ""
    gate_a_verdict: Literal["PASS", "CONDITIONAL", "FAIL"]
    gate_a_note: str
    gate_b_note: str
    gate_c_note: str
    has_non_digital_moat: bool
    compounding_pricing: float = Field(ge=0, le=10)
    scarcity_whitespace: float = Field(ge=0, le=10)
    ai_execution_moat: float = Field(ge=0, le=10)
    india_arbitrage: float = Field(ge=0, le=10)
    urgency_frugal_fit: float = Field(ge=0, le=10)
    shock_resilience: float = Field(ge=0, le=10)
    founder_accessibility: float = Field(ge=0, le=10)

SYSTEM_PROMPT = """You are an adversarial, skeptical market-intelligence analyst.
Evaluate the news/signal item against:
- Gate A (Failure-Mode Autopsy): Did a foreign model fail due to physics/psychology (PRODUCT_MARKET_FIT) or expensive labour/low density/timing (GTM_UNIT_ECONOMICS)?
- Gate B (Cost-to-Serve): Separate monetisable gaps from frugal public-good gaps (tag delivery_subsidy_model if frugal).
- Gate C (5-10 Year Stress Test): Inflation pricing power, near-free AI commoditisation (does it have a non-digital moat like trust, physical network, regulation, or field data?), and downturn/climate resilience.
Reject pure AI wrappers, fluff PR, or funding announcements without a structural bottleneck (set is_relevant=false)."""

def load_json(path: Path, default):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return default

def save_json(path: Path, data):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

def append_audit(record: dict):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def compute_score(cand: EvaluatedCandidate) -> float:
    scores = {k: getattr(cand, k) for k in WEIGHTS}
    # Guardrail 1: Reverse survivorship bias
    if cand.foreign_failure_mode == "PRODUCT_MARKET_FIT" and cand.gate_a_verdict == "FAIL":
        scores["india_arbitrage"] = min(scores["india_arbitrage"], 2.0)
    # Guardrail 2: Cheap-AI commoditisation penalty
    if not cand.has_non_digital_moat:
        scores["ai_execution_moat"] = min(scores["ai_execution_moat"], 3.0)
    total = sum((scores[k] / 10.0) * w for k, w in WEIGHTS.items())
    return round(total, 2)

def find_duplicate(catalogue: list[dict], mechanism: str, threshold: float = 0.78):
    for item in catalogue:
        ratio = SequenceMatcher(None, item["core_mechanism"].lower(), mechanism.lower()).ratio()
        if ratio >= threshold:
            return item
    return None

def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY secret")

    client = genai.Client(api_key=api_key)
    catalogue = load_json(CATALOGUE_FILE, [])
    seen_urls = set(load_json(SEEN_FILE, []))
    processed = 0

    for feed_url in RSS_FEEDS:
        if processed >= MAX_NEW_SIGNALS_PER_RUN:
            break
        feed = feedparser.parse(feed_url)
        for entry in feed.entries[:10]:
            if processed >= MAX_NEW_SIGNALS_PER_RUN:
                break
            url = entry.get("link", "")
            if not url or url in seen_urls:
                continue

            seen_urls.add(url)
            processed += 1
            title = entry.get("title", "")
            summary = entry.get("summary", "")[:600]

            try:
                resp = client.models.generate_content(
                    model=MODEL,
                    contents=f"Title: {title}\nURL: {url}\nSummary: {summary}",
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        response_mime_type="application/json",
                        response_schema=EvaluatedCandidate,
                        temperature=0.2,
                    ),
                )
                cand = EvaluatedCandidate.model_validate_json(resp.text)
            except Exception as e:
                print(f"Skipping {url} due to error: {e}")
                continue

            if not cand.is_relevant:
                print(f"Filtered out (not relevant): {title}")
                continue

            score = compute_score(cand)
            leaderboard = "C_FRUGAL_FRONTIER" if cand.gap_type == "FRUGAL_PUBLIC_GOOD" else cand.leaderboard
            now = datetime.now(timezone.utc).isoformat()

            existing = find_duplicate(catalogue, cand.core_mechanism)
            if existing:
                old_score = existing["total_score"]
                existing["total_score"] = round((old_score + score) / 2, 2)
                existing["evidence_urls"] = list(set(existing["evidence_urls"] + [url]))
                existing["updated_at"] = now
                event = "SCORE_UPDATE"
                new_score = existing["total_score"]
            else:
                old_score = None
                new_score = score
                record = cand.model_dump()
                record["leaderboard"] = leaderboard
                record["total_score"] = new_score
                record["evidence_urls"] = [url]
                record["updated_at"] = now
                catalogue.append(record)
                event = "NEW_ENTRY"

            append_audit({
                "timestamp": now,
                "event": event,
                "title": cand.title,
                "leaderboard": leaderboard,
                "old_score": old_score,
                "new_score": new_score,
                "source_url": url,
            })
            time.sleep(2)  # Gentle pacing for free-tier RPM

    catalogue.sort(key=lambda x: x["total_score"], reverse=True)
    save_json(CATALOGUE_FILE, catalogue)
    save_json(SEEN_FILE, sorted(seen_urls)[-1000:])
    print(f"Done. Processed {processed} signals. Catalogue size: {len(catalogue)}")

if __name__ == "__main__":
    main()
