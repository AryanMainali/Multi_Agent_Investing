"""Stage 2 [Research (AI)]: Qualitative news, event-flagging, calendar & fundamental synthesizer.

Fetches real company metadata, corporate calendar dates (upcoming earnings & ex-dividend),
and recent news headlines from Yahoo Finance (plus optional read-only Alpaca News when
ALPACA_API_KEY / ALPACA_SECRET_KEY are set in .env).
Flags structured market-moving events with low/medium/high severity and tracks days until
next earnings/ex-dividend so [4. Risk Gate] can block entries ahead of binary earnings gaps.
"""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import re
import pandas as pd
import requests
import yfinance as yf
from core.config import load_env, load_settings
from core.llm import LLMConfig, call_structured_tool, generate_text, parse_json_object
from core.universe import get_known_sector

EVENT_KINDS = (
    'earnings',
    'guidance',
    'legal',
    'regulatory',
    'analyst_rating',
    'merger',
    'management',
    'product',
    'macro',
    'other',
)

POSITIVE_WORDS = {
    'beat', 'beats', 'surge', 'surges', 'rally', 'upgrade', 'upgraded', 'growth',
    'record', 'strong', 'bullish', 'outperform', 'profit', 'gain', 'gains', 'launch',
    'partnership', 'demand', 'buyback', 'dividend', 'optimism', 'breakthrough',
}
NEGATIVE_WORDS = {
    'miss', 'misses', 'drop', 'drops', 'plunge', 'downgrade', 'downgraded', 'lawsuit',
    'probe', 'investigation', 'weak', 'bearish', 'underperform', 'loss', 'cut', 'cuts',
    'layoff', 'layoffs', 'recall', 'tariff', 'warning', 'delay', 'slump', 'decline',
}

# Ordered rules: (regex_pattern, kind, severity, is_adverse)
HEADLINE_EVENT_RULES: list[tuple[str, str, str, bool]] = [
    (r'\b(lawsuit|sued|litigation|class[- ]action|subpoena|indictment|fraud)\b', 'legal', 'high', True),
    (r'\b(probe|sec investigation|doj investigation|antitrust probe|regulator[s]? open|fda reject\w*)\b', 'regulatory', 'high', True),
    (r'\b(recall|recalled|safety halt|data breach)\b', 'product', 'high', True),
    (r'\b(guidance cut|cuts guidance|lowers guidance|slashes guidance|profit warning|weak guidance)\b', 'guidance', 'high', True),
    (r'\b(earnings miss|missed estimates|misses estimates|revenue miss|wider loss)\b', 'earnings', 'high', True),
    (r'\b(raises guidance|lifts guidance|boosts outlook)\b', 'guidance', 'medium', False),
    (r'\b(earnings|quarterly results|eps|q[1-4] results)\b', 'earnings', 'medium', False),
    (r'\b(downgrade|downgraded|cuts price target|underperform)\b', 'analyst_rating', 'medium', True),
    (r'\b(upgrade|upgraded|raises price target|outperform)\b', 'analyst_rating', 'low', False),
    (r'\b(acquire|acquires|acquisition|merger|buyout|takeover)\b', 'merger', 'medium', False),
    (r'\b(ceo|cfo|resigns|steps down|executive)\b', 'management', 'medium', False),
    (r'\b(unveils|launch|launches|product line|breakthrough)\b', 'product', 'low', False),
    (r'\b(fed|interest rate|inflation|cpi|tariff|tariffs)\b', 'macro', 'low', False),
]

FLAG_TOOL_SCHEMA = {
    'name': 'record_flags',
    'description': 'Record structured market-relevant events found in recent headlines.',
    'input_schema': {
        'type': 'object',
        'properties': {
            'flags': {
                'type': 'array',
                'items': {
                    'type': 'object',
                    'properties': {
                        'kind': {'type': 'string', 'enum': list(EVENT_KINDS)},
                        'severity': {'type': 'string', 'enum': ['low', 'medium', 'high']},
                        'adverse': {'type': 'boolean', 'description': 'True if negative/risk event for longs'},
                        'summary': {'type': 'string', 'description': 'Plain words, 25 words max'},
                        'headline': {'type': 'string'},
                    },
                    'required': ['kind', 'severity', 'adverse', 'summary', 'headline'],
                },
            },
        },
        'required': ['flags'],
    },
}


def _coerce_to_date(val) -> date | None:
    """Safely convert date, datetime, Timestamp, ISO string, or epoch seconds into a date."""
    if val is None or val == '':
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, pd.Timestamp):
        return None if pd.isna(val) else val.date()
    if isinstance(val, (int, float)):
        if 100_000_000 < float(val) < 10_000_000_000:
            return datetime.fromtimestamp(float(val), tz=timezone.utc).date()
        return None
    if isinstance(val, str):
        try:
            return date.fromisoformat(val.strip()[:10])
        except ValueError:
            ts = pd.to_datetime(val, utc=True, errors='coerce')
            return None if pd.isna(ts) else ts.date()
    return None


def extract_calendar_events(
    raw_calendar: dict | pd.DataFrame | None,
    raw_info: dict | None,
    as_of_date: date | None = None,
) -> dict:
    """Normalize Yahoo Finance corporate calendar (upcoming earnings & ex-dividend dates)."""
    ref_date = as_of_date or datetime.now(timezone.utc).date()
    cal_dict: dict = {}
    if isinstance(raw_calendar, dict):
        cal_dict = raw_calendar
    elif isinstance(raw_calendar, pd.DataFrame) and not raw_calendar.empty:
        # Older yfinance versions occasionally returned a transposed DataFrame
        if 'Value' in raw_calendar.columns:
            cal_dict = raw_calendar['Value'].to_dict()
        elif len(raw_calendar.columns) >= 1:
            cal_dict = raw_calendar.iloc[:, 0].to_dict()

    info = raw_info if isinstance(raw_info, dict) else {}

    # 1. Extract candidate earnings date(s)
    raw_earn = cal_dict.get('Earnings Date')
    earn_candidates: list[date] = []
    if isinstance(raw_earn, (list, tuple, set)):
        for item in raw_earn:
            dt = _coerce_to_date(item)
            if dt is not None:
                earn_candidates.append(dt)
    else:
        dt = _coerce_to_date(raw_earn)
        if dt is not None:
            earn_candidates.append(dt)

    if not earn_candidates:
        for info_key in ('earningsTimestampStart', 'earningsTimestamp'):
            dt = _coerce_to_date(info.get(info_key))
            if dt is not None:
                earn_candidates.append(dt)

    earn_candidates = sorted(set(earn_candidates))
    upcoming_earn = [d for d in earn_candidates if d >= ref_date]
    next_earnings = upcoming_earn[0] if upcoming_earn else None
    earnings_window_end = upcoming_earn[-1] if len(upcoming_earn) > 1 else None
    days_to_earnings = (next_earnings - ref_date).days if next_earnings is not None else None

    # 2. Extract ex-dividend and dividend payment dates
    ex_div_dt = _coerce_to_date(cal_dict.get('Ex-Dividend Date')) or _coerce_to_date(info.get('exDividendDate'))
    if ex_div_dt is not None and ex_div_dt < ref_date:
        ex_div_dt = None
    days_to_ex_div = (ex_div_dt - ref_date).days if ex_div_dt is not None else None

    div_dt = _coerce_to_date(cal_dict.get('Dividend Date')) or _coerce_to_date(info.get('dividendDate'))
    if div_dt is not None and div_dt < ref_date:
        div_dt = None

    eps_avg = cal_dict.get('Earnings Average')
    rev_avg = cal_dict.get('Revenue Average')

    return {
        'as_of_date': str(ref_date),
        'next_earnings_date': str(next_earnings) if next_earnings else None,
        'earnings_window_end': str(earnings_window_end) if earnings_window_end else None,
        'days_to_earnings': int(days_to_earnings) if days_to_earnings is not None else None,
        'ex_dividend_date': str(ex_div_dt) if ex_div_dt else None,
        'days_to_ex_dividend': int(days_to_ex_div) if days_to_ex_div is not None else None,
        'dividend_date': str(div_dt) if div_dt else None,
        'eps_estimate_avg': round(float(eps_avg), 3) if isinstance(eps_avg, (int, float)) else None,
        'revenue_estimate_avg': int(rev_avg) if isinstance(rev_avg, (int, float)) else None,
    }


def classify_headline_events(symbol: str, headlines: list[dict]) -> list[dict]:
    """Deterministically flag material corporate/market events and severity from headlines."""
    clean_sym = symbol.strip().upper()
    flags: list[dict] = []
    seen_titles: set[str] = set()

    for item in headlines:
        title = str(item.get('title') or item.get('headline') or '').strip()
        summary = str(item.get('summary') or '').strip()
        if not title or title in seen_titles:
            continue
        blob = f"{title} {summary}".lower()
        for pattern, kind, severity, adverse in HEADLINE_EVENT_RULES:
            if re.search(pattern, blob):
                is_neg = adverse or any(
                    w in blob for w in ('miss', 'plunge', 'resigns', 'investigation', 'cut', 'warning', 'slump')
                )
                eff_severity = 'high' if (kind in ('guidance', 'earnings') and 'miss' in blob) else severity
                flags.append({
                    'symbol': clean_sym,
                    'kind': kind,
                    'severity': eff_severity,
                    'adverse': bool(is_neg),
                    'summary': title[:220],
                    'headline': title[:300],
                })
                seen_titles.add(title)
                break
    return flags


def _fetch_optional_alpaca_headlines(
    symbol: str,
    company_name: str | None = None,
    lookback_days: int = 3,
) -> list[dict]:
    """Read-only market news lookup if ALPACA_API_KEY & ALPACA_SECRET_KEY are set in .env."""
    env = load_env()
    if not env.alpaca_news_enabled:
        return []
    start_iso = (datetime.now(timezone.utc) - timedelta(days=max(1, int(lookback_days)))).strftime('%Y-%m-%dT%H:%M:%SZ')
    try:
        resp = requests.get(
            'https://data.alpaca.markets/v1beta1/news',
            headers={
                'APCA-API-KEY-ID': env.alpaca_key or '',
                'APCA-API-SECRET-KEY': env.alpaca_secret or '',
            },
            params={'symbols': symbol, 'start': start_iso, 'limit': 15},
            timeout=8.0,
        )
        resp.raise_for_status()
        news_items = resp.json().get('news', [])
        raw_formatted = []
        for n in news_items:
            title = str(n.get('headline') or '').strip()
            if title:
                tagged_syms = [str(s).upper() for s in (n.get('symbols') or []) if s]
                raw_formatted.append({
                    'content': {
                        'title': title,
                        'summary': str(n.get('summary') or '')[:240],
                        'pubDate': str(n.get('created_at') or ''),
                        'provider': {'displayName': str(n.get('source') or 'Alpaca News')},
                        'finance': {'stockTickers': [{'symbol': s} for s in tagged_syms]},
                    }
                })
        return _extract_headlines(raw_formatted, symbol=symbol, company_name=company_name, limit=6)
    except Exception:
        return []


_CORP_STOPWORDS = {
    'inc', 'corp', 'corporation', 'company', 'co', 'plc', 'ltd', 'limited',
    'holdings', 'holding', 'group', 'international', 'the', 'and', 'class',
    'common', 'stock', 'shares', 'new', 'trust', 'bancorp', 'financial',
}

_BRAND_ALIASES: dict[str, tuple[str, ...]] = {
    'GOOGL': ('google', 'alphabet', 'youtube', 'waymo'),
    'GOOG': ('google', 'alphabet', 'youtube', 'waymo'),
    'META': ('meta', 'facebook', 'instagram', 'whatsapp'),
    'CMCSA': ('comcast', 'xfinity', 'nbcuniversal', 'peacock'),
    'DIS': ('disney', 'espn', 'hulu', 'pixar'),
    'AMZN': ('amazon', 'aws'),
    'AAPL': ('apple', 'iphone', 'ipad', 'macbook'),
    'MSFT': ('microsoft', 'azure', 'xbox'),
    'BRK-B': ('berkshire', 'buffett'),
    'JPM': ('jpmorgan', 'jp morgan'),
    'BAC': ('bank of america', 'bofa'),
    'LLY': ('eli lilly', 'lilly', 'zepbound', 'mounjaro'),
}

_BROAD_ROUNDUP_PHRASES = (
    'stock market today',
    'dow jones futures',
    's&p 500 futures',
    'nasdaq futures',
    'stocks making the biggest moves',
    'top stocks to buy',
    'stocks to watch today',
)


def _company_search_terms(symbol: str, company_name: str | None) -> list[str]:
    terms: list[str] = []
    clean_sym = symbol.strip().upper()
    if clean_sym in _BRAND_ALIASES:
        terms.extend(_BRAND_ALIASES[clean_sym])

    if company_name:
        cleaned = re.sub(r'[,\.\(\)&/]+', ' ', str(company_name).lower())
        words = [w for w in cleaned.split() if len(w) >= 3 and w not in _CORP_STOPWORDS]
        if words:
            terms.append(words[0])
            if len(words) >= 2:
                terms.append(f'{words[0]} {words[1]}')
    return list(dict.fromkeys(terms))


def _mentions_stock_directly(text: str, symbol: str, terms: list[str]) -> bool:
    clean_sym = symbol.strip().upper()
    # Ticker match: case-sensitive word boundary for 1-2 char symbols (e.g. T, V, F, C) to avoid English stopwords;
    # case-insensitive word boundary for 3+ char symbols (e.g. CMCSA, AAPL, NVDA).
    if len(clean_sym) <= 2:
        if re.search(rf'(?:\$|\(|\b){re.escape(clean_sym)}(?:\)|\b)', text):
            return True
    else:
        if re.search(rf'\b{re.escape(clean_sym)}\b', text, flags=re.IGNORECASE):
            return True

    low = text.lower()
    for term in terms:
        if re.search(rf'\b{re.escape(term)}\b', low):
            return True
    return False


def _extract_headlines(
    raw_news: list | None,
    symbol: str = '',
    company_name: str | None = None,
    limit: int = 6,
) -> list[dict]:
    """Extract and filter headlines so only news directly relevant to `symbol` / `company_name` is kept."""
    clean_sym = symbol.strip().upper()
    terms = _company_search_terms(clean_sym, company_name) if clean_sym else []
    items = []
    seen_titles: set[str] = set()

    for entry in (raw_news or []):
        if not isinstance(entry, dict):
            continue
        has_structured_content = isinstance(entry.get('content'), dict)
        content = entry['content'] if has_structured_content else entry
        title = str(content.get('title') or entry.get('title') or '').strip()
        if not title or title.lower() in seen_titles:
            continue
        summary = str(content.get('summary') or content.get('description') or entry.get('summary') or '').strip()

        # Filter out tangential multi-ticker roundups & unrelated market articles when symbol context is provided
        if clean_sym:
            blob = f'{title} {summary}'
            direct_mention = _mentions_stock_directly(blob, clean_sym, terms)

            fin = content.get('finance') if isinstance(content.get('finance'), dict) else {}
            raw_tickers = fin.get('stockTickers') or entry.get('symbols') or []
            tagged_syms = []
            for t in raw_tickers:
                if isinstance(t, dict) and t.get('symbol'):
                    tagged_syms.append(str(t['symbol']).upper())
                elif isinstance(t, str):
                    tagged_syms.append(t.upper())

            focused_ticker_tag = bool(tagged_syms) and (clean_sym in tagged_syms) and (len(tagged_syms) <= 2)
            is_broad_roundup = any(p in blob.lower() for p in _BROAD_ROUNDUP_PHRASES)

            if has_structured_content or tagged_syms:
                # Real Yahoo Finance / Alpaca payloads: must either mention the company/ticker directly
                # or be tagged to at most 2 tickers including this stock (and not a generic market roundup).
                if is_broad_roundup and not _mentions_stock_directly(title, clean_sym, terms):
                    continue
                if not (direct_mention or focused_ticker_tag):
                    continue
            elif is_broad_roundup and not direct_mention:
                continue

        provider = content.get('provider')
        if isinstance(provider, dict):
            publisher = str(provider.get('displayName') or 'Yahoo Finance')
        else:
            publisher = str(entry.get('publisher') or 'Yahoo Finance')
        pub_date = str(content.get('pubDate') or entry.get('providerPublishTime') or '')

        seen_titles.add(title.lower())
        items.append({
            'title': title,
            'summary': summary[:240],
            'publisher': publisher,
            'published_at': pub_date,
        })
        if len(items) >= limit:
            break

    return items


_SENTENCE_SPLIT_RE = re.compile(
    r'(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bLtd)(?<!\bPlc)(?<!\bSt)(?<!\bMr)(?<!\bDr)(?<!\bMs)(?<!\bNo)\.\s+(?=[A-Z0-9])'
)


def _summarize_company_description(raw_summary: str | None, max_sentences: int = 2, max_chars: int = 320) -> str | None:
    """Condense Yahoo Finance's longBusinessSummary into a crisp 1–2 sentence company overview."""
    text = ' '.join(str(raw_summary or '').split()).strip()
    if not text:
        return None

    parts = _SENTENCE_SPLIT_RE.split(text)
    selected: list[str] = []
    total_len = 0
    for part in parts:
        sentence = part.strip()
        if not sentence:
            continue
        if not sentence.endswith(('.', '!', '?')):
            sentence += '.'
        if selected and (len(selected) >= max_sentences or total_len + len(sentence) + 1 > max_chars):
            break
        selected.append(sentence)
        total_len += len(sentence) + 1

    out = ' '.join(selected).strip() if selected else text
    if len(out) > max_chars:
        cut = out[:max_chars].rsplit(' ', 1)[0].rstrip(',;:')
        out = f'{cut}...'
    return out


def _extract_fundamentals(raw_info: dict | None) -> dict:
    info = raw_info if isinstance(raw_info, dict) else {}
    fields = {}
    for key in (
        'longName',
        'shortName',
        'sector',
        'industry',
        'marketCap',
        'trailingPE',
        'forwardPE',
        'beta',
        'fiftyTwoWeekHigh',
        'fiftyTwoWeekLow',
    ):
        val = info.get(key)
        if val is not None and val != '':
            fields[key] = val

    full_name = str(fields.get('longName') or fields.get('shortName') or '').strip()
    if full_name:
        fields['companyName'] = full_name

    short_desc = _summarize_company_description(info.get('longBusinessSummary'))
    if short_desc:
        fields['companySummary'] = short_desc

    return fields


def _deterministic_synthesis(
    ticker: str,
    market: dict,
    headlines: list[dict],
    fundamentals: dict,
    event_flags: list[dict],
    calendar: dict,
    risk_cfg: dict,
) -> dict:
    pos_hits = 0
    neg_hits = 0
    for h in headlines:
        blob = f"{h['title']} {h['summary']}".lower()
        tokens = {tok.strip('.,:;!?()[]{}"\'') for tok in blob.split()}
        pos_hits += len(tokens & POSITIVE_WORDS)
        neg_hits += len(tokens & NEGATIVE_WORDS)

    score = 0.0
    if pos_hits + neg_hits > 0:
        score += 0.6 * ((pos_hits - neg_hits) / (pos_hits + neg_hits))

    adverse_high = [f for f in event_flags if f.get('severity') == 'high' and f.get('adverse')]
    if adverse_high:
        score -= 0.45

    mom = float(market.get('momentum_20_pct', 0.0))
    if mom > 3.0:
        score += 0.25
    elif mom < -3.0:
        score -= 0.25

    trailing_pe = fundamentals.get('trailingPE')
    if isinstance(trailing_pe, (int, float)):
        if 0 < trailing_pe < 25:
            score += 0.10
        elif trailing_pe > 55:
            score -= 0.10

    score = max(-1.0, min(1.0, round(score, 2)))
    if score >= 0.20:
        sentiment = 'BULLISH'
    elif score <= -0.20:
        sentiment = 'BEARISH'
    else:
        sentiment = 'NEUTRAL'

    catalysts = []
    risks = []

    days_to_earn = calendar.get('days_to_earnings')
    next_earn = calendar.get('next_earnings_date')
    block_earn_days = int(risk_cfg.get('block_before_earnings_days', 3))
    warn_earn_days = int(risk_cfg.get('warn_before_earnings_days', 7))
    warn_ex_div_days = int(risk_cfg.get('warn_before_ex_dividend_days', 3))

    if days_to_earn is not None and 0 <= int(days_to_earn) <= block_earn_days:
        risks.append(
            f"Imminent quarterly earnings on {next_earn} ({days_to_earn} day(s) away) — severe binary gap risk."
        )
    elif days_to_earn is not None and block_earn_days < int(days_to_earn) <= warn_earn_days:
        risks.append(
            f"Upcoming quarterly earnings on {next_earn} ({days_to_earn} days away) — monitor overnight gap risk."
        )

    days_to_ex_div = calendar.get('days_to_ex_dividend')
    ex_div_date = calendar.get('ex_dividend_date')
    if days_to_ex_div is not None and 0 <= int(days_to_ex_div) <= warn_ex_div_days:
        risks.append(
            f"Ex-dividend date on {ex_div_date} ({days_to_ex_div} day(s) away) — open price adjusts down by dividend."
        )

    for af in adverse_high[:2]:
        risks.append(f"High-severity {af['kind']} flag: {af['summary']}")

    if mom > 0:
        catalysts.append(f"Positive 20-day price momentum ({mom:+.2f}%).")
    else:
        risks.append(f"Negative 20-day price momentum ({mom:+.2f}%).")

    high_52 = fundamentals.get('fiftyTwoWeekHigh')
    price = float(market.get('price', 0.0))
    if isinstance(high_52, (int, float)) and high_52 > 0 and price > 0:
        pct_from_high = (price / high_52 - 1.0) * 100
        if pct_from_high >= -8.0:
            catalysts.append(f"Trading within {abs(pct_from_high):.1f}% of its 52-week high (${high_52:.2f}).")
        elif pct_from_high <= -25.0:
            risks.append(f"Trading {abs(pct_from_high):.1f}% below its 52-week high (${high_52:.2f}).")

    if isinstance(trailing_pe, (int, float)) and trailing_pe > 45:
        risks.append(f"Elevated trailing P/E multiple ({trailing_pe:.1f}x) increases sensitivity to earnings misses.")
    elif isinstance(trailing_pe, (int, float)) and 0 < trailing_pe <= 25:
        catalysts.append(f"Moderate trailing P/E valuation ({trailing_pe:.1f}x).")

    vol_pct = float(market.get('volatility_20_pct', 0.0))
    if vol_pct >= 35.0:
        risks.append(f"Elevated 20-day annualized volatility ({vol_pct:.1f}%) raises stop-out and gap risk.")
    else:
        catalysts.append(f"Contained 20-day annualized volatility ({vol_pct:.1f}%).")

    if headlines:
        catalysts.append(f"Reviewed {len(headlines)} recent headline(s); latest: \"{headlines[0]['title']}\".")
    else:
        risks.append('No recent ticker news headlines returned by feed; sentiment relies on market & fundamental context.')

    if not catalysts:
        catalysts.append('Price and volume data validated without structural anomalies.')
    if not risks:
        risks.append('Daily protective stops remain exposed to overnight earnings or macro price gaps.')

    company_name = fundamentals.get('shortName') or ticker
    sector = fundamentals.get('sector')
    sector_label = f" ({sector})" if sector else ''
    flag_note = f", {len(event_flags)} event flag(s) ({len(adverse_high)} high-severity risk)" if event_flags else ''
    earn_note = f", next earnings {next_earn} ({days_to_earn}d)" if next_earn else ''
    summary = (
        f"{company_name}{sector_label} carries a {sentiment.lower()} research assessment (score {score:+.2f}) "
        f"with {len(headlines)} recent news item(s){flag_note}{earn_note}, "
        f"{mom:+.2f}% 20-day momentum, and {vol_pct:.1f}% annualized volatility."
    )

    return {
        'sentiment': sentiment,
        'sentiment_score': score,
        'catalysts': catalysts[:4],
        'risks': risks[:4],
        'summary': summary,
    }


@dataclass
class ResearchAgent:
    llm_config: LLMConfig | None = None

    def research(self, ticker: str, market: dict) -> dict:
        symbol = ticker.strip().upper()
        raw_news = []
        raw_info = {}
        raw_calendar = None
        feed_notes = []
        settings = load_settings()
        lookback_days = int(settings.get('research', {}).get('news_lookback_days', 3))
        risk_cfg = settings.get('risk', {})

        try:
            tkr = yf.Ticker(symbol)
            try:
                if hasattr(tkr, 'get_news'):
                    raw_news = tkr.get_news(count=20) or []
                else:
                    raw_news = getattr(tkr, 'news', []) or []
            except Exception as exc:
                feed_notes.append(f'News unavailable ({type(exc).__name__})')
            try:
                info_attr = getattr(tkr, 'info', None)
                if isinstance(info_attr, dict):
                    raw_info = info_attr
            except Exception as exc:
                feed_notes.append(f'Company metadata unavailable ({type(exc).__name__})')
            try:
                if hasattr(tkr, 'get_calendar'):
                    raw_calendar = tkr.get_calendar()
                else:
                    raw_calendar = getattr(tkr, 'calendar', None)
            except Exception as exc:
                feed_notes.append(f'Calendar unavailable ({type(exc).__name__})')
        except Exception as exc:
            feed_notes.append(f'Ticker metadata lookup skipped ({type(exc).__name__})')

        fundamentals = _extract_fundamentals(raw_info)
        if 'sector' not in fundamentals:
            known_sec = get_known_sector(symbol)
            if known_sec != 'Unknown':
                fundamentals['sector'] = known_sec

        company_name = str(fundamentals.get('shortName') or raw_info.get('longName') or '').strip() or None
        headlines = _extract_headlines(raw_news, symbol=symbol, company_name=company_name, limit=6)
        extra_alpaca = _fetch_optional_alpaca_headlines(
            symbol, company_name=company_name, lookback_days=lookback_days
        )
        if extra_alpaca:
            existing_titles = {h['title'].lower() for h in headlines}
            for item in extra_alpaca:
                if item['title'].lower() not in existing_titles and len(headlines) < 6:
                    headlines.append(item)
                    existing_titles.add(item['title'].lower())

        as_of_dt = _coerce_to_date(market.get('as_of'))
        calendar = extract_calendar_events(raw_calendar, raw_info, as_of_date=as_of_dt)

        event_flags = classify_headline_events(symbol, headlines)
        flag_source = 'keywords'

        if headlines and self.llm_config and self.llm_config.provider == 'anthropic':
            flag_sys = (
                'You are a financial news analyst on a research team. '
                'Only report events actually stated in the headlines. Never invent facts or predict prices. '
                'severity: high = sharp adverse shock (earnings miss, lawsuit, probe, fraud, FDA rejection, recall, guidance cut); '
                'medium = notable; low = routine.'
            )
            flag_usr = f"Symbol: {symbol}\nHeadlines:\n" + '\n'.join(f"- {h['title']}" for h in headlines)
            tool_out, tool_mode = call_structured_tool(flag_sys, flag_usr, FLAG_TOOL_SCHEMA, config=self.llm_config)
            if isinstance(tool_out, dict) and isinstance(tool_out.get('flags'), list):
                parsed_flags = []
                for f in tool_out['flags']:
                    if isinstance(f, dict) and f.get('kind') in EVENT_KINDS and f.get('severity') in ('low', 'medium', 'high'):
                        parsed_flags.append({
                            'symbol': symbol,
                            'kind': str(f['kind']),
                            'severity': str(f['severity']),
                            'adverse': bool(f.get('adverse', False)),
                            'summary': str(f.get('summary') or f.get('headline') or '')[:220],
                            'headline': str(f.get('headline') or f.get('summary') or '')[:300],
                        })
                if parsed_flags:
                    event_flags = parsed_flags
                    flag_source = tool_mode

        # Append calendar-derived scheduled event flags (upcoming earnings / ex-dividend)
        days_to_earn = calendar.get('days_to_earnings')
        block_earn = int(risk_cfg.get('block_before_earnings_days', 3))
        warn_earn = int(risk_cfg.get('warn_before_earnings_days', 7))
        if days_to_earn is not None and 0 <= int(days_to_earn) <= warn_earn:
            cal_sev = 'high' if int(days_to_earn) <= block_earn else 'medium'
            cal_summary = f"Scheduled earnings release on {calendar['next_earnings_date']} ({days_to_earn}d away)"
            event_flags.append({
                'symbol': symbol,
                'kind': 'earnings',
                'severity': cal_sev,
                'adverse': False,
                'summary': cal_summary,
                'headline': cal_summary,
            })

        baseline = _deterministic_synthesis(
            symbol, market, headlines, fundamentals, event_flags, calendar, risk_cfg
        )

        system_prompt = (
            'You are the Research (AI) Agent in a strictly educational, paper-only stock analysis workflow. '
            'Agents only suggest; humans decide and trade manually. Never recommend automated execution or guarantee returns. '
            'Only report facts stated in the provided snapshot, calendar, and headlines. '
            'Return ONLY valid JSON with keys: sentiment (BULLISH, NEUTRAL, or BEARISH), sentiment_score (float -1.0 to 1.0), '
            'catalysts (list of up to 4 short strings), risks (list of up to 4 short strings), summary (2-3 plain-English sentences).'
        )
        user_prompt = (
            f"Ticker: {symbol}\n"
            f"Market snapshot: {market}\n"
            f"Fundamentals: {fundamentals}\n"
            f"Corporate calendar: {calendar}\n"
            f"Recent headlines: {[h['title'] for h in headlines]}\n"
            f"Structured event flags: {event_flags}\n"
        )
        llm_raw, ai_mode = generate_text(system_prompt, user_prompt, self.llm_config)
        parsed = parse_json_object(llm_raw)

        if parsed and str(parsed.get('sentiment', '')).upper() in ('BULLISH', 'NEUTRAL', 'BEARISH'):
            sentiment = str(parsed['sentiment']).upper()
            try:
                score = max(-1.0, min(1.0, round(float(parsed.get('sentiment_score', baseline['sentiment_score'])), 2)))
            except (TypeError, ValueError):
                score = baseline['sentiment_score']
            catalysts = [str(x) for x in (parsed.get('catalysts') or baseline['catalysts'])][:4]
            risks = [str(x) for x in (parsed.get('risks') or baseline['risks'])][:4]
            summary = str(parsed.get('summary') or baseline['summary']).strip()
        else:
            sentiment = baseline['sentiment']
            score = baseline['sentiment_score']
            catalysts = baseline['catalysts']
            risks = baseline['risks']
            summary = baseline['summary']

        high_severity_flags = [
            f['summary'] for f in event_flags if f.get('severity') == 'high' and f.get('adverse')
        ]

        return {
            'ticker': symbol,
            'sentiment': sentiment,
            'sentiment_score': score,
            'catalysts': catalysts,
            'risks': risks,
            'summary': summary,
            'headlines': headlines,
            'calendar': calendar,
            'event_flags': event_flags,
            'high_severity_flags': high_severity_flags,
            'flag_source': flag_source,
            'fundamentals': fundamentals,
            'ai_mode': ai_mode,
            'feed_notes': feed_notes,
        }
