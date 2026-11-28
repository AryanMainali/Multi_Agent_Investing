"""Optional LLM client for Research (AI), Report (AI), and Monitor summary agents.

Supports OpenAI, Anthropic (including structured tool-schema JSON outputs), and Google
Gemini via standard HTTPS requests when an API key is configured, and falls back
cleanly to deterministic synthesis when no API key is present.
Never places orders or contacts any brokerage endpoint.
"""
from dataclasses import dataclass
import json
import os
import time
import requests
from core.config import load_dotenv_file


@dataclass(frozen=True)
class LLMConfig:
    provider: str = 'auto'  # 'auto', 'openai', 'anthropic', 'gemini', or 'none'
    api_key: str | None = None
    model: str | None = None
    timeout_seconds: float = 20.0


DEFAULT_MODELS = {
    'openai': 'gpt-4o-mini',
    'anthropic': 'claude-3-5-haiku-latest',
    'gemini': 'gemini-2.5-flash',
}

GEMINI_FALLBACK_MODELS = (
    'gemini-2.5-flash',
    'gemini-2.5-flash-lite',
    'gemini-3.1-flash-lite',
    'gemini-3.5-flash-lite',
    'gemini-3.5-flash',
)

RETIRED_GEMINI_PREFIXES = (
    'gemini-1.0',
    'gemini-1.5',
    'gemini-2.0',
)


def _normalize_gemini_model(model: str | None) -> str:
    """Strip optional 'models/' prefix and upgrade retired Gemini 1.x/2.0 model IDs to gemini-2.5-flash."""
    cleaned = (model or '').strip()
    if cleaned.startswith('models/'):
        cleaned = cleaned[len('models/'):]
    if not cleaned or cleaned.startswith(RETIRED_GEMINI_PREFIXES):
        return DEFAULT_MODELS['gemini']
    return cleaned


def _extract_http_error_detail(resp: requests.Response | None, exc: Exception) -> str:
    """Build a short, key-safe diagnostic string (e.g. 'HTTP 429: quota exceeded') without exposing secrets."""
    if resp is None:
        return type(exc).__name__
    code = resp.status_code
    reason = ''
    try:
        payload = resp.json()
        err = payload.get('error')
        if isinstance(err, dict):
            status_str = str(err.get('status') or '').strip()
            msg_str = str(err.get('message') or '').strip().splitlines()[0][:90]
            reason = f"{status_str}: {msg_str}".strip(': ')
        elif isinstance(err, str):
            reason = err[:90]
    except Exception:
        reason = (resp.reason or '')[:60]
    return f"HTTP {code}" + (f" ({reason})" if reason else '')


def resolve_provider_and_key(config: LLMConfig | None = None) -> tuple[str | None, str | None, str | None]:
    load_dotenv_file()
    cfg = config or LLMConfig()
    if cfg.provider == 'none':
        return None, None, None

    anthropic_default = (os.environ.get('CLAUDE_MODEL') or '').strip() or DEFAULT_MODELS['anthropic']
    raw_gemini_env = (os.environ.get('GEMINI_MODEL') or '').strip()
    gemini_default = _normalize_gemini_model(raw_gemini_env) if raw_gemini_env else DEFAULT_MODELS['gemini']
    defaults = {
        **DEFAULT_MODELS,
        'anthropic': anthropic_default,
        'gemini': gemini_default,
    }

    if cfg.provider in ('openai', 'anthropic', 'gemini'):
        env_map = {
            'openai': 'OPENAI_API_KEY',
            'anthropic': 'ANTHROPIC_API_KEY',
            'gemini': 'GEMINI_API_KEY',
        }
        key = (cfg.api_key or os.environ.get(env_map[cfg.provider], '')).strip()
        if not key:
            return None, None, None
        chosen = _normalize_gemini_model(cfg.model) if (cfg.provider == 'gemini' and cfg.model) else (cfg.model or defaults[cfg.provider])
        return cfg.provider, key, chosen

    for provider, env_var in (
        ('openai', 'OPENAI_API_KEY'),
        ('anthropic', 'ANTHROPIC_API_KEY'),
        ('gemini', 'GEMINI_API_KEY'),
    ):
        key = (cfg.api_key or os.environ.get(env_var, '')).strip()
        if key:
            chosen = _normalize_gemini_model(cfg.model) if (provider == 'gemini' and cfg.model) else (cfg.model or defaults[provider])
            return provider, key, chosen

    return None, None, None


def _call_gemini_with_fallbacks(
    key: str,
    preferred_model: str,
    system_prompt: str,
    user_prompt: str,
    timeout: float,
    allow_model_cascade: bool = True,
) -> tuple[str | None, str]:
    """Call Google Gemini generateContent with automatic model cascade on 404/429 and header auth."""
    models_to_try = [_normalize_gemini_model(preferred_model)]
    if allow_model_cascade:
        for candidate in GEMINI_FALLBACK_MODELS:
            if candidate not in models_to_try:
                models_to_try.append(candidate)

    last_resp: requests.Response | None = None
    rate_limit_resp: requests.Response | None = None
    last_exc: Exception | None = None

    for idx, mdl in enumerate(models_to_try):
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent'
        try:
            resp = requests.post(
                url,
                headers={
                    'x-goog-api-key': key,
                    'Content-Type': 'application/json',
                },
                json={
                    'systemInstruction': {'parts': [{'text': system_prompt}]},
                    'contents': [{'parts': [{'text': user_prompt}]}],
                    'generationConfig': {'temperature': 0.2},
                },
                timeout=timeout,
            )
            if resp.status_code == 429:
                rate_limit_resp = resp
            if resp.status_code in (404, 429, 503) and idx < len(models_to_try) - 1:
                last_resp = resp
                if resp.status_code in (429, 503):
                    time.sleep(0.6)
                continue
            resp.raise_for_status()
            candidates = resp.json().get('candidates') or []
            if not candidates:
                return None, f'deterministic_synthesis (Gemini empty candidates on {mdl})'
            parts = (candidates[0].get('content') or {}).get('parts') or []
            text = '\n'.join(p.get('text', '') for p in parts if isinstance(p, dict)).strip()
            return (text or None), f'llm:gemini:{mdl}'
        except requests.HTTPError as http_err:
            err_resp = http_err.response
            if err_resp is not None and err_resp.status_code == 429:
                rate_limit_resp = err_resp
            last_resp = err_resp if err_resp is not None else last_resp
            last_exc = http_err
            # Non-retriable auth/key errors (400 invalid key, 401/403 forbidden) stop immediately
            if last_resp is not None and last_resp.status_code in (400, 401, 403):
                break
        except Exception as exc:
            last_exc = exc
            break

    # Prefer reporting 429 quota exhaustion over a secondary fallback 404 if rate-limiting triggered the cascade
    report_resp = rate_limit_resp if (rate_limit_resp is not None and last_resp is not None and last_resp.status_code == 404) else last_resp
    detail = _extract_http_error_detail(report_resp, last_exc or RuntimeError('GeminiError'))
    return None, f'deterministic_synthesis (LLM fallback: {detail})'


def generate_text(
    system_prompt: str,
    user_prompt: str,
    config: LLMConfig | None = None,
    max_tokens: int = 900,
) -> tuple[str | None, str]:
    """Call configured LLM provider and return (text, mode_label), or (None, fallback_reason)."""
    provider, key, model = resolve_provider_and_key(config)
    if not provider or not key or not model:
        return None, 'deterministic_synthesis (no LLM API key configured)'

    timeout = config.timeout_seconds if config else 20.0
    resp: requests.Response | None = None
    try:
        if provider == 'openai':
            resp = requests.post(
                'https://api.openai.com/v1/chat/completions',
                headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'},
                json={
                    'model': model,
                    'temperature': 0.2,
                    'max_tokens': max_tokens,
                    'messages': [
                        {'role': 'system', 'content': system_prompt},
                        {'role': 'user', 'content': user_prompt},
                    ],
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            text = resp.json()['choices'][0]['message']['content'].strip()
            return text, f'llm:openai:{model}'

        if provider == 'anthropic':
            resp = requests.post(
                'https://api.anthropic.com/v1/messages',
                headers={
                    'x-api-key': key,
                    'anthropic-version': '2023-06-01',
                    'Content-Type': 'application/json',
                },
                json={
                    'model': model,
                    'max_tokens': max_tokens,
                    'temperature': 0.2,
                    'system': system_prompt,
                    'messages': [{'role': 'user', 'content': user_prompt}],
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            blocks = resp.json().get('content', [])
            text = '\n'.join(b.get('text', '') for b in blocks if b.get('type') == 'text').strip()
            return (text or None), f'llm:anthropic:{model}'

        if provider == 'gemini':
            return _call_gemini_with_fallbacks(
                key=key,
                preferred_model=model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                timeout=timeout,
                allow_model_cascade=True,
            )

    except requests.HTTPError as http_err:
        detail = _extract_http_error_detail(http_err.response or resp, http_err)
        return None, f'deterministic_synthesis (LLM fallback: {detail})'
    except Exception as exc:
        return None, f'deterministic_synthesis (LLM fallback: {type(exc).__name__})'

    return None, 'deterministic_synthesis'


def call_structured_tool(
    system_prompt: str,
    user_prompt: str,
    tool_schema: dict,
    config: LLMConfig | None = None,
    max_tokens: int = 1200,
) -> tuple[dict | None, str]:
    """Invoke Claude forced tool_choice JSON schema (or JSON prompt fallback on OpenAI/Gemini)."""
    provider, key, model = resolve_provider_and_key(config)
    if not provider or not key or not model:
        return None, 'deterministic_keywords'

    timeout = config.timeout_seconds if config else 20.0
    if provider == 'anthropic':
        try:
            resp = requests.post(
                'https://api.anthropic.com/v1/messages',
                headers={
                    'x-api-key': key,
                    'anthropic-version': '2023-06-01',
                    'Content-Type': 'application/json',
                },
                json={
                    'model': model,
                    'max_tokens': max_tokens,
                    'temperature': 0.1,
                    'system': system_prompt,
                    'tools': [tool_schema],
                    'tool_choice': {'type': 'tool', 'name': tool_schema['name']},
                    'messages': [{'role': 'user', 'content': user_prompt}],
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            for block in resp.json().get('content', []):
                if block.get('type') == 'tool_use' and isinstance(block.get('input'), dict):
                    return block['input'], f'llm_tool:anthropic:{model}'
        except Exception as exc:
            return None, f'deterministic_keywords (fallback: {type(exc).__name__})'

    schema_prompt = (
        f"{user_prompt}\n\nReturn ONLY valid JSON conforming to this schema:\n"
        f"{json.dumps(tool_schema.get('input_schema', {}))}"
    )
    raw, mode = generate_text(system_prompt, schema_prompt, config=config, max_tokens=max_tokens)
    parsed = parse_json_object(raw)
    return parsed, mode


def parse_json_object(raw_text: str | None) -> dict | None:
    """Safely extract a JSON object from an LLM response (including fenced blocks)."""
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    if cleaned.startswith('```'):
        lines = cleaned.splitlines()
        lines = [ln for ln in lines if not ln.strip().startswith('```')]
        cleaned = '\n'.join(lines).strip()
    start = cleaned.find('{')
    end = cleaned.rfind('}')
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None
