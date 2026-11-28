"""Isolate unit tests from any real .env API keys so pytest never burns user LLM quota or sends live alerts."""
import pytest
import core.config as config_mod


@pytest.fixture(autouse=True)
def isolate_real_dotenv_and_api_keys(monkeypatch, tmp_path):
    monkeypatch.setattr(config_mod, 'ENV_PATH', tmp_path / '.nonexistent_test_env')
    for var in (
        'OPENAI_API_KEY',
        'ANTHROPIC_API_KEY',
        'GEMINI_API_KEY',
        'CLAUDE_MODEL',
        'GEMINI_MODEL',
        'ALPACA_API_KEY',
        'ALPACA_SECRET_KEY',
        'TELEGRAM_BOT_TOKEN',
        'TELEGRAM_CHAT_ID',
    ):
        monkeypatch.delenv(var, raising=False)
