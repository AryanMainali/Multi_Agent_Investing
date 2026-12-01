from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from streamlit.testing.v1 import AppTest
import core.scanner as scanner_mod
import core.storage as storage_mod
from core.strategies import STRATEGIES

APP_PATH = Path(__file__).resolve().parents[1] / 'app.py'


def _make_batch(specs: dict[str, tuple[float, float]], n: int = 180) -> pd.DataFrame:
    dates = pd.bdate_range('2026-02-02', periods=n, tz='America/New_York')
    t = np.arange(n, dtype=float)
    frames = {}
    for sym, (base, slope) in specs.items():
        close = base + slope * t + 1.5 * np.sin(t / 5.0)
        frames[sym] = pd.DataFrame(
            {
                'Open': close - 0.3,
                'High': close + 1.1,
                'Low': close - 0.9,
                'Close': close,
                'Volume': np.full(n, 40_000_000, dtype=int),
            },
            index=dates,
        )
    return pd.concat(frames, axis=1)


def test_onboarding_has_no_ticker_input_and_scans_sp_market(monkeypatch, tmp_path):
    specs = {
        'AAPL': (160.0, 0.45),
        'MSFT': (280.0, 0.50),
        'NVDA': (110.0, 0.55),
        'AMZN': (150.0, 0.40),
        'GOOGL': (140.0, 0.35),
        'META': (310.0, 0.42),
    }
    batch_df = _make_batch(specs)
    test_db = tmp_path / 'app_scan.db'
    monkeypatch.setattr(storage_mod, 'DEFAULT_DB', test_db)
    monkeypatch.setattr(scanner_mod, 'get_universe_tickers', lambda scope='sp100': list(specs.keys()))
    monkeypatch.setattr(yf, 'download', lambda *args, **kwargs: batch_df)

    class DummyTicker:
        def __init__(self, symbol):
            self.symbol = symbol
            self.info = {'shortName': f'{symbol} Inc.', 'sector': 'Technology', 'trailingPE': 23.5}

        def history(self, period='2y', interval='1d', auto_adjust=True):
            return batch_df[self.symbol].copy()

        def get_news(self, count=6):
            return [{'title': f'{self.symbol} beats expectations on strong growth', 'publisher': 'Yahoo Finance'}]

    monkeypatch.setattr(yf, 'Ticker', DummyTicker)

    at = AppTest.from_file(APP_PATH).run()
    assert not at.exception

    # Onboarding asks ONLY for paper trading amount, scan scope, and risk tolerance — NO ticker input!
    assert [t.label for t in at.text_input] == ['OpenAI API key']  # only the optional API key box
    assert any('Starting balance' in ni.label for ni in at.number_input)
    assert any('How much risk are you willing to take?' in r.label for r in at.radio)

    at.number_input[0].set_value(25000.0)
    at.radio[0].set_value('High')
    at.run()
    assert not at.exception

    start_btn = [b for b in at.button if b.label == 'Start scan'][0]
    start_btn.click().run()
    assert not at.exception

    # Verify automatic S&P market scan ran, shortlisted Top 5, and rendered the #1 candidate's report & backtests
    assert at.session_state['onboarding_complete'] is True
    assert at.session_state['bankroll'] == 25000.0
    assert any('S&P 100 scan' in s.value for s in at.subheader)
    assert any('Passed the risk check' in s.value for s in at.success)
    assert len(at.multiselect) == 1
    assert at.multiselect[0].value == [spec.name for spec in STRATEGIES.values()]

    # Verify human manual paper approval opens a tracked paper position AND logs decision
    approve_btn = [b for b in at.button if b.label == 'Add to portfolio'][0]
    approve_btn.click().run()
    assert not at.exception
    assert len(storage_mod.list_decisions(test_db)) == 1
    assert len(storage_mod.list_paper_positions('OPEN', test_db)) == 1

    # Verify manual close of that open paper position from the Live Paper Portfolio tab
    close_btn = [b for b in at.button if b.label == 'Close position'][0]
    close_btn.click().run()
    assert not at.exception
    assert len(storage_mod.list_paper_positions('OPEN', test_db)) == 0
    assert len(storage_mod.list_paper_positions('CLOSED', test_db)) == 1

    # Switch sidebar to ticker lookup and verify single-ticker workflow works
    mode_radio = [r for r in at.sidebar.radio if r.label == 'How to find stocks'][0]
    mode_radio.set_value('Look up a ticker').run()
    assert not at.exception
    assert any(s.value.startswith('AAPL') for s in at.subheader)
    assert len(at.tabs) >= 4


def test_app_manual_mode_dropped_branch_disables_approval(monkeypatch, tmp_path):
    dates = pd.bdate_range('2026-02-02', periods=180, tz='America/New_York')
    t = np.arange(180, dtype=float)
    close = 260.0 - 0.65 * t
    bear_bars = pd.DataFrame(
        {'Open': close + 0.3, 'High': close + 1.0, 'Low': close - 1.0, 'Close': close, 'Volume': 30_000_000},
        index=dates,
    )
    batch_df = pd.concat({'WEAK': bear_bars}, axis=1)
    test_db = tmp_path / 'app_drop.db'
    monkeypatch.setattr(storage_mod, 'DEFAULT_DB', test_db)
    monkeypatch.setattr(scanner_mod, 'get_universe_tickers', lambda scope='sp100': ['WEAK'])
    monkeypatch.setattr(yf, 'download', lambda *args, **kwargs: batch_df)

    class BearishTicker:
        def __init__(self, symbol):
            self.info = {'shortName': 'Bearish Co'}

        def history(self, period='2y', interval='1d', auto_adjust=True):
            return bear_bars

        def get_news(self, count=6):
            return [{'title': 'Weak guidance and earnings miss', 'publisher': 'News'}]

    monkeypatch.setattr(yf, 'Ticker', BearishTicker)

    at = AppTest.from_file(APP_PATH).run()
    start_btn = [b for b in at.button if b.label == 'Start scan'][0]
    start_btn.click().run()
    assert not at.exception
    assert any('failed the risk check' in w.value for w in at.warning)

    approve_btn = [b for b in at.button if b.label == 'Add to portfolio'][0]
    assert approve_btn.disabled is True
    assert len(storage_mod.list_dropped_ideas(test_db)) == 1


def test_demo_mode_uses_free_points_and_separate_database(monkeypatch, tmp_path):
    specs = {'AAPL': (160.0, 0.45), 'MSFT': (280.0, 0.50), 'NVDA': (110.0, 0.55)}
    batch_df = _make_batch(specs)
    live_db = tmp_path / 'live.db'
    demo_db = tmp_path / 'demo.db'
    monkeypatch.setattr(storage_mod, 'DEFAULT_DB', live_db)
    monkeypatch.setattr(scanner_mod, 'get_universe_tickers', lambda scope='sp100': list(specs.keys()))
    monkeypatch.setattr(yf, 'download', lambda *args, **kwargs: batch_df)

    class DummyTicker:
        def __init__(self, symbol):
            self.symbol = symbol
            self.info = {'shortName': f'{symbol} Inc.', 'sector': 'Technology'}

        def history(self, period='2y', interval='1d', auto_adjust=True):
            return batch_df[self.symbol].copy()

        def get_news(self, count=6):
            return []

    monkeypatch.setattr(yf, 'Ticker', DummyTicker)

    at = AppTest.from_file(APP_PATH).run()
    next(b for b in at.button if b.label == 'Try demo mode').click().run()
    assert not at.exception
    assert at.session_state['demo_mode'] is True
    assert at.session_state['bankroll'] == 10_000.0
    assert any('Demo tour' in m.value for m in at.markdown)

    # Practice trades land in the demo database, never in the real paper account.
    next(b for b in at.button if b.label == 'Add to portfolio').click().run()
    assert not at.exception
    assert len(storage_mod.list_paper_positions('OPEN', demo_db)) == 1
    assert len(storage_mod.list_paper_positions('OPEN', live_db)) == 0

    next(b for b in at.sidebar.button if b.label.startswith('Reset demo')).click().run()
    assert not at.exception
    assert len(storage_mod.list_paper_positions(db_path=demo_db)) == 0

    next(b for b in at.sidebar.button if b.label == 'Exit demo').click().run()
    assert not at.exception
    assert at.session_state['demo_mode'] is False
    assert at.session_state['onboarding_complete'] is False
    assert storage_mod.DEFAULT_DB == live_db


def test_custom_ticker_list_scans_only_those_symbols(monkeypatch, tmp_path):
    specs = {'TSLA': (200.0, 0.40), 'AMD': (120.0, 0.35), 'NVDA': (110.0, 0.55)}
    batch_df = _make_batch(specs)
    monkeypatch.setattr(storage_mod, 'DEFAULT_DB', tmp_path / 'custom.db')
    requested = []

    def fake_download(*args, **kwargs):
        requested.append(list(kwargs.get('tickers') or []))
        return batch_df

    monkeypatch.setattr(yf, 'download', fake_download)

    class DummyTicker:
        def __init__(self, symbol):
            self.symbol = symbol
            self.info = {'shortName': f'{symbol} Inc.', 'sector': 'Technology'}

        def history(self, period='2y', interval='1d', auto_adjust=True):
            return batch_df[self.symbol].copy()

        def get_news(self, count=6):
            return []

    monkeypatch.setattr(yf, 'Ticker', DummyTicker)

    at = AppTest.from_file(APP_PATH).run()
    next(s for s in at.selectbox if s.label == 'Stocks to scan').set_value('custom').run()
    next(t for t in at.text_input if t.label.startswith('Your tickers')).set_value('tsla, amd').run()
    next(b for b in at.button if b.label == 'Start scan').click().run()
    assert not at.exception
    assert any('Custom list scan' in s.value for s in at.subheader)
    assert ['TSLA', 'AMD'] in requested
    assert all('NVDA' not in r for r in requested if r and 'SPY' not in r)
