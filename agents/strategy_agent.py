"""Stage 3 [Strategy]: Synthesizes [1. Market Data], [2. Research (AI)], multi-strategy signals,
and a walk-forward Logistic Regression direction model into a structured trade candidate.
"""
from dataclasses import dataclass
import pandas as pd
from agents.analyst_agent import AnalystAgent
from core.config import load_settings
from core.ml_model import predict_walk_forward
from core.strategies import STRATEGIES, _compute_rsi, generate_signals

ACTIVE_STRATEGY_KEYS = [k for k, spec in STRATEGIES.items() if spec.uses_risk_policy]
ML_STRATEGY_KEY = 'ml_logistic_walkforward'


def _evaluate_strategy_stance(prices: pd.DataFrame, key: str) -> dict:
    df, spec = generate_signals(prices, strategy=key)
    last = df.iloc[-1]
    entry_now = bool(last['ENTRY_SIGNAL'])
    exit_now = bool(last['EXIT_SIGNAL'])

    if entry_now:
        stance = 'BULLISH_SIGNAL'
    elif exit_now:
        stance = 'BEARISH_SIGNAL'
    elif key == 'sma_crossover':
        stance = 'BULLISH_TREND' if last['SMA_FAST'] > last['SMA_SLOW'] else 'BEARISH_TREND'
    elif key == 'ema_crossover':
        ema12 = prices['Close'].ewm(span=12, min_periods=12, adjust=False).mean().iloc[-1]
        ema26 = prices['Close'].ewm(span=26, min_periods=26, adjust=False).mean().iloc[-1]
        stance = 'BULLISH_TREND' if ema12 > ema26 else 'BEARISH_TREND'
    elif key == 'macd_crossover':
        ema12 = prices['Close'].ewm(span=12, min_periods=12, adjust=False).mean()
        ema26 = prices['Close'].ewm(span=26, min_periods=26, adjust=False).mean()
        macd = ema12 - ema26
        sig = macd.ewm(span=9, min_periods=9, adjust=False).mean()
        stance = 'BULLISH_TREND' if macd.iloc[-1] > sig.iloc[-1] else 'BEARISH_TREND'
    elif key == 'rsi_mean_reversion':
        rsi_val = float(_compute_rsi(prices['Close'], 14).iloc[-1])
        if rsi_val < 40:
            stance = 'BULLISH_OVERSOLD_ZONE'
        elif rsi_val > 68:
            stance = 'BEARISH_OVERBOUGHT_ZONE'
        else:
            stance = 'NEUTRAL'
    elif key == 'bollinger_reversion':
        mid = float(prices['Close'].rolling(20, min_periods=20).mean().iloc[-1])
        stance = 'BULLISH_TREND' if float(last['Close']) >= mid else 'NEUTRAL_PULLBACK'
    elif key == 'donchian_breakout':
        mid_20 = float(prices['Close'].rolling(20, min_periods=20).mean().iloc[-1])
        stance = 'BULLISH_TREND' if float(last['Close']) >= mid_20 else 'BEARISH_TREND'
    elif key == 'ml_logistic_walkforward':
        p_val = last.get('ML_P_UP')
        if pd.notna(p_val) and float(p_val) >= 0.52:
            stance = 'BULLISH_ML_FORECAST'
        elif pd.notna(p_val) and float(p_val) <= 0.48:
            stance = 'BEARISH_ML_FORECAST'
        else:
            stance = 'NEUTRAL'
    else:
        stance = 'NEUTRAL'

    return {
        'strategy_key': key,
        'strategy_name': spec.name,
        'entry_signal_today': entry_now,
        'exit_signal_today': exit_now,
        'stance': stance,
        'bullish': stance.startswith('BULLISH'),
    }


@dataclass
class StrategyAgent:
    primary_strategy: str = 'sma_crossover'

    def formulate(self, df: pd.DataFrame, market: dict, research: dict) -> dict:
        key = self.primary_strategy if self.primary_strategy in ACTIVE_STRATEGY_KEYS else 'sma_crossover'
        spec = STRATEGIES[key]
        analyst = AnalystAgent().evaluate(df, market)

        settings = load_settings()
        strat_cfg = settings.get('strategy', {})
        horizon_days = int(strat_cfg.get('horizon_days', 5))
        ml_forecast = predict_walk_forward(
            df,
            horizon_days=horizon_days,
            min_history=int(strat_cfg.get('min_history', 90)),
            test_window=int(strat_cfg.get('test_window', 40)),
        )
        # The ML model only gets a vote when it has beaten a coin flip on days it wasn't trained on.
        min_ml_accuracy = float(settings.get('risk', {}).get('min_backtest_accuracy', 0.51))
        ml_trusted = ml_forecast is not None and float(ml_forecast['backtest_accuracy']) >= min_ml_accuracy

        votes = {k: _evaluate_strategy_stance(df, k) for k in ACTIVE_STRATEGY_KEYS}
        if ML_STRATEGY_KEY in votes and not ml_trusted:
            votes[ML_STRATEGY_KEY] = {**votes[ML_STRATEGY_KEY], 'bullish': False, 'counted': False}
        primary_vote = votes[key]
        counted_votes = [v for v in votes.values() if v.get('counted', True)]
        bullish_count = sum(1 for v in counted_votes if v['bullish'])
        total_votes = len(counted_votes)

        conviction = 0
        rationale = []

        # 1. Primary strategy stance & fresh signal
        if primary_vote['entry_signal_today']:
            conviction += 2
            rationale.append(f"{spec.name} gave a new buy signal at the last close ({spec.entry_reason}).")
        elif primary_vote['exit_signal_today']:
            conviction -= 2
            rationale.append(f"{spec.name} gave a sell signal at the last close ({spec.exit_reason}).")
        elif primary_vote['bullish']:
            conviction += 1
            rationale.append(f"{spec.name} still points up.")
        else:
            conviction -= 1
            rationale.append(f"{spec.name} does not point up right now.")

        # 2. Broad market/analyst technical score
        h_score = int(analyst['heuristic_score'])
        if h_score >= 2:
            conviction += 1
            rationale.append(f"The chart looks healthy: trend is {str(market['trend']).lower()}, chart score {h_score:+d}.")
        elif h_score <= -2:
            conviction -= 1
            rationale.append(f"The chart looks weak: trend is {str(market['trend']).lower()}, chart score {h_score:+d}.")

        # 3. Multi-strategy agreement across all active strategies
        majority_threshold = max(4, (total_votes + 1) // 2)
        if bullish_count >= majority_threshold:
            conviction += 1
            rationale.append(f"{bullish_count} of {total_votes} strategies agree the stock is heading up.")
        elif bullish_count <= 1:
            conviction -= 1
            rationale.append(f"Only {bullish_count} of {total_votes} strategies think the stock is heading up.")

        # 4. Walk-forward ML direction model, only when it has proven accurate enough
        if ml_forecast is not None:
            p_up = float(ml_forecast['p_up'])
            acc = float(ml_forecast['backtest_accuracy'])
            if not ml_trusted:
                rationale.append(
                    f"The ML model was ignored: it was right only {acc:.0%} of the time over the last "
                    f"{ml_forecast['test_window']} days it wasn't trained on (needs {min_ml_accuracy:.0%})."
                )
            else:
                if p_up >= 0.56:
                    conviction += 1
                elif p_up <= 0.42:
                    conviction -= 1
                rationale.append(
                    f"The ML model gives a {p_up:.0%} chance of being higher in {horizon_days} days, and was right "
                    f"{acc:.0%} of the time over the last {ml_forecast['test_window']} days it wasn't trained on."
                )

        # 5. AI Research sentiment contribution
        sentiment = str(research.get('sentiment', 'NEUTRAL')).upper()
        if sentiment == 'BULLISH':
            conviction += 1
            rationale.append(f"Recent news is mostly positive (tone {research.get('sentiment_score', 0):+.2f}).")
        elif sentiment == 'BEARISH':
            conviction -= 1
            rationale.append(f"Recent news is mostly negative (tone {research.get('sentiment_score', 0):+.2f}).")
        else:
            rationale.append('Recent news is neutral, so the chart matters most.')

        conviction = max(-5, min(5, conviction))
        if conviction >= 1 and not primary_vote['exit_signal_today']:
            action = 'SUGGEST_LONG'
            direction = 'LONG'
            summary = f"Buy idea based on {spec.name} (score {conviction:+d} of 5)."
        else:
            action = 'AVOID_OR_WAIT'
            direction = 'FLAT'
            summary = f"No buy idea for now; better to wait (score {conviction:+d} of 5)."

        return {
            'strategy_key': key,
            'strategy_name': spec.name,
            'strategy_category': spec.category,
            'direction': direction,
            'action': action,
            'conviction_score': conviction,
            'horizon_days': horizon_days,
            'ml_forecast': ml_forecast,
            'entry_reference_price': analyst['price'],
            'analyst_screening': analyst,
            'bullish_strategies_count': bullish_count,
            'total_active_strategies': total_votes,
            'ml_trusted': ml_trusted,
            'strategy_votes': votes,
            'rationale': rationale,
            'summary': summary,
        }
