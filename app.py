"""Streamlit app: clean 4-tab layout for onboarding, S&P 100/500 discovery,
concise side-by-side trade plan & manual decision card, multi-strategy backtesting,
live paper portfolio vs. SPY benchmark, and System Monitor scorecard & logs.

Core Design Rule: Agents only suggest. Humans decide and trade manually.
"""
import os
import pandas as pd
import streamlit as st
import core.storage as storage_mod
from core.config import load_dotenv_file, save_env_value
from agents.risk_agent import RiskPolicy, get_risk_policy
from core.backtest import compare_strategies
from core.exports import (
    build_portfolio_report_markdown,
    build_suggestion_report_markdown,
    dataframe_to_csv_bytes,
)
from core.llm import LLMConfig
from core.portfolio import BENCHMARK_SYMBOL, download_recent_bars, evaluate_paper_portfolio, get_paper_cash_summary
from core.scanner import scan_market_and_suggest
from core.storage import (
    clear_paper_positions,
    close_paper_position,
    get_idea_scorecard,
    list_decisions,
    list_dropped_ideas,
    list_heartbeats,
    list_workflow_audits,
    open_paper_position,
    save_decision,
)
from core.strategies import STRATEGIES
from core.universe import MAX_CUSTOM_TICKERS, UNIVERSE_LABELS, parse_ticker_list
from core.workflow import ensure_suggestion_report, run_suggestion_workflow

st.set_page_config(page_title='Multi-Agent Stock Lab', page_icon=':material/finance:', layout='wide')

st.markdown(
    '''
<style>
[data-testid="stMainBlockContainer"], .block-container { padding-top: 2.25rem; max-width: 1320px; }
[data-testid="stMetricLabel"] p {
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.06em; color: #6B665C;
}
[data-testid="stMetricValue"], [data-testid="stMetricDelta"] { font-variant-numeric: tabular-nums; }
.app-head {
    display: flex; flex-wrap: wrap; gap: 0.5rem 2rem; align-items: baseline; justify-content: space-between;
    border-bottom: 1px solid #E3DED4; padding-bottom: 0.8rem; margin-bottom: 0.4rem;
}
.app-head .name { font-size: 1.2rem; font-weight: 600; letter-spacing: -0.01em; color: #1C1B19; }
.app-head .name span { color: #1F5C45; }
.app-head .meta { font-family: 'IBM Plex Mono', ui-monospace, monospace; font-size: 0.78rem; color: #6B665C; }
.app-head .meta b { color: #1C1B19; font-weight: 500; }
.app-head .demo-badge {
    background: #9A6B12; color: #FAF8F4; font-weight: 500; letter-spacing: 0.08em;
    padding: 0.15rem 0.5rem; border-radius: 4px;
}
</style>
''',
    unsafe_allow_html=True,
)


def render_header(meta_html: str) -> None:
    st.markdown(
        f'<div class="app-head"><div class="name">Multi-Agent <span>Stock Lab</span></div>'
        f'<div class="meta">{meta_html}</div></div>',
        unsafe_allow_html=True,
    )


API_KEY_ENV = {'OpenAI': 'OPENAI_API_KEY', 'Anthropic': 'ANTHROPIC_API_KEY', 'Google Gemini': 'GEMINI_API_KEY'}


def render_api_keys(where: str) -> None:
    """Add, keep or remove your own AI provider keys. `where` keeps widget keys unique per placement."""
    st.caption(
        'Optional. With a key, news reading and reports use that AI model. '
        'Without one, the app uses its built-in rules. Keys are never pushed to GitHub.'
    )
    for label, env_name in API_KEY_ENV.items():
        current = os.environ.get(env_name, '').strip()
        st.markdown(f"{label}: **{'…' + current[-4:] if current else 'not set'}**")

    provider = st.selectbox('Provider', list(API_KEY_ENV), key=f'api_provider_{where}')
    env_name = API_KEY_ENV[provider]
    new_key = st.text_input(f'{provider} API key', type='password', key=f'api_key_{where}')
    remember = st.checkbox(
        'Remember on this computer',
        value=True,
        key=f'api_remember_{where}',
        help='Saves the key in the .env file in this folder, which git ignores. Untick to use it only until the app stops.',
    )
    save_col, remove_col = st.columns(2)
    if save_col.button('Save key', key=f'api_save_{where}', width='stretch', disabled=not new_key.strip()):
        try:
            if remember:
                save_env_value(env_name, new_key)
            elif any(ch.isspace() for ch in new_key.strip()):
                raise ValueError('API keys cannot contain spaces or line breaks')
            else:
                os.environ[env_name] = new_key.strip()
            st.session_state.flash_success = f'{provider} key saved' + (' on this computer.' if remember else ' until the app stops.')
            st.rerun()
        except ValueError as err:
            st.error(str(err))
    if os.environ.get(env_name) and remove_col.button(f'Remove {provider} key', key=f'api_remove_{where}', width='stretch'):
        save_env_value(env_name, '')
        st.session_state.flash_success = f'{provider} key removed.'
        st.rerun()


ACTION_LABELS = {'SUGGEST_LONG': 'Buy idea', 'AVOID_OR_WAIT': 'Wait'}
DISCOVERY_SCAN = 'Scan a stock list'
DISCOVERY_MANUAL = 'Look up a ticker'
DEMO_POINTS = 10_000.0

RISK_OPTIONS = ['Low', 'Medium', 'High', 'Custom']

RISK_DESCRIPTIONS = {
    'Low': 'Up to 10% in one stock, 0.5% risked per trade, 4% stop, 2% total open risk, 1 stock per sector',
    'Medium': 'Up to 20% in one stock, 1% risked per trade, 5% stop, 4% total open risk, 2 stocks per sector',
    'High': 'Up to 35% in one stock, 2.5% risked per trade, 7% stop, 8% total open risk, 3 stocks per sector',
    'Custom': 'Set each limit yourself',
}

CUSTOM_SCOPE = 'custom'
SCOPE_LABELS = {**UNIVERSE_LABELS, CUSTOM_SCOPE: 'Custom list'}
SCAN_SCOPES = list(SCOPE_LABELS)
DEFAULT_CUSTOM_TICKERS = 'TSLA, AMD, SHOP, UBER, COIN'


def custom_tickers_input(where: str) -> list[str]:
    """Text box for a custom stock list; returns the parsed tickers and remembers the text."""
    text = st.text_input(
        f'Your tickers (up to {MAX_CUSTOM_TICKERS}, comma separated)',
        value=st.session_state.get('custom_tickers', DEFAULT_CUSTOM_TICKERS),
        key=f'custom_tickers_{where}',
        help='Any Yahoo Finance symbol works, e.g. TSLA, SHOP, BRK.B or ETFs like QQQ.',
    )
    st.session_state.custom_tickers = text
    return parse_ticker_list(text)

NAME_TO_STRATEGY_KEY = {spec.name: key for key, spec in STRATEGIES.items()}
ALL_STRATEGY_NAMES = list(NAME_TO_STRATEGY_KEY.keys())
ACTIVE_STRATEGY_NAMES = [spec.name for spec in STRATEGIES.values() if spec.uses_risk_policy]
TOP_K_SHORTLIST = 5


def _fmt_compact_dollars(val: float | int | None) -> str:
    if not isinstance(val, (int, float)):
        return 'N/A'
    num = float(val)
    if abs(num) >= 1e12:
        return f'${num / 1e12:.2f}T'
    if abs(num) >= 1e9:
        return f'${num / 1e9:.2f}B'
    if abs(num) >= 1e6:
        return f'${num / 1e6:.2f}M'
    return f'${num:,.0f}'


def resolve_onboarding_policy(
    choice: str,
    alloc_pct: float,
    risk_pct: float,
    stop_pct: float,
    heat_pct: float,
    max_per_sector: int,
) -> RiskPolicy:
    if choice.startswith('Low'):
        return get_risk_policy('low')
    if choice.startswith('Medium'):
        return get_risk_policy('medium')
    if choice.startswith('High'):
        return get_risk_policy('high')
    return RiskPolicy(
        max_allocation=alloc_pct / 100.0,
        max_risk_fraction=risk_pct / 100.0,
        stop_loss_fraction=stop_pct / 100.0,
        max_portfolio_heat=heat_pct / 100.0,
        max_positions_per_sector=int(max_per_sector),
    )


def render_candidate_decision_workspace(
    data: pd.DataFrame,
    result: dict,
    bankroll: float,
    policy: RiskPolicy,
) -> None:
    """Render a clean, side-by-side Thesis + Trade Plan & Action Card, with raw agent details tucked in a drawer."""
    source = 'yahoo'
    ticker = result['ticker']
    mkt = result['market']
    res = result['research']
    strat = result['strategy']
    risk = result['risk']
    mon = result['monitor']
    gate_passed = bool(risk['passed'])
    ml_f = strat.get('ml_forecast')
    fund = res.get('fundamentals') or {}
    full_name = str(fund.get('companyName') or fund.get('shortName') or '').strip()
    sector_name = str(fund.get('sector') or risk['sector'] or 'Unknown').strip()
    industry_name = str(fund.get('industry') or '').strip()
    company_summary = str(fund.get('companySummary') or '').strip()

    title_suffix = f" · {full_name}" if (full_name and full_name.upper() != ticker.upper()) else ''
    st.subheader(f"{ticker}{title_suffix}")

    meta_badges = [sector_name]
    if industry_name:
        meta_badges.append(industry_name)
    if isinstance(fund.get('marketCap'), (int, float)):
        meta_badges.append(f"{_fmt_compact_dollars(fund['marketCap'])} market cap")
    st.caption(' · '.join(meta_badges))
    if company_summary:
        with st.expander('About the company'):
            st.write(company_summary)

    if result['outcome'] == 'SUGGESTION_READY':
        headline_str = (
            result['report']['headline']
            if result.get('report') is not None
            else (
                f"Buy idea: up to {risk['shares']} share(s) of {ticker} "
                f"(${risk['notional']:,.2f}), stop at ${risk['stop_price']:,.2f}"
            )
        )
        st.success(f'Passed the risk check. {headline_str}')
    else:
        st.warning(f'{ticker} failed the risk check, so no report was written. The reasons are below and saved in the log.')

    left_col, right_col = st.columns([1.45, 1.0], gap='large')

    with left_col:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric('Last close', f"${mkt['price']:.2f}", f"{mkt['momentum_20_pct']:+.1f}% (20d)")
        k2.metric('Signal score', f"{strat['conviction_score']:+d} of 5", ACTION_LABELS.get(strat['action'], strat['action']), delta_color='off', delta_arrow='off')
        k3.metric('News tone', str(res['sentiment']).capitalize(), f"{res['sentiment_score']:+.2f}")
        if isinstance(ml_f, dict) and ml_f.get('available'):
            k4.metric(f"ML: up in {ml_f['horizon_days']}d", f"{ml_f['p_up']:.0%}", f"{ml_f['backtest_accuracy']:.0%} accurate", delta_color='off', delta_arrow='off')
        else:
            k4.metric('Monitor', mon['status'])

        chart = data[['Close', 'SMA_FAST', 'SMA_SLOW']].tail(140).rename(
            columns={'SMA_FAST': '20-day avg', 'SMA_SLOW': '50-day avg'}
        )
        st.line_chart(chart, height=250)

        with st.container(border=True):
            cal = res.get('calendar') or {}
            cal_badges = []
            if cal.get('next_earnings_date'):
                cal_badges.append(f"Earnings {cal['next_earnings_date']} (in {cal['days_to_earnings']}d)")
            if cal.get('ex_dividend_date'):
                cal_badges.append(f"Ex-dividend {cal['ex_dividend_date']} (in {cal['days_to_ex_dividend']}d)")

            if gate_passed:
                st.markdown('**Why it came up**')
                if cal_badges:
                    st.caption(' · '.join(cal_badges))
                for item in strat.get('rationale', [])[:3]:
                    st.markdown(f"- {item}")
                if res.get('catalysts'):
                    st.markdown(f"- **Upside:** {res['catalysts'][0]}")
                if res.get('risks'):
                    st.markdown(f"- **Main risk:** {res['risks'][0]}")
                st.markdown(
                    f"- **The idea is wrong if** the price drops to ${risk['stop_price']:,.2f}, "
                    f"{strat['strategy_name']} signals an exit, or serious bad news comes out."
                )
            else:
                st.markdown('**Why it was rejected**')
                if cal_badges:
                    st.caption(' · '.join(cal_badges))
                for reason_item in risk['drop_reasons']:
                    st.markdown(f"- {reason_item}")
                st.caption('Saved to the rejected ideas log.')

    with right_col:
        with st.container(border=True):
            st.markdown('#### Trade plan')
            st.caption('Paper money only. If you want to trade for real, you do it yourself in your own broker.')

            p_left, p_right = st.columns(2)
            p_left.metric('Shares (max)', f"{risk['shares']}", f"${risk['notional']:,.2f} total", delta_color='off', delta_arrow='off')
            p_right.metric(
                f"Stop ({risk['stop_loss_pct']:g}% below)",
                f"${risk['stop_price']:,.2f}",
                f"${risk['nominal_risk']:,.2f} at risk",
                delta_color='off', delta_arrow='off',
            )
            p_left2, p_right2 = st.columns(2)
            p_left2.metric('Target', f"${risk['target_price']:,.2f}", f"{risk['reward_risk_ratio']}x the risk", delta_color='off', delta_arrow='off')
            p_right2.metric(
                'Open risk after',
                f"{risk['projected_portfolio_heat_pct']:.2f}%",
                f"limit {policy.max_portfolio_heat * 100:g}%",
                help=f"{risk['sector']}: {risk['sector_open_count']} of {policy.max_positions_per_sector} sector slots used before this trade.",
                delta_color='off', delta_arrow='off',
            )

            st.divider()
            max_shares = max(1, int(risk['shares']))
            shares_to_record = st.number_input(
                'Shares to buy (paper)',
                min_value=1,
                max_value=max_shares,
                value=max_shares,
                step=1,
                disabled=not gate_passed,
            )
            reason = st.text_input('Note (optional)', max_chars=250, placeholder='Why you are taking or passing on it')

            formatted_reason = (
                f"[{strat['strategy_name']}] {reason}".strip()
                if reason
                else f"[{strat['strategy_name']}]"
            )

            btn_col1, btn_col2 = st.columns(2)
            if btn_col1.button(
                'Add to portfolio',
                type='primary',
                disabled=not gate_passed,
                width='stretch',
                help='Opens a paper position and logs your decision. No real order is placed.',
            ):
                try:
                    open_paper_position(
                        ticker=ticker,
                        strategy=strat['strategy_name'],
                        shares=int(shares_to_record),
                        entry_price=float(mkt['price']),
                        stop_price=float(risk['stop_price']),
                        target_price=float(risk['target_price']),
                        notes=reason,
                        sector=risk['sector'],
                    )
                    save_decision(
                        ticker,
                        source,
                        'APPROVE_PAPER',
                        mkt['price'],
                        f"{formatted_reason} (Opened {int(shares_to_record)} paper shares, sector={risk['sector']})",
                    )
                    st.session_state.scan_cache.clear()
                    st.session_state.single_cache.clear()
                    st.session_state.flash_success = (
                        f"Added {int(shares_to_record)} share(s) of {ticker} at ${mkt['price']:.2f} "
                        f"to your {'practice' if st.session_state.get('demo_mode') else 'paper'} portfolio. "
                        f"Stop is ${risk['stop_price']:.2f}."
                    )
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

            if btn_col2.button('Pass', width='stretch'):
                save_decision(ticker, source, 'SKIP_IDEA', mkt['price'], formatted_reason)
                st.success(f'Logged {ticker} as a pass.')

            dossier_md = build_suggestion_report_markdown(result, None, bankroll, policy)
            st.download_button(
                'Download report (.md)',
                data=dossier_md.encode('utf-8'),
                file_name=f"{ticker}_suggestion_dossier_{result['as_of']}.md",
                mime='text/markdown',
                key=f'dl_dossier_quick_{ticker}',
                width='stretch',
            )

    with st.expander('Full report and agent details', expanded=False):
        insp_rep, insp_mkt, insp_res, insp_strat, insp_risk = st.tabs([
            'Report',
            'Price data',
            'Company and news',
            'Strategy votes',
            'Risk checks',
        ])

        with insp_rep:
            if result['report'] is not None:
                st.markdown(result['report']['markdown_report'])
                st.caption(f"Written by: {result['report']['ai_mode']} · Monitor: {mon['status']}")
            else:
                st.info('No report, because this stock failed the risk check.')

        with insp_mkt:
            st.caption(f"{len(data)} daily bars from Yahoo Finance, through {result['as_of']}.")
            mkt_rows = [
                {'Metric': 'Last close', 'Value': f"${mkt['price']:,.2f}"},
                {'Metric': '20-day / 50-day average', 'Value': f"${mkt['sma_20']:,.2f} / ${mkt['sma_50']:,.2f}"},
                {'Metric': 'Trend', 'Value': f"{mkt['trend']} (before: {mkt['previous_trend']})"},
                {
                    'Metric': 'Crossover today',
                    'Value': 'Crossed up' if mkt['cross_up_today'] else ('Crossed down' if mkt['cross_down_today'] else 'None'),
                },
                {'Metric': '20-day change', 'Value': f"{mkt['momentum_20_pct']:+.2f}%"},
                {'Metric': '20-day volatility (annualized)', 'Value': f"{mkt['volatility_20_pct']:.2f}%"},
                {
                    'Metric': 'Volume vs 20-day average',
                    'Value': f"{mkt['volume_ratio']:.2f}x ({'normal or higher' if mkt['passes_volume_filter'] else 'light'})",
                },
            ]
            st.dataframe(pd.DataFrame(mkt_rows), width='stretch', hide_index=True)

        with insp_res:
            fund = res.get('fundamentals') or {}
            if fund.get('companySummary'):
                st.markdown(f"**Company:** {fund['companySummary']}")
            st.write(res['summary'])

            if fund:
                st.markdown('**Fundamentals**')
                fund_rows = []
                comp_label = fund.get('companyName') or fund.get('shortName')
                if comp_label:
                    fund_rows.append({'Field': 'Name', 'Value': str(comp_label)})
                if fund.get('sector'):
                    fund_rows.append({'Field': 'Sector', 'Value': str(fund['sector'])})
                if fund.get('industry'):
                    fund_rows.append({'Field': 'Industry', 'Value': str(fund['industry'])})
                if isinstance(fund.get('marketCap'), (int, float)):
                    fund_rows.append({'Field': 'Market cap', 'Value': _fmt_compact_dollars(fund['marketCap'])})
                if isinstance(fund.get('trailingPE'), (int, float)):
                    fwd_str = f" (forward {fund['forwardPE']:.1f}x)" if isinstance(fund.get('forwardPE'), (int, float)) else ''
                    fund_rows.append({'Field': 'P/E (trailing)', 'Value': f"{fund['trailingPE']:.2f}x{fwd_str}"})
                if isinstance(fund.get('beta'), (int, float)):
                    fund_rows.append({'Field': 'Beta', 'Value': f"{fund['beta']:.2f}"})
                if isinstance(fund.get('fiftyTwoWeekLow'), (int, float)) and isinstance(fund.get('fiftyTwoWeekHigh'), (int, float)):
                    fund_rows.append({
                        'Field': '52-week range',
                        'Value': f"${fund['fiftyTwoWeekLow']:,.2f} – ${fund['fiftyTwoWeekHigh']:,.2f}",
                    })
                if fund_rows:
                    st.dataframe(pd.DataFrame(fund_rows), width='stretch', hide_index=True)

            cal_info = res.get('calendar') or {}
            if cal_info.get('next_earnings_date') or cal_info.get('ex_dividend_date'):
                st.markdown('**Earnings and dividends**')
                cal_rows = []
                if cal_info.get('next_earnings_date'):
                    win_end = f" to {cal_info['earnings_window_end']}" if cal_info.get('earnings_window_end') else ''
                    cal_rows.append({
                        'Event': 'Next earnings',
                        'Schedule': f"{cal_info['next_earnings_date']}{win_end} ({cal_info['days_to_earnings']} days away)",
                    })
                if cal_info.get('eps_estimate_avg') is not None:
                    cal_rows.append({'Event': 'Expected EPS', 'Schedule': f"${cal_info['eps_estimate_avg']:.2f}"})
                if cal_info.get('revenue_estimate_avg') is not None:
                    cal_rows.append({'Event': 'Expected revenue', 'Schedule': _fmt_compact_dollars(cal_info['revenue_estimate_avg'])})
                if cal_info.get('ex_dividend_date'):
                    cal_rows.append({
                        'Event': 'Ex-dividend',
                        'Schedule': f"{cal_info['ex_dividend_date']} ({cal_info['days_to_ex_dividend']} days away)",
                    })
                if cal_info.get('dividend_date'):
                    cal_rows.append({'Event': 'Dividend paid', 'Schedule': str(cal_info['dividend_date'])})
                st.dataframe(pd.DataFrame(cal_rows), width='stretch', hide_index=True)

            if res.get('event_flags'):
                st.markdown('**News flags**')
                clean_flags = [
                    {
                        'Type': str(f['kind']).replace('_', ' ').capitalize(),
                        'Severity': str(f['severity']).capitalize(),
                        'Effect': 'Negative' if f.get('adverse') else 'Neutral',
                        'Summary': f['summary'],
                    }
                    for f in res['event_flags']
                ]
                st.dataframe(pd.DataFrame(clean_flags), width='stretch', hide_index=True)

            if res['headlines']:
                st.markdown('**Headlines**')
                clean_headlines = [
                    {
                        'Headline': h['title'],
                        'Source': h.get('publisher', 'Yahoo Finance'),
                        'Published': h.get('published_at', '')[:16].replace('T', ' '),
                    }
                    for h in res['headlines']
                ]
                st.dataframe(pd.DataFrame(clean_headlines), width='stretch', hide_index=True)

        with insp_strat:
            if isinstance(ml_f, dict) and ml_f.get('available'):
                st.caption(
                    f"ML model gives a {ml_f['p_up']:.0%} chance the price is higher in {ml_f['horizon_days']} days. "
                    f"On the last {ml_f['test_window']} days it wasn't trained on, it was right {ml_f['backtest_accuracy']:.0%} "
                    f"of the time ({ml_f['train_samples']} training rows)."
                )
            clean_votes = [
                {
                    'Strategy': v['strategy_name'],
                    'Stance': str(v['stance']).replace('_', ' ').capitalize(),
                    'Entry signal today': 'Yes' if v['entry_signal_today'] else 'No',
                    'Exit signal today': 'Yes' if v['exit_signal_today'] else 'No',
                    'Vote counted': 'Yes' if v.get('counted', True) else 'No, not accurate enough',
                }
                for v in strat['strategy_votes'].values()
            ]
            st.dataframe(pd.DataFrame(clean_votes), width='stretch', hide_index=True)

        with insp_risk:
            clean_checks = [
                {
                    'Rule': c['check'],
                    'Result': 'Pass' if c['passed'] else 'Fail',
                    'Detail': c['detail'],
                }
                for c in risk['gate_checks']
            ]
            st.dataframe(pd.DataFrame(clean_checks), width='stretch', hide_index=True)


def render_backtest_lab_tab(
    data: pd.DataFrame,
    result: dict,
    bankroll: float,
    policy: RiskPolicy,
) -> None:
    """Dedicated multi-strategy historical backtesting workspace for the active candidate."""
    ticker = result['ticker']
    st.subheader(f'Backtest: {ticker}')
    st.caption(
        f"How each strategy would have done on past prices. Trades fill at the next day's open, in whole shares, "
        f"with a 0.10% fee and 0.05% slippage. Your limits apply: up to {policy.max_allocation * 100:g}% per stock, "
        f"{policy.max_risk_fraction * 100:g}% risked per trade, {policy.stop_loss_fraction * 100:g}% stop."
    )

    selected_names = st.multiselect(
        'Strategies compared',
        options=ALL_STRATEGY_NAMES,
        default=ALL_STRATEGY_NAMES,
    )

    if not selected_names:
        st.warning('Pick at least one strategy to compare.')
        return

    selected_keys = [NAME_TO_STRATEGY_KEY[name] for name in selected_names]
    summary_df, _, results_by_key = compare_strategies(
        data,
        starting_cash=bankroll,
        policy=policy,
        strategy_keys=selected_keys,
    )

    best_return_row = summary_df.iloc[0]
    best_sharpe_row = summary_df.loc[summary_df['Sharpe'].idxmax()]
    lowest_dd_row = summary_df.loc[summary_df['Max Drawdown (%)'].idxmin()]

    k1, k2, k3 = st.columns(3)
    k1.metric(
        'Best return',
        f"{best_return_row['Return (%)']:+.2f}%",
        str(best_return_row['Strategy']),
        delta_color='off', delta_arrow='off',
    )
    k2.metric(
        'Best Sharpe ratio',
        f"{best_sharpe_row['Sharpe']:.3f}",
        str(best_sharpe_row['Strategy']),
        delta_color='off', delta_arrow='off',
    )
    k3.metric(
        'Smallest drawdown',
        f"-{lowest_dd_row['Max Drawdown (%)']:.2f}%",
        str(lowest_dd_row['Strategy']),
        delta_color='off', delta_arrow='off',
    )

    st.dataframe(
        summary_df,
        width='stretch',
        hide_index=True,
        column_config={
            'Ending Equity ($)': st.column_config.NumberColumn(format='$%.2f'),
            'Return (%)': st.column_config.NumberColumn(format='%.2f%%'),
            'Sharpe': st.column_config.NumberColumn(format='%.3f'),
            'Max Drawdown (%)': st.column_config.NumberColumn(format='%.2f%%'),
            'Win Rate (%)': st.column_config.NumberColumn(format='%.1f%%'),
        },
    )

    exp_c1, exp_c2 = st.columns(2)
    full_dossier_md = build_suggestion_report_markdown(result, summary_df, bankroll, policy)
    exp_c1.download_button(
        'Download report with backtests (.md)',
        data=full_dossier_md.encode('utf-8'),
        file_name=f"{ticker}_full_dossier_{result['as_of']}.md",
        mime='text/markdown',
        key=f'dl_full_dossier_{ticker}',
        width='stretch',
    )
    exp_c2.download_button(
        'Download comparison (.csv)',
        data=dataframe_to_csv_bytes(summary_df),
        file_name=f"{ticker}_strategy_comparison_{result['as_of']}.csv",
        mime='text/csv',
        key=f'dl_bt_summary_{ticker}',
        width='stretch',
    )

    with st.expander('Trade log for one strategy', expanded=False):
        inspect_name = st.selectbox('Strategy', options=selected_names)
        inspect_key = NAME_TO_STRATEGY_KEY[inspect_name]
        inspect_spec = STRATEGIES[inspect_key]
        bt = results_by_key[inspect_key]
        m = bt.metrics

        st.caption(f"**{inspect_spec.name}** ({inspect_spec.category}): {inspect_spec.description}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Ending balance', f"${m['ending_equity']:,.2f}", f"{m['strategy_return_pct']:+.2f}%")
        c2.metric('Buy and hold', f"{m['price_buy_hold_pct']:+.2f}%")
        c3.metric('Max drawdown', f"{m['max_drawdown_pct']:.2f}%")
        c4.metric('Trades', str(m['closed_trades']))

        if bt.trades.empty:
            st.info('This strategy made no trades in this period.')
        else:
            st.dataframe(bt.trades, width='stretch', hide_index=True)
            st.download_button(
                'Download trade log (.csv)',
                data=dataframe_to_csv_bytes(bt.trades),
                file_name=f'{ticker}_{inspect_key}_trades.csv',
                mime='text/csv',
                key=f'dl_trades_{ticker}_{inspect_key}',
            )


def render_paper_portfolio_tab(portfolio: dict, policy: RiskPolicy) -> None:
    """Clean live paper portfolio view: active positions & SPY benchmark up front, history/exports tucked neatly."""
    st.subheader('Paper portfolio')
    st.caption(
        "Priced at the latest Yahoo Finance close. You'll see a note when a stop, target or exit signal is hit, "
        'but positions only close when you close them.'
    )

    max_heat_dollars = portfolio['starting_bankroll'] * policy.max_portfolio_heat
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric(
        'Total value',
        f"${portfolio['total_equity']:,.2f}",
        f"{portfolio['total_return_pct']:+.2f}%",
    )
    p2.metric(
        'Cash',
        f"${portfolio['available_cash']:,.2f}",
        f"${portfolio['open_cost_basis']:,.2f} invested",
        delta_color='off', delta_arrow='off',
    )
    p3.metric(
        'Open risk',
        f"{portfolio['open_portfolio_heat_pct']:.2f}% of {policy.max_portfolio_heat * 100:g}%",
        f"${portfolio['open_portfolio_risk']:,.2f} / ${max_heat_dollars:,.2f}",
        delta_color='off', delta_arrow='off',
    )
    p4.metric('Unrealized', f"${portfolio['unrealized_pnl']:+,.2f}")
    p5.metric('Realized', f"${portfolio['realized_pnl']:+,.2f}")

    for alert in portfolio['alerts']:
        if alert['severity'] == 'HIGH':
            st.error(alert['message'])
        elif alert['severity'] == 'WARN':
            st.warning(alert['message'])
        else:
            st.info(alert['message'])

    open_pos = portfolio['open_positions']
    if not open_pos:
        st.info('No open positions yet. Add one from the **Discover** tab.')
    else:
        st.markdown('#### Open positions')
        open_df = pd.DataFrame([
            {
                'ID': p['id'],
                'Ticker': p['ticker'],
                'Sector': p['sector'],
                'Shares': p['shares'],
                'Entry ($)': p['entry_price'],
                'Current ($)': p['current_price'],
                'Value ($)': p['market_value'],
                'Unrealized ($)': p['unrealized_pnl'],
                'Return (%)': p['unrealized_pnl_pct'],
                'Stop ($)': p['stop_price'],
                'Target ($)': p['target_price'],
                'Status': p['alert_status'],
            }
            for p in open_pos
        ])
        st.dataframe(
            open_df,
            width='stretch',
            hide_index=True,
            column_config={
                'Entry ($)': st.column_config.NumberColumn(format='$%.2f'),
                'Current ($)': st.column_config.NumberColumn(format='$%.2f'),
                'Value ($)': st.column_config.NumberColumn(format='$%.2f'),
                'Unrealized ($)': st.column_config.NumberColumn(format='$%.2f'),
                'Return (%)': st.column_config.NumberColumn(format='%.2f%%'),
                'Stop ($)': st.column_config.NumberColumn(format='$%.2f'),
                'Target ($)': st.column_config.NumberColumn(format='$%.2f'),
            },
        )

        with st.container(border=True):
            st.markdown('**Close a position**')
            pos_labels = [
                f"#{p['id']} {p['ticker']} · {p['shares']} sh · "
                f"${p['entry_price']:.2f} → ${p['current_price']:.2f} · {p['alert_status']}"
                for p in open_pos
            ]
            c_sel, c_px, c_note, c_btn = st.columns([2.2, 1.0, 1.6, 1.1])
            with c_sel:
                chosen_pos_label = st.selectbox('Position', options=pos_labels)
            chosen_pos = open_pos[pos_labels.index(chosen_pos_label)]
            with c_px:
                manual_exit_price = st.number_input(
                    'Exit price ($)',
                    min_value=0.01,
                    value=float(chosen_pos['current_price']),
                    step=0.10,
                    format='%.2f',
                )
            with c_note:
                close_reason = st.text_input('Note (optional)', max_chars=200)
            with c_btn:
                st.write('')
                if st.button('Close position', type='primary', width='stretch'):
                    closed_summary = close_paper_position(
                        position_id=chosen_pos['id'],
                        exit_price=float(manual_exit_price),
                        close_note=close_reason,
                    )
                    st.session_state.scan_cache.clear()
                    st.session_state.single_cache.clear()
                    st.session_state.flash_success = (
                        f"Closed {closed_summary['shares']} share(s) of {closed_summary['ticker']} "
                        f"at ${closed_summary['exit_price']:.2f}. Realized P&L: ${closed_summary['realized_pnl']:+,.2f}."
                    )
                    st.rerun()

    bench = portfolio.get('spy_benchmark', {})
    st.markdown('#### Compared with SPY')
    if bench.get('available'):
        b1, b2, b3 = st.columns(3)
        b1.metric('Your return', f"{portfolio['total_return_pct']:+.2f}%", f"${portfolio['total_equity']:,.2f}")
        b2.metric(f"SPY since {bench['inception_date']}", f"{bench['spy_return_pct']:+.2f}%", f"${bench['spy_ending_equity']:,.2f}")
        b3.metric(
            'Difference',
            f"{bench['alpha_vs_spy_pct']:+.2f}%",
            'Ahead of SPY' if bench['alpha_vs_spy_pct'] >= 0 else 'Behind SPY',
        )
        if len(bench['curve_df']) >= 2:
            st.line_chart(bench['curve_df'], height=260)
        else:
            st.caption(f"Started {bench['inception_date']}. The chart appears after a couple of trading days.")
    else:
        st.caption('Open a position to start comparing your results with SPY.')

    with st.expander('Sectors, closed trades and downloads', expanded=False):
        if portfolio['sector_breakdown']:
            st.markdown(f"**By sector (limit {policy.max_positions_per_sector} each)**")
            st.dataframe(pd.DataFrame(portfolio['sector_breakdown']), width='stretch', hide_index=True)

        closed_pos = portfolio['closed_positions']
        st.markdown('**Closed positions**')
        if closed_pos:
            st.dataframe(pd.DataFrame(closed_pos), width='stretch', hide_index=True)
        else:
            st.caption('Nothing closed yet.')

        port_report_md = build_portfolio_report_markdown(portfolio, policy)
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            'Portfolio report (.md)',
            data=port_report_md.encode('utf-8'),
            file_name='paper_portfolio_report.md',
            mime='text/markdown',
            key='dl_port_md',
            width='stretch',
        )
        if open_pos:
            dl2.download_button(
                'Open positions (.csv)',
                data=dataframe_to_csv_bytes(pd.DataFrame(open_pos)),
                file_name='open_paper_positions.csv',
                mime='text/csv',
                key='dl_open_pos_csv',
                width='stretch',
            )
        if closed_pos:
            dl3.download_button(
                'Closed positions (.csv)',
                data=dataframe_to_csv_bytes(pd.DataFrame(closed_pos)),
                file_name='closed_paper_positions.csv',
                mime='text/csv',
                key='dl_closed_pos_csv',
                width='stretch',
            )


def render_monitor_and_logs_tab(result: dict | None) -> None:
    """Dedicated home for [6. Monitor Agent], heartbeats, retrospective scorecard, and SQLite audit logs."""
    st.subheader('Logs')
    st.caption(
        'Checks that each agent ran, scores past ideas (passed and rejected) once enough days have gone by, '
        'and keeps a record of every decision.'
    )

    top_left, top_right = st.columns(2, gap='large')

    with top_left:
        st.markdown('#### Scorecard')
        scorecard_df = get_idea_scorecard()
        if not scorecard_df.empty:
            st.dataframe(scorecard_df, width='stretch', hide_index=True)
        else:
            st.info(
                'Ideas get scored 5 trading days after they were suggested. Over time this shows whether '
                'the picks beat a coin flip and whether the risk check is rejecting the right ones.'
            )

        if result is not None:
            mon = result['monitor']
            st.markdown(f"#### Pipeline check: {result['ticker']} ({mon['status']})")
            for w in mon['warnings']:
                st.warning(w)
            for err in mon['critical_errors']:
                st.error(err)
            stage_labels = {
                '1_market_data': 'Market Data',
                '2_research_ai': 'Research (AI)',
                '3_strategy': 'Strategy',
                '4_risk_gate': 'Risk Gate',
                '5_report_ai': 'Report (AI)',
            }
            checks_rows = []
            for stage, details in mon['agent_checks'].items():
                summary_bits = [
                    f"{k.replace('_', ' ')}: {v}"
                    for k, v in details.items()
                    if k != 'status' and v is not None
                ]
                checks_rows.append({
                    'Stage': stage_labels.get(stage, stage),
                    'Status': details.get('status', 'OK'),
                    'Detail': ' · '.join(summary_bits),
                })
            st.dataframe(pd.DataFrame(checks_rows), width='stretch', hide_index=True)

    with top_right:
        st.markdown('#### Agent check-ins')
        beats = list_heartbeats()
        if beats:
            clean_beats = [
                {
                    'Agent': str(b['agent']).replace('_', ' ').title(),
                    'Status': str(b['status']).upper(),
                    'Last run (UTC)': str(b['last_run_utc'])[:19].replace('T', ' '),
                    'Last activity': b['detail'],
                }
                for b in beats
            ]
            st.dataframe(pd.DataFrame(clean_beats), width='stretch', hide_index=True)
        else:
            st.caption('No check-ins yet.')

    st.divider()
    log_tab_dec, log_tab_drop, log_tab_mon = st.tabs([
        'Your decisions',
        'Rejected ideas',
        'Pipeline runs',
    ])

    with log_tab_dec:
        logged = list_decisions()
        if logged:
            st.dataframe(
                pd.DataFrame(logged, columns=['UTC time', 'Ticker', 'Source', 'Decision', 'Price', 'Reason']),
                width='stretch',
                hide_index=True,
            )
        else:
            st.caption('No decisions yet.')

    with log_tab_drop:
        dropped = list_dropped_ideas()
        if dropped:
            st.dataframe(
                pd.DataFrame(
                    dropped,
                    columns=['UTC time', 'Ticker', 'Strategy', 'Price', 'Score', 'Reasons', 'Monitor'],
                ),
                width='stretch',
                hide_index=True,
            )
        else:
            st.caption('No rejected ideas yet.')

    with log_tab_mon:
        audits = list_workflow_audits()
        if audits:
            st.dataframe(
                pd.DataFrame(
                    audits,
                    columns=['UTC time', 'Ticker', 'Strategy', 'Outcome', 'Monitor', 'Warnings', 'Headline'],
                ),
                width='stretch',
                hide_index=True,
            )
        else:
            st.caption('No runs yet.')


# --- Session Initialization & Onboarding ---
if 'onboarding_complete' not in st.session_state:
    st.session_state.onboarding_complete = False
if 'scan_cache' not in st.session_state:
    st.session_state.scan_cache = {}
if 'single_cache' not in st.session_state:
    st.session_state.single_cache = {}

# Demo mode keeps its own database next to the real one, so practice never mixes with your paper account.
if 'live_db' not in st.session_state:
    st.session_state.live_db = storage_mod.DEFAULT_DB
demo_mode: bool = st.session_state.get('demo_mode', False)
storage_mod.DEFAULT_DB = st.session_state.live_db.with_name('demo.db') if demo_mode else st.session_state.live_db


def _set_demo(on: bool) -> None:
    st.session_state.demo_mode = on
    st.session_state.scan_cache.clear()
    st.session_state.single_cache.clear()


load_dotenv_file()

if not st.session_state.onboarding_complete:
    render_header('Suggestions only · paper money · no broker connection')
    if st.session_state.get('flash_success'):
        st.success(st.session_state.pop('flash_success'))

    with st.container(border=True):
        d_text, d_btn = st.columns([3, 1], vertical_alignment='center')
        d_text.markdown(
            f"**New here? Try demo mode.**  \n"
            f"Get {DEMO_POINTS:,.0f} free practice points and a short tour. No setup, and nothing mixes with your paper account."
        )
        if d_btn.button('Try demo mode', width='stretch'):
            st.session_state.update(
                bankroll=DEMO_POINTS,
                risk_label='Medium',
                risk_policy=get_risk_policy('medium'),
                scan_scope='sp100',
                onboarding_complete=True,
                show_tour=True,
            )
            _set_demo(True)
            st.rerun()

    with st.expander('Add your own AI key (optional)'):
        render_api_keys('setup')

    st.subheader('Set up your paper account')
    st.write(
        "Choose a starting balance and how much risk you're comfortable with. "
        'The scan then looks for S&P stocks you can afford, spread across different sectors.'
    )

    default_bankroll = float(st.session_state.get('bankroll', 10000.0))
    default_choice = st.session_state.get('risk_label', 'Medium')
    default_index = RISK_OPTIONS.index(default_choice) if default_choice in RISK_OPTIONS else 1

    col_amount, col_scope = st.columns([2, 1])
    with col_amount:
        input_bankroll = st.number_input(
            'Starting balance ($, paper money)',
            min_value=100.0,
            max_value=10_000_000.0,
            value=default_bankroll,
            step=500.0,
            format='%.2f',
        )
    with col_scope:
        input_scope = st.selectbox(
            'Stocks to scan',
            options=SCAN_SCOPES,
            index=SCAN_SCOPES.index(st.session_state.get('scan_scope', 'sp100')),
            format_func=SCOPE_LABELS.get,
            help=(
                'S&P 100: the 100 largest US companies. Nasdaq-100: big, mostly tech names. '
                'Dow 30: 30 household names, fastest. S&P 500: about 500 stocks, slowest. '
                'My watchlist: the stocks in config/settings.yaml. Custom list: type your own tickers.'
            ),
        )
        if input_scope == CUSTOM_SCOPE:
            custom_tickers_input('setup')

    risk_choice = st.radio(
        'How much risk are you willing to take?',
        options=RISK_OPTIONS,
        index=default_index,
        captions=[RISK_DESCRIPTIONS[opt] for opt in RISK_OPTIONS],
    )

    prev_policy: RiskPolicy = st.session_state.get('risk_policy', RiskPolicy())
    if risk_choice == 'Custom':
        c_alloc, c_risk, c_stop, c_heat, c_sec = st.columns(5)
        with c_alloc:
            custom_alloc = st.slider(
                'Most in one stock (%)',
                min_value=5.0,
                max_value=100.0,
                value=round(prev_policy.max_allocation * 100, 1),
                step=1.0,
            )
        with c_risk:
            custom_risk = st.slider(
                'Risk per trade (%)',
                min_value=0.1,
                max_value=10.0,
                value=round(prev_policy.max_risk_fraction * 100, 1),
                step=0.1,
            )
        with c_stop:
            custom_stop = st.slider(
                'Stop-loss (%)',
                min_value=1.0,
                max_value=25.0,
                value=round(prev_policy.stop_loss_fraction * 100, 1),
                step=0.5,
            )
        with c_heat:
            custom_heat = st.slider(
                'Total open risk (%)',
                min_value=0.5,
                max_value=25.0,
                value=round(prev_policy.max_portfolio_heat * 100, 1),
                step=0.5,
            )
        with c_sec:
            custom_sector_cap = st.slider(
                'Stocks per sector',
                min_value=1,
                max_value=10,
                value=int(prev_policy.max_positions_per_sector),
                step=1,
            )
    else:
        custom_alloc, custom_risk, custom_stop, custom_heat, custom_sector_cap = 20.0, 1.0, 5.0, 4.0, 2

    preview_policy = resolve_onboarding_policy(
        risk_choice,
        custom_alloc,
        custom_risk,
        custom_stop,
        custom_heat,
        custom_sector_cap,
    )

    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric('Largest position', f"${input_bankroll * preview_policy.max_allocation:,.2f}", f"{preview_policy.max_allocation * 100:g}% of balance", delta_color='off', delta_arrow='off')
    p2.metric('Most lost per trade', f"${input_bankroll * preview_policy.max_risk_fraction:,.2f}", f"{preview_policy.max_risk_fraction * 100:g}% of balance", delta_color='off', delta_arrow='off')
    p3.metric('Total open risk', f"${input_bankroll * preview_policy.max_portfolio_heat:,.2f}", f"{preview_policy.max_portfolio_heat * 100:g}% of balance", delta_color='off', delta_arrow='off')
    p4.metric('Per sector', f"{preview_policy.max_positions_per_sector}", 'stocks at most', delta_color='off', delta_arrow='off')
    p5.metric('Stop-loss', f"{preview_policy.stop_loss_fraction * 100:g}%", 'below your entry', delta_color='off', delta_arrow='off')

    if st.button('Start scan', type='primary'):
        st.session_state.bankroll = float(input_bankroll)
        st.session_state.risk_label = risk_choice
        st.session_state.risk_policy = preview_policy
        st.session_state.scan_scope = input_scope
        st.session_state.onboarding_complete = True
        _set_demo(False)
        st.rerun()

    st.stop()


# --- Main Dashboard (Slim Sidebar + 4 Clean Top-Level Tabs) ---
bankroll: float = st.session_state.bankroll
policy: RiskPolicy = st.session_state.risk_policy
risk_label: str = st.session_state.risk_label
cash_ledger = get_paper_cash_summary(starting_bankroll=bankroll)
open_count = len(cash_ledger['open_positions'])

with st.sidebar:
    st.markdown('#### Find stocks')
    discovery_mode = st.radio(
        'How to find stocks',
        [DISCOVERY_SCAN, DISCOVERY_MANUAL],
        index=0,
    )

    if discovery_mode == DISCOVERY_SCAN:
        st.session_state.scan_scope = st.radio(
            'Stocks to scan',
            SCAN_SCOPES,
            index=SCAN_SCOPES.index(st.session_state.get('scan_scope', 'sp100')),
            format_func=SCOPE_LABELS.get,
        )
        if st.session_state.scan_scope == CUSTOM_SCOPE:
            custom_tickers_input('sidebar')
        if st.button('Run scan again', width='stretch'):
            st.session_state.scan_cache.clear()
            st.rerun()
    else:
        manual_symbol = st.text_input(
            'Ticker',
            value=st.session_state.get('manual_ticker', 'AAPL'),
        ).upper().strip()
        if manual_symbol:
            st.session_state.manual_ticker = manual_symbol

    st.divider()
    s1, s2 = st.columns(2)
    if demo_mode:
        s1.metric('Points', f"{cash_ledger['available_cash']:,.0f}", f"of {bankroll:,.0f} free", delta_color='off', delta_arrow='off')
    else:
        s1.metric('Cash', f"${cash_ledger['available_cash']:,.0f}", f"of ${bankroll:,.0f}", delta_color='off', delta_arrow='off')
    s2.metric('Open risk', f"{cash_ledger['open_portfolio_heat_pct']:.1f}%", f"of {policy.max_portfolio_heat * 100:g}% · {open_count} open", delta_color='off', delta_arrow='off')

    with st.expander('Strategy and history', expanded=False):
        primary_strategy_name = st.selectbox('Main strategy', ACTIVE_STRATEGY_NAMES, index=0)
        primary_strategy_key = NAME_TO_STRATEGY_KEY[primary_strategy_name]
        history_period = st.selectbox('Price history', ['6mo', '1y', '2y', '5y'], index=2)

    with st.expander('Account', expanded=False):
        st.caption(
            f"**{risk_label} risk**  \n"
            f"Up to {policy.max_allocation * 100:g}% per stock · {policy.max_risk_fraction * 100:g}% risked per trade · "
            f"{policy.stop_loss_fraction * 100:g}% stop · {policy.max_positions_per_sector} per sector"
        )
        if demo_mode:
            if not st.session_state.get('show_tour') and st.button('Show demo tour', width='stretch'):
                st.session_state.show_tour = True
                st.rerun()
            if st.button(f'Reset demo ({DEMO_POINTS:,.0f} points)', width='stretch'):
                clear_paper_positions()
                _set_demo(True)
                st.session_state.flash_success = f'Demo reset. You have {DEMO_POINTS:,.0f} free points again.'
                st.rerun()
            if st.button('Exit demo', width='stretch'):
                _set_demo(False)
                st.session_state.update(onboarding_complete=False, show_tour=False)
                st.rerun()
        elif st.button('Change balance or risk', width='stretch'):
            st.session_state.onboarding_complete = False
            st.rerun()
        if not demo_mode and (cash_ledger['open_positions'] or cash_ledger['closed_positions']):
            if st.button('Clear paper positions', width='stretch'):
                clear_paper_positions()
                st.session_state.scan_cache.clear()
                st.session_state.single_cache.clear()
                st.rerun()

    with st.expander('AI model', expanded=False):
        provider_label = st.selectbox(
            'Use',
            ['Auto (first key found)', 'OpenAI', 'Anthropic', 'Google Gemini', 'None (rules only)'],
            index=0,
        )
        provider_map = {
            'Auto (first key found)': 'auto',
            'OpenAI': 'openai',
            'Anthropic': 'anthropic',
            'Google Gemini': 'gemini',
            'None (rules only)': 'none',
        }
        chosen_provider = provider_map[provider_label]
        if provider_label in API_KEY_ENV and not os.environ.get(API_KEY_ENV[provider_label]):
            st.caption(f'No {provider_label} key yet. Add one under **API keys**, or the built-in rules are used.')
        llm_cfg = LLMConfig(provider=chosen_provider)

    with st.expander('API keys', expanded=False):
        render_api_keys('sidebar')


if demo_mode:
    render_header(
        f"<span class=\"demo-badge\">DEMO</span> &nbsp;Points <b>{cash_ledger['available_cash']:,.0f}</b> &nbsp;·&nbsp; "
        f"Open risk <b>{cash_ledger['open_portfolio_heat_pct']:.2f}%</b> of {policy.max_portfolio_heat * 100:g}% &nbsp;·&nbsp; "
        f"free practice points, not real money"
    )
else:
    render_header(
        f"Cash <b>${cash_ledger['available_cash']:,.2f}</b> &nbsp;·&nbsp; "
        f"Open risk <b>{cash_ledger['open_portfolio_heat_pct']:.2f}%</b> of {policy.max_portfolio_heat * 100:g}% &nbsp;·&nbsp; "
        f"<b>{risk_label}</b> risk &nbsp;·&nbsp; paper money only"
    )

if st.session_state.get('flash_success'):
    st.success(st.session_state.pop('flash_success'))

if demo_mode and st.session_state.get('show_tour'):
    with st.container(border=True):
        st.markdown(f"**Demo tour.** You have {DEMO_POINTS:,.0f} free points to practice with. One point works like one dollar.")
        tour = st.columns(4)
        for col, (title, text) in zip(tour, [
            ('1 · Discover', 'Pick a stock from the shortlist and read why it came up.'),
            ('2 · Add to portfolio', 'Spend points on shares. The trade plan sets your stop and target.'),
            ('3 · Portfolio', 'Watch your points go up or down, and compare with SPY.'),
            ('4 · Logs', 'After 5 trading days, see whether each idea was right.'),
        ]):
            col.markdown(f"**{title}**  \n{text}")
        if st.button('Got it, hide the tour'):
            st.session_state.show_tour = False
            st.rerun()


# Resolve active scan or manual candidate once so all 4 tabs share it cleanly
known_bars_map: dict[str, pd.DataFrame] = {}
active_data: pd.DataFrame | None = None
active_result: dict | None = None
scan_res: dict | None = None

if discovery_mode == DISCOVERY_SCAN:
    custom_list = (
        parse_ticker_list(st.session_state.get('custom_tickers', DEFAULT_CUSTOM_TICKERS))
        if st.session_state.scan_scope == CUSTOM_SCOPE
        else None
    )
    if custom_list == []:
        st.info('Type at least one ticker in **Your tickers** in the sidebar, for example TSLA or SHOP.')
        st.stop()
    scan_key = (
        st.session_state.scan_scope,
        tuple(custom_list or ()),
        bankroll,
        cash_ledger['available_cash'],
        cash_ledger['open_portfolio_risk'],
        tuple(sorted(cash_ledger['sector_counts'].items())),
        tuple(sorted(cash_ledger['open_tickers'])),
        policy,
        primary_strategy_key,
        history_period,
        llm_cfg,
    )
    if scan_key not in st.session_state.scan_cache:
        prog_bar = st.progress(0.0, text='Starting the scan…')

        def _update_prog(done: int, total: int, msg: str) -> None:
            frac = min(1.0, max(0.0, done / max(total, 1)))
            prog_bar.progress(frac, text=msg)

        try:
            scan_res_loaded = scan_market_and_suggest(
                scope=st.session_state.scan_scope,
                tickers_override=custom_list,
                bankroll=bankroll,
                policy=policy,
                primary_strategy=primary_strategy_key,
                top_k=TOP_K_SHORTLIST,
                history_period=history_period,
                llm_config=llm_cfg,
                available_cash=cash_ledger['available_cash'],
                open_tickers=cash_ledger['open_tickers'],
                open_portfolio_risk=cash_ledger['open_portfolio_risk'],
                sector_counts=cash_ledger['sector_counts'],
                progress_callback=_update_prog,
            )
            st.session_state.scan_cache[scan_key] = scan_res_loaded
        except Exception as exc:
            prog_bar.empty()
            st.error(f'The scan failed: {exc}')
            st.info('Check your internet connection and try again. Yahoo Finance sometimes limits requests.')
            st.stop()
        prog_bar.empty()

    scan_res = st.session_state.scan_cache[scan_key]
    for c_item in scan_res['candidates']:
        known_bars_map[c_item['ticker']] = c_item['data']
else:
    ticker = st.session_state.get('manual_ticker', 'AAPL')
    already_held = ticker.upper() in cash_ledger['open_tickers']
    single_key = (
        ticker,
        bankroll,
        cash_ledger['available_cash'],
        cash_ledger['open_portfolio_risk'],
        tuple(sorted(cash_ledger['sector_counts'].items())),
        already_held,
        policy,
        primary_strategy_key,
        history_period,
        llm_cfg,
    )
    if single_key not in st.session_state.single_cache:
        try:
            with st.spinner(f'Analyzing {ticker}…'):
                st.session_state.single_cache[single_key] = run_suggestion_workflow(
                    ticker=ticker,
                    bankroll=bankroll,
                    policy=policy,
                    strategy=primary_strategy_key,
                    period=history_period,
                    source='yahoo',
                    llm_config=llm_cfg,
                    available_cash=cash_ledger['available_cash'],
                    already_held=already_held,
                    open_portfolio_risk=cash_ledger['open_portfolio_risk'],
                    sector_counts=cash_ledger['sector_counts'],
                )
        except Exception as exc:
            st.error(f"Couldn't load price history for {ticker}: {exc}")
            st.info('Check your internet connection and that the ticker exists on Yahoo Finance, like AAPL or SPY.')
            st.stop()

    active_data, active_result = st.session_state.single_cache[single_key]
    known_bars_map[ticker] = active_data


tab_discover, tab_backtest, tab_portfolio, tab_monitor = st.tabs([
    'Discover',
    'Backtest',
    f'Portfolio ({open_count})',
    'Logs',
])

with tab_discover:
    if discovery_mode == DISCOVERY_SCAN and scan_res is not None:
        scope_title = SCOPE_LABELS.get(scan_res['scope'], scan_res['scope'])
        st.subheader(f'{scope_title} scan')

        f1, f2, f3, f4 = st.columns(4)
        f1.metric('Scanned', f"{scan_res['valid_data_count']}", f"of {scan_res['universe_size']} stocks", delta_color='off', delta_arrow='off')
        f2.metric('Affordable', f"{scan_res['affordable_count']}", f"{scan_res.get('sector_blocked_count', 0)} skipped, sector full", delta_color='off', delta_arrow='off')
        f3.metric('Shortlisted', f"{len(scan_res['candidates'])}", 'spread across sectors', delta_color='off', delta_arrow='off')
        f4.metric('Passed risk check', f"{scan_res['passed_count']}", f"{scan_res['dropped_count']} rejected", delta_color='off', delta_arrow='off')

        if not scan_res['candidates']:
            st.warning(
                f"No new stocks fit right now. With ${cash_ledger['available_cash']:,.2f} in cash, "
                f"{cash_ledger['open_portfolio_heat_pct']:.2f}% of {policy.max_portfolio_heat * 100:g}% open risk used, "
                f"and your sector limits, nothing else qualifies."
            )
        else:
            st.dataframe(
                scan_res['shortlist_summary_df'],
                width='stretch',
                hide_index=True,
                column_config={
                    'Close ($)': st.column_config.NumberColumn(format='$%.2f'),
                    'Total ($)': st.column_config.NumberColumn(format='$%.2f'),
                    'Stop ($)': st.column_config.NumberColumn(format='$%.2f'),
                },
            )

            sel_col, ldr_col = st.columns([2.2, 1.0])
            def _format_candidate_option(c: dict) -> str:
                wf = c['workflow']
                c_fund = wf['research'].get('fundamentals') or {}
                c_name = str(c_fund.get('companyName') or c_fund.get('shortName') or '').strip()
                c_sec = wf['risk']['sector']
                name_part = f" · {c_name}" if (c_name and c_name.upper() != c['ticker'].upper()) else ''
                status_part = 'passed' if wf['risk']['passed'] else 'rejected'
                return (
                    f"{c['ticker']}{name_part} · {c_sec} · ${wf['market']['price']:.2f} · "
                    f"score {wf['strategy']['conviction_score']:+d} · {status_part}"
                )

            candidate_options = [_format_candidate_option(c) for c in scan_res['candidates']]
            with sel_col:
                selected_candidate_label = st.selectbox(
                    'Stock to review',
                    options=candidate_options,
                    index=0,
                )
            with ldr_col:
                with st.expander(f'Full {scope_title} ranking'):
                    st.dataframe(scan_res['leaderboard_df'].head(25), width='stretch', hide_index=True)
                    st.download_button(
                        'Download ranking (.csv)',
                        data=dataframe_to_csv_bytes(scan_res['leaderboard_df']),
                        file_name=f"{scan_res['scope']}_scan_leaderboard.csv",
                        mime='text/csv',
                        key='dl_scan_leaderboard_csv',
                        width='stretch',
                    )

            chosen_idx = candidate_options.index(selected_candidate_label)
            chosen_candidate = scan_res['candidates'][chosen_idx]
            active_data = chosen_candidate['data']
            active_result = chosen_candidate['workflow']

            if active_result['risk']['passed'] and active_result.get('report') is None:
                with st.spinner(f"Writing the report for {active_result['ticker']}…"):
                    ensure_suggestion_report(
                        df=active_data,
                        workflow_result=active_result,
                        bankroll=bankroll,
                        policy=policy,
                        llm_config=llm_cfg,
                    )

            st.divider()
            render_candidate_decision_workspace(
                data=active_data,
                result=active_result,
                bankroll=bankroll,
                policy=policy,
            )
    elif active_data is not None and active_result is not None:
        render_candidate_decision_workspace(
            data=active_data,
            result=active_result,
            bankroll=bankroll,
            policy=policy,
        )

with tab_backtest:
    if active_data is not None and active_result is not None:
        render_backtest_lab_tab(
            data=active_data,
            result=active_result,
            bankroll=bankroll,
            policy=policy,
        )
    else:
        st.info('Pick a stock in the **Discover** tab first.')

@st.cache_data(ttl=900, show_spinner=False)
def _cached_recent_bars(symbols: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    return download_recent_bars(list(symbols))


with tab_portfolio:
    held = {p['ticker'] for p in cash_ledger['open_positions'] + cash_ledger['closed_positions']}
    to_fetch = (held | {BENCHMARK_SYMBOL}) - known_bars_map.keys() if held else set()
    portfolio_state = evaluate_paper_portfolio(
        starting_bankroll=bankroll,
        bars_by_ticker={**_cached_recent_bars(tuple(sorted(to_fetch))), **known_bars_map},
    )
    render_paper_portfolio_tab(portfolio_state, policy)

with tab_monitor:
    render_monitor_and_logs_tab(active_result)
