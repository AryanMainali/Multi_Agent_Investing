"""Streamlit app: clean 4-tab layout for onboarding, S&P 100/500 discovery,
concise side-by-side trade plan & manual decision card, multi-strategy backtesting,
live paper portfolio vs. SPY benchmark, and System Monitor scorecard & logs.

Core Design Rule: Agents only suggest. Humans decide and trade manually.
"""
import pandas as pd
import streamlit as st
from agents.risk_agent import RiskPolicy, get_risk_policy
from core.backtest import compare_strategies
from core.exports import (
    build_portfolio_report_markdown,
    build_suggestion_report_markdown,
    dataframe_to_csv_bytes,
)
from core.llm import LLMConfig
from core.portfolio import evaluate_paper_portfolio, get_paper_cash_summary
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
from core.workflow import ensure_suggestion_report, run_suggestion_workflow

st.set_page_config(page_title='Stock Multi-Agent Lab', page_icon='📈', layout='wide')

RISK_OPTIONS = [
    'Low (Conservative)',
    'Medium (Moderate)',
    'High (Aggressive)',
    'Custom',
]

RISK_DESCRIPTIONS = {
    'Low (Conservative)': '10% max alloc · 0.5% risk/trade · 4% stop · 2% max portfolio heat · max 1 stock/sector',
    'Medium (Moderate)': '20% max alloc · 1.0% risk/trade · 5% stop · 4% max portfolio heat · max 2 stocks/sector',
    'High (Aggressive)': '35% max alloc · 2.5% risk/trade · 7% stop · 8% max portfolio heat · max 3 stocks/sector',
    'Custom': 'Define your own position allocation, per-trade risk, stop-loss, portfolio heat, and sector cap',
}

SCAN_SCOPE_LABELS = [
    'S&P 100',
    'S&P 500',
]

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
    st.subheader(f"Candidate Brief — {ticker}{title_suffix}")

    meta_badges = [f"**Sector:** {sector_name}"]
    if industry_name:
        meta_badges.append(f"**Industry:** {industry_name}")
    if isinstance(fund.get('marketCap'), (int, float)):
        meta_badges.append(f"**Market Cap:** {_fmt_compact_dollars(fund['marketCap'])}")
    st.caption(' · '.join(meta_badges))
    if company_summary:
        st.markdown(f"*{company_summary}*")

    if result['outcome'] == 'SUGGESTION_READY':
        headline_str = (
            result['report']['headline']
            if result.get('report') is not None
            else (
                f"Suggest Paper Long {ticker}: up to {risk['shares']} share(s) "
                f"(${risk['notional']:,.2f}) | Stop ${risk['stop_price']:,.2f}"
            )
        )
        st.success(f'Risk Gate PASSED — {headline_str}')
    else:
        st.warning(f'Risk Gate DROPPED {ticker} — Rejected before report generation and logged to SQLite.')

    left_col, right_col = st.columns([1.45, 1.0], gap='large')

    with left_col:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric('Last Close', f"${mkt['price']:.2f}", f"{mkt['momentum_20_pct']:+.1f}% (20d)")
        k2.metric('Conviction', f"{strat['conviction_score']:+d} / 5", strat['action'])
        k3.metric('Research', res['sentiment'], f"{res['sentiment_score']:+.2f}")
        if isinstance(ml_f, dict) and ml_f.get('available'):
            k4.metric(f"{ml_f['horizon_days']}d ML P(Up)", f"{ml_f['p_up']:.0%}", f"Acc {ml_f['backtest_accuracy']:.0%}")
        else:
            k4.metric('Monitor', mon['status'])

        chart = data[['Close', 'SMA_FAST', 'SMA_SLOW']].tail(140).rename(
            columns={'SMA_FAST': 'SMA 20', 'SMA_SLOW': 'SMA 50'}
        )
        st.line_chart(chart, height=250)

        with st.container(border=True):
            cal = res.get('calendar') or {}
            cal_badges = []
            if cal.get('next_earnings_date'):
                cal_badges.append(f"**Next Earnings:** `{cal['next_earnings_date']}` ({cal['days_to_earnings']}d)")
            if cal.get('ex_dividend_date'):
                cal_badges.append(f"**Ex-Dividend:** `{cal['ex_dividend_date']}` ({cal['days_to_ex_dividend']}d)")

            if gate_passed:
                st.markdown('**Why This Surfaced & Key Watchpoints**')
                if cal_badges:
                    st.caption(' · '.join(cal_badges))
                for item in strat.get('rationale', [])[:3]:
                    st.markdown(f"- {item}")
                if res.get('catalysts'):
                    st.markdown(f"- **Top Catalyst:** {res['catalysts'][0]}")
                if res.get('risks'):
                    st.markdown(f"- **Primary Risk:** {res['risks'][0]}")
                st.markdown(
                    f"- **What Would Prove It Wrong:** A drop to/below **${risk['stop_price']:,.2f}**, "
                    f"an exit signal from **{strat['strategy_name']}**, or a high-severity adverse news event."
                )
            else:
                st.markdown('**Why the Risk Gate Dropped This Candidate**')
                if cal_badges:
                    st.caption(' · '.join(cal_badges))
                for reason_item in risk['drop_reasons']:
                    st.markdown(f"- {reason_item}")
                st.caption('Automatically recorded in `dropped_ideas` inside `outputs/decisions.db`.')

    with right_col:
        with st.container(border=True):
            st.markdown('#### Trade Plan & Manual Decision')
            st.caption('Agents only suggest — humans decide and trade manually. Never places broker orders.')

            p_left, p_right = st.columns(2)
            p_left.metric('Suggested Max Shares', f"{risk['shares']} sh", f"${risk['notional']:,.2f} notional", delta_color='off')
            p_right.metric(
                f"Stop-Loss ({risk['stop_loss_pct']:g}%)",
                f"${risk['stop_price']:,.2f}",
                f"${risk['nominal_risk']:,.2f} max risk",
                delta_color='off',
            )
            p_left2, p_right2 = st.columns(2)
            p_left2.metric('2R Reference Target', f"${risk['target_price']:,.2f}", f"{risk['reward_risk_ratio']}x R/R", delta_color='off')
            p_right2.metric(
                'Heat After Trade',
                f"{risk['projected_portfolio_heat_pct']:.2f}%",
                f"Cap {policy.max_portfolio_heat * 100:g}% · {risk['sector']} ({risk['sector_open_count']}/{policy.max_positions_per_sector})",
                delta_color='off',
            )

            st.divider()
            max_shares = max(1, int(risk['shares']))
            shares_to_record = st.number_input(
                'Paper shares to open (capped by Risk Gate)',
                min_value=1,
                max_value=max_shares,
                value=max_shares,
                step=1,
                disabled=not gate_passed,
            )
            reason = st.text_input('Decision note (optional)', max_chars=250, placeholder='e.g. Clean breakout with low heat')

            formatted_reason = (
                f"[{strat['strategy_name']}] {reason}".strip()
                if reason
                else f"[{strat['strategy_name']}]"
            )

            btn_col1, btn_col2 = st.columns(2)
            if btn_col1.button(
                'Act Manually (Log Paper Approval)',
                type='primary',
                disabled=not gate_passed,
                width='stretch',
                help='Opens a tracked paper position in local SQLite and logs your manual decision.',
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
                        f"Opened paper position: {int(shares_to_record)} share(s) of {ticker} "
                        f"({risk['sector']}) @ ${mkt['price']:.2f} (Stop ${risk['stop_price']:.2f})."
                    )
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

            if btn_col2.button('Skip / Reject Idea', width='stretch'):
                save_decision(ticker, source, 'SKIP_IDEA', mkt['price'], formatted_reason)
                st.success('Skip / rejection logged in SQLite.')

            dossier_md = build_suggestion_report_markdown(result, None, bankroll, policy)
            st.download_button(
                f'Download {ticker} Dossier (.md)',
                data=dossier_md.encode('utf-8'),
                file_name=f"{ticker}_suggestion_dossier_{result['as_of']}.md",
                mime='text/markdown',
                key=f'dl_dossier_quick_{ticker}',
                width='stretch',
            )

    with st.expander(f'Inspect Full AI Report & Upstream Agent Details ({ticker})', expanded=False):
        insp_rep, insp_mkt, insp_res, insp_strat, insp_risk = st.tabs([
            'Full Plain-English Report',
            'Market Data',
            'Research & News',
            'Strategy & ML Votes',
            'Risk Gate Checks',
        ])

        with insp_rep:
            if result['report'] is not None:
                st.markdown(result['report']['markdown_report'])
                st.caption(f"Generator mode: {result['report']['ai_mode']} | Monitor status: {mon['status']}")
            else:
                st.info('No Report (AI) brief was generated because the candidate was rejected by the Risk Gate.')

        with insp_mkt:
            st.caption(f"Validated **{len(data)}** daily OHLCV bars from Yahoo Finance through **{result['as_of']}**.")
            mkt_rows = [
                {'Metric': 'Last Close', 'Value': f"${mkt['price']:,.2f}"},
                {'Metric': '20-Day / 50-Day SMA', 'Value': f"${mkt['sma_20']:,.2f} / ${mkt['sma_50']:,.2f}"},
                {'Metric': 'Trend Regime', 'Value': f"{mkt['trend']} (prev: {mkt['previous_trend']})"},
                {
                    'Metric': 'Crossover Today',
                    'Value': 'Bullish Cross Up' if mkt['cross_up_today'] else ('Bearish Cross Down' if mkt['cross_down_today'] else 'None'),
                },
                {'Metric': '20-Day Momentum', 'Value': f"{mkt['momentum_20_pct']:+.2f}%"},
                {'Metric': '20-Day Annualized Volatility', 'Value': f"{mkt['volatility_20_pct']:.2f}%"},
                {
                    'Metric': 'Relative Volume (vs. 20d Avg)',
                    'Value': f"{mkt['volume_ratio']:.2f}x ({'Strong' if mkt['passes_volume_filter'] else 'Light'})",
                },
            ]
            st.dataframe(pd.DataFrame(mkt_rows), width='stretch', hide_index=True)

        with insp_res:
            fund = res.get('fundamentals') or {}
            if fund.get('companySummary'):
                st.markdown(f"**Company Overview:** {fund['companySummary']}")
            st.write(res['summary'])

            if fund:
                st.markdown('**Company Fundamentals**')
                fund_rows = []
                comp_label = fund.get('companyName') or fund.get('shortName')
                if comp_label:
                    fund_rows.append({'Field': 'Company Name', 'Value': str(comp_label)})
                if fund.get('sector'):
                    fund_rows.append({'Field': 'Sector', 'Value': str(fund['sector'])})
                if fund.get('industry'):
                    fund_rows.append({'Field': 'Industry', 'Value': str(fund['industry'])})
                if isinstance(fund.get('marketCap'), (int, float)):
                    fund_rows.append({'Field': 'Market Cap', 'Value': _fmt_compact_dollars(fund['marketCap'])})
                if isinstance(fund.get('trailingPE'), (int, float)):
                    fwd_str = f" (Forward {fund['forwardPE']:.1f}x)" if isinstance(fund.get('forwardPE'), (int, float)) else ''
                    fund_rows.append({'Field': 'P/E Ratio (Trailing)', 'Value': f"{fund['trailingPE']:.2f}x{fwd_str}"})
                if isinstance(fund.get('beta'), (int, float)):
                    fund_rows.append({'Field': 'Beta', 'Value': f"{fund['beta']:.2f}"})
                if isinstance(fund.get('fiftyTwoWeekLow'), (int, float)) and isinstance(fund.get('fiftyTwoWeekHigh'), (int, float)):
                    fund_rows.append({
                        'Field': '52-Week Range',
                        'Value': f"${fund['fiftyTwoWeekLow']:,.2f} – ${fund['fiftyTwoWeekHigh']:,.2f}",
                    })
                if fund_rows:
                    st.dataframe(pd.DataFrame(fund_rows), width='stretch', hide_index=True)

            cal_info = res.get('calendar') or {}
            if cal_info.get('next_earnings_date') or cal_info.get('ex_dividend_date'):
                st.markdown('**Corporate Calendar (Earnings & Dividends)**')
                cal_rows = []
                if cal_info.get('next_earnings_date'):
                    win_end = f" to {cal_info['earnings_window_end']}" if cal_info.get('earnings_window_end') else ''
                    cal_rows.append({
                        'Event': 'Next Earnings Date',
                        'Schedule': f"{cal_info['next_earnings_date']}{win_end} ({cal_info['days_to_earnings']} days away)",
                    })
                if cal_info.get('eps_estimate_avg') is not None:
                    cal_rows.append({'Event': 'Consensus EPS Estimate', 'Schedule': f"${cal_info['eps_estimate_avg']:.2f}"})
                if cal_info.get('revenue_estimate_avg') is not None:
                    cal_rows.append({'Event': 'Consensus Revenue Estimate', 'Schedule': _fmt_compact_dollars(cal_info['revenue_estimate_avg'])})
                if cal_info.get('ex_dividend_date'):
                    cal_rows.append({
                        'Event': 'Ex-Dividend Date',
                        'Schedule': f"{cal_info['ex_dividend_date']} ({cal_info['days_to_ex_dividend']} days away)",
                    })
                if cal_info.get('dividend_date'):
                    cal_rows.append({'Event': 'Dividend Pay Date', 'Schedule': str(cal_info['dividend_date'])})
                st.dataframe(pd.DataFrame(cal_rows), width='stretch', hide_index=True)

            if res.get('event_flags'):
                st.markdown('**Structured News Event Flags**')
                clean_flags = [
                    {
                        'Category': str(f['kind']).replace('_', ' ').title(),
                        'Severity': str(f['severity']).upper(),
                        'Risk Impact': 'Adverse' if f.get('adverse') else 'Neutral / Routine',
                        'Headline Summary': f['summary'],
                    }
                    for f in res['event_flags']
                ]
                st.dataframe(pd.DataFrame(clean_flags), width='stretch', hide_index=True)

            if res['headlines']:
                st.markdown('**Recent Headlines**')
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
                    f"Walk-Forward {ml_f['horizon_days']}d Logistic Model: P(up) = **{ml_f['p_up']:.1%}**, "
                    f"held-out accuracy = **{ml_f['backtest_accuracy']:.1%}** over {ml_f['test_window']} bars "
                    f"({ml_f['train_samples']} training rows)."
                )
            clean_votes = [
                {
                    'Strategy': v['strategy_name'],
                    'Current Stance': str(v['stance']).replace('_', ' ').title(),
                    'Fresh Entry Today': 'Yes' if v['entry_signal_today'] else 'No',
                    'Exit Signal Today': 'Yes' if v['exit_signal_today'] else 'No',
                }
                for v in strat['strategy_votes'].values()
            ]
            st.dataframe(pd.DataFrame(clean_votes), width='stretch', hide_index=True)

        with insp_risk:
            clean_checks = [
                {
                    'Risk Rule': c['check'],
                    'Result': 'PASS' if c['passed'] else 'BLOCKED',
                    'Details': c['detail'],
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
    st.subheader(f'Multi-Strategy Historical Backtest — {ticker}')
    st.caption(
        f"Next-day opening fills | Active strategies enforce your risk profile "
        f"(max {policy.max_allocation * 100:g}% alloc, {policy.max_risk_fraction * 100:g}% risk/trade, "
        f"{policy.stop_loss_fraction * 100:g}% protective stop) | Whole shares | 10 bps fee & 5 bps slippage"
    )

    selected_names = st.multiselect(
        'Strategies compared',
        options=ALL_STRATEGY_NAMES,
        default=ALL_STRATEGY_NAMES,
    )

    if not selected_names:
        st.warning('Select at least one strategy above to run historical backtests.')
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
        'Top Return Strategy',
        str(best_return_row['Strategy']),
        f"{best_return_row['Return (%)']:+.2f}% (${best_return_row['Ending Equity ($)']:,.2f})",
    )
    k2.metric(
        'Best Sharpe Ratio',
        str(best_sharpe_row['Strategy']),
        f"Sharpe {best_sharpe_row['Sharpe']:.3f}",
    )
    k3.metric(
        'Lowest Max Drawdown',
        str(lowest_dd_row['Strategy']),
        f"-{lowest_dd_row['Max Drawdown (%)']:.2f}%",
        delta_color='off',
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
        f'Download Full {ticker} Dossier + Backtests (.md)',
        data=full_dossier_md.encode('utf-8'),
        file_name=f"{ticker}_full_dossier_{result['as_of']}.md",
        mime='text/markdown',
        key=f'dl_full_dossier_{ticker}',
        width='stretch',
    )
    exp_c2.download_button(
        f'Download {ticker} Strategy Comparison (.csv)',
        data=dataframe_to_csv_bytes(summary_df),
        file_name=f"{ticker}_strategy_comparison_{result['as_of']}.csv",
        mime='text/csv',
        key=f'dl_bt_summary_{ticker}',
        width='stretch',
    )

    with st.expander('Inspect Single Strategy Trade Log & Strategy Rules', expanded=False):
        inspect_name = st.selectbox('Choose a strategy to inspect', options=selected_names)
        inspect_key = NAME_TO_STRATEGY_KEY[inspect_name]
        inspect_spec = STRATEGIES[inspect_key]
        bt = results_by_key[inspect_key]
        m = bt.metrics

        st.caption(f"**{inspect_spec.name}** ({inspect_spec.category}): {inspect_spec.description}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric('Ending Equity', f"${m['ending_equity']:,.2f}", f"{m['strategy_return_pct']:+.2f}%")
        c2.metric('Price Buy & Hold', f"{m['price_buy_hold_pct']:+.2f}%")
        c3.metric('Max Drawdown', f"{m['max_drawdown_pct']:.2f}%")
        c4.metric('Closed Trades', str(m['closed_trades']))

        if bt.trades.empty:
            st.info('No trades triggered for this strategy in this historical window.')
        else:
            st.dataframe(bt.trades, width='stretch', hide_index=True)
            st.download_button(
                f'Download {inspect_spec.name} Trade Log (.csv)',
                data=dataframe_to_csv_bytes(bt.trades),
                file_name=f'{ticker}_{inspect_key}_trades.csv',
                mime='text/csv',
                key=f'dl_trades_{ticker}_{inspect_key}',
            )


def render_paper_portfolio_tab(portfolio: dict, policy: RiskPolicy) -> None:
    """Clean live paper portfolio view: active positions & SPY benchmark up front, history/exports tucked neatly."""
    st.subheader('Live Paper Portfolio & SPY Benchmark')
    st.caption(
        'Marks manually opened paper positions to real Yahoo Finance closes. '
        'Advisory alerts notify you when a stop, target, or strategy exit is reached — positions are NEVER auto-closed.'
    )

    max_heat_dollars = portfolio['starting_bankroll'] * policy.max_portfolio_heat
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric(
        'Total Paper Equity',
        f"${portfolio['total_equity']:,.2f}",
        f"{portfolio['total_return_pct']:+.2f}%",
    )
    p2.metric(
        'Available Cash',
        f"${portfolio['available_cash']:,.2f}",
        f"Invested: ${portfolio['open_cost_basis']:,.2f}",
        delta_color='off',
    )
    p3.metric(
        'Portfolio Heat',
        f"{portfolio['open_portfolio_heat_pct']:.2f}% / {policy.max_portfolio_heat * 100:g}%",
        f"${portfolio['open_portfolio_risk']:,.2f} / ${max_heat_dollars:,.2f}",
        delta_color='off',
    )
    p4.metric('Unrealized P&L', f"${portfolio['unrealized_pnl']:+,.2f}")
    p5.metric('Realized P&L', f"${portfolio['realized_pnl']:+,.2f}")

    for alert in portfolio['alerts']:
        if alert['severity'] == 'HIGH':
            st.error(alert['message'])
        elif alert['severity'] == 'WARN':
            st.warning(alert['message'])
        else:
            st.info(alert['message'])

    open_pos = portfolio['open_positions']
    if not open_pos:
        st.info('No open paper positions yet. Approve a Risk-Gate-passing candidate in **Discover & Decide** to open one.')
    else:
        st.markdown('#### Open Paper Positions')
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
                'Advisory Status': p['alert_status'],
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
            st.markdown('**Manually Close an Open Paper Position**')
            pos_labels = [
                f"#{p['id']} {p['ticker']} ({p['sector']}) — {p['shares']} sh "
                f"(Entry ${p['entry_price']:.2f} → Current ${p['current_price']:.2f} | {p['alert_status']})"
                for p in open_pos
            ]
            c_sel, c_px, c_note, c_btn = st.columns([2.2, 1.0, 1.6, 1.1])
            with c_sel:
                chosen_pos_label = st.selectbox('Position', options=pos_labels)
            chosen_pos = open_pos[pos_labels.index(chosen_pos_label)]
            with c_px:
                manual_exit_price = st.number_input(
                    'Exit fill ($)',
                    min_value=0.01,
                    value=float(chosen_pos['current_price']),
                    step=0.10,
                    format='%.2f',
                )
            with c_note:
                close_reason = st.text_input('Exit note (optional)', max_chars=200)
            with c_btn:
                st.write('')
                if st.button('Close Selected Paper Position', type='primary', width='stretch'):
                    closed_summary = close_paper_position(
                        position_id=chosen_pos['id'],
                        exit_price=float(manual_exit_price),
                        close_note=close_reason,
                    )
                    st.session_state.scan_cache.clear()
                    st.session_state.single_cache.clear()
                    st.session_state.flash_success = (
                        f"Closed {closed_summary['shares']} share(s) of {closed_summary['ticker']} "
                        f"@ ${closed_summary['exit_price']:.2f} | Realized P&L: ${closed_summary['realized_pnl']:+,.2f}."
                    )
                    st.rerun()

    bench = portfolio.get('spy_benchmark', {})
    st.markdown('#### Performance vs. SPY Benchmark')
    if bench.get('available'):
        b1, b2, b3 = st.columns(3)
        b1.metric('Paper Portfolio Return', f"{portfolio['total_return_pct']:+.2f}%", f"${portfolio['total_equity']:,.2f}")
        b2.metric(f"SPY Return (Since {bench['inception_date']})", f"{bench['spy_return_pct']:+.2f}%", f"${bench['spy_ending_equity']:,.2f}")
        b3.metric(
            'Alpha vs. SPY',
            f"{bench['alpha_vs_spy_pct']:+.2f}%",
            'Outperforming SPY' if bench['alpha_vs_spy_pct'] >= 0 else 'Trailing SPY',
        )
        if len(bench['curve_df']) >= 2:
            st.line_chart(bench['curve_df'], height=260)
        else:
            st.caption(f"Inception started on {bench['inception_date']}. Multi-day curves vs. SPY plot automatically as new daily bars close.")
    else:
        st.caption('Open your first paper position to track your live equity curve and alpha against SPY.')

    with st.expander('Sector Exposure, Closed Trades & Portfolio Exports', expanded=False):
        if portfolio['sector_breakdown']:
            st.markdown(f"**Sector Concentration (Max {policy.max_positions_per_sector} / Sector)**")
            st.dataframe(pd.DataFrame(portfolio['sector_breakdown']), width='stretch', hide_index=True)

        closed_pos = portfolio['closed_positions']
        st.markdown('**Closed Paper Positions**')
        if closed_pos:
            st.dataframe(pd.DataFrame(closed_pos), width='stretch', hide_index=True)
        else:
            st.caption('No closed paper positions recorded yet.')

        port_report_md = build_portfolio_report_markdown(portfolio, policy)
        dl1, dl2, dl3 = st.columns(3)
        dl1.download_button(
            'Download Portfolio Report (.md)',
            data=port_report_md.encode('utf-8'),
            file_name='paper_portfolio_report.md',
            mime='text/markdown',
            key='dl_port_md',
            width='stretch',
        )
        if open_pos:
            dl2.download_button(
                'Download Open Positions (.csv)',
                data=dataframe_to_csv_bytes(pd.DataFrame(open_pos)),
                file_name='open_paper_positions.csv',
                mime='text/csv',
                key='dl_open_pos_csv',
                width='stretch',
            )
        if closed_pos:
            dl3.download_button(
                'Download Closed Trades (.csv)',
                data=dataframe_to_csv_bytes(pd.DataFrame(closed_pos)),
                file_name='closed_paper_positions.csv',
                mime='text/csv',
                key='dl_closed_pos_csv',
                width='stretch',
            )


def render_monitor_and_logs_tab(result: dict | None) -> None:
    """Dedicated home for [6. Monitor Agent], heartbeats, retrospective scorecard, and SQLite audit logs."""
    st.subheader('System Monitor, Scorecard & Audit Logs')
    st.caption(
        'Independent oversight across all 6 stages: checks agent heartbeats, scores both Approved and '
        'Risk-Rejected proposals after their forward horizon passes, and logs every decision.'
    )

    top_left, top_right = st.columns(2, gap='large')

    with top_left:
        st.markdown('#### Retrospective Idea Scorecard')
        scorecard_df = get_idea_scorecard()
        if not scorecard_df.empty:
            st.dataframe(scorecard_df, width='stretch', hide_index=True)
        else:
            st.info(
                'Proposals (both Approved and Risk-Rejected) are automatically scored once their 5-trading-day '
                'horizon passes so you can test whether hit rates beat 50% and whether Risk filters effectively.'
            )

        if result is not None:
            mon = result['monitor']
            st.markdown(f"#### Active Candidate Stage Audit ({result['ticker']}: `{mon['status']}`)")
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
                    'Verification Details': ' · '.join(summary_bits),
                })
            st.dataframe(pd.DataFrame(checks_rows), width='stretch', hide_index=True)

    with top_right:
        st.markdown('#### Agent Pipeline Heartbeats')
        beats = list_heartbeats()
        if beats:
            clean_beats = [
                {
                    'Agent': str(b['agent']).replace('_', ' ').title(),
                    'Status': str(b['status']).upper(),
                    'Last Run (UTC)': str(b['last_run_utc'])[:19].replace('T', ' '),
                    'Latest Activity': b['detail'],
                }
                for b in beats
            ]
            st.dataframe(pd.DataFrame(clean_beats), width='stretch', hide_index=True)
        else:
            st.caption('No agent heartbeats recorded yet.')

    st.divider()
    log_tab_dec, log_tab_drop, log_tab_mon = st.tabs([
        'Human Decisions',
        'Dropped Ideas (Risk Gate)',
        'Workflow Audits',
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
            st.caption('No manual decisions logged yet.')

    with log_tab_drop:
        dropped = list_dropped_ideas()
        if dropped:
            st.dataframe(
                pd.DataFrame(
                    dropped,
                    columns=['UTC time', 'Ticker', 'Strategy', 'Price', 'Conviction', 'Drop Reasons', 'Monitor Status'],
                ),
                width='stretch',
                hide_index=True,
            )
        else:
            st.caption('No Risk-Gate dropped ideas logged yet.')

    with log_tab_mon:
        audits = list_workflow_audits()
        if audits:
            st.dataframe(
                pd.DataFrame(
                    audits,
                    columns=['UTC time', 'Ticker', 'Strategy', 'Outcome', 'Monitor Status', 'Warnings', 'Headline'],
                ),
                width='stretch',
                hide_index=True,
            )
        else:
            st.caption('No workflow audits logged yet.')


# --- Session Initialization & Onboarding ---
if 'onboarding_complete' not in st.session_state:
    st.session_state.onboarding_complete = False
if 'scan_cache' not in st.session_state:
    st.session_state.scan_cache = {}
if 'single_cache' not in st.session_state:
    st.session_state.single_cache = {}

if not st.session_state.onboarding_complete:
    st.title('Multi-Agent Stock Analysis Lab')
    st.caption('Agents only suggest — humans decide and trade manually | Real Yahoo Finance data only | NO brokerage orders')
    st.divider()

    st.subheader('Welcome! Set up your paper trading profile')
    st.write(
        'Enter your starting paper trading capital and risk tolerance. '
        'Our agents will automatically scan S&P stocks to find diversified candidates that fit your exact budget, portfolio heat, and sector rules.'
    )

    default_bankroll = float(st.session_state.get('bankroll', 10000.0))
    default_choice = st.session_state.get('risk_label', 'Medium (Moderate)')
    default_index = RISK_OPTIONS.index(default_choice) if default_choice in RISK_OPTIONS else 1
    default_scope_idx = 0 if st.session_state.get('scan_scope', 'sp100') == 'sp100' else 1

    col_amount, col_scope = st.columns([2, 1])
    with col_amount:
        input_bankroll = st.number_input(
            'Paper trading amount ($)',
            min_value=100.0,
            max_value=10_000_000.0,
            value=default_bankroll,
            step=500.0,
            format='%.2f',
        )
    with col_scope:
        input_scope_label = st.selectbox(
            'Market scan universe',
            options=SCAN_SCOPE_LABELS,
            index=default_scope_idx,
            help='Choose S&P 100 liquid leaders or all ~500 S&P 500 stocks.',
        )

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
                'Max position allocation (%)',
                min_value=5.0,
                max_value=100.0,
                value=round(prev_policy.max_allocation * 100, 1),
                step=1.0,
            )
        with c_risk:
            custom_risk = st.slider(
                'Max risk per trade (%)',
                min_value=0.1,
                max_value=10.0,
                value=round(prev_policy.max_risk_fraction * 100, 1),
                step=0.1,
            )
        with c_stop:
            custom_stop = st.slider(
                'Protective stop-loss (%)',
                min_value=1.0,
                max_value=25.0,
                value=round(prev_policy.stop_loss_fraction * 100, 1),
                step=0.5,
            )
        with c_heat:
            custom_heat = st.slider(
                'Max portfolio heat (%)',
                min_value=0.5,
                max_value=25.0,
                value=round(prev_policy.max_portfolio_heat * 100, 1),
                step=0.5,
            )
        with c_sec:
            custom_sector_cap = st.slider(
                'Max stocks / sector',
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
    p1.metric('Max Position Size', f"${input_bankroll * preview_policy.max_allocation:,.2f}", f"{preview_policy.max_allocation * 100:g}% of portfolio")
    p2.metric('Max Risk / Trade', f"${input_bankroll * preview_policy.max_risk_fraction:,.2f}", f"{preview_policy.max_risk_fraction * 100:g}% of portfolio")
    p3.metric('Max Portfolio Heat', f"${input_bankroll * preview_policy.max_portfolio_heat:,.2f}", f"{preview_policy.max_portfolio_heat * 100:g}% combined risk")
    p4.metric('Sector Limit', f"{preview_policy.max_positions_per_sector} stock(s)", 'Max per sector')
    p5.metric('Protective Stop', f"{preview_policy.stop_loss_fraction * 100:g}%", 'Below entry fill')

    if st.button('Scan Market & Start Paper Trading', type='primary'):
        st.session_state.bankroll = float(input_bankroll)
        st.session_state.risk_label = risk_choice
        st.session_state.risk_policy = preview_policy
        st.session_state.scan_scope = 'sp100' if input_scope_label.startswith('S&P 100') else 'sp500'
        st.session_state.onboarding_complete = True
        st.rerun()

    st.stop()


# --- Main Dashboard (Slim Sidebar + 4 Clean Top-Level Tabs) ---
bankroll: float = st.session_state.bankroll
policy: RiskPolicy = st.session_state.risk_policy
risk_label: str = st.session_state.risk_label
cash_ledger = get_paper_cash_summary(starting_bankroll=bankroll)
open_count = len(cash_ledger['open_positions'])

with st.sidebar:
    st.markdown('### Discovery')
    discovery_mode = st.radio(
        'Stock discovery mode',
        ['Automatic S&P Market Scan', 'Manual Ticker Lookup'],
        index=0,
    )

    if discovery_mode == 'Automatic S&P Market Scan':
        curr_scope_idx = 0 if st.session_state.get('scan_scope', 'sp100') == 'sp100' else 1
        scope_choice = st.radio('S&P scan scope', SCAN_SCOPE_LABELS, index=curr_scope_idx)
        active_scope = 'sp100' if scope_choice.startswith('S&P 100') else 'sp500'
        st.session_state.scan_scope = active_scope
        if st.button('Refresh Market Scan', width='stretch'):
            st.session_state.scan_cache.clear()
            st.rerun()
    else:
        manual_symbol = st.text_input(
            'Stock ticker (Yahoo Finance)',
            value=st.session_state.get('manual_ticker', 'AAPL'),
        ).upper().strip()
        if manual_symbol:
            st.session_state.manual_ticker = manual_symbol

    st.divider()
    st.markdown(
        f"**Cash:** `${cash_ledger['available_cash']:,.0f}` / `${bankroll:,.0f}`  \n"
        f"**Heat:** `{cash_ledger['open_portfolio_heat_pct']:.1f}%` / `{policy.max_portfolio_heat * 100:g}%` · "
        f"**Open:** `{open_count}`"
    )

    with st.expander('Strategy & Window', expanded=False):
        primary_strategy_name = st.selectbox('Primary workflow strategy', ACTIVE_STRATEGY_NAMES, index=0)
        primary_strategy_key = NAME_TO_STRATEGY_KEY[primary_strategy_name]
        history_period = st.selectbox('History window', ['6mo', '1y', '2y', '5y'], index=2)

    with st.expander('Risk & Account Controls', expanded=False):
        st.caption(
            f"**{risk_label}**  \n"
            f"Max alloc {policy.max_allocation * 100:g}% · Risk/trade {policy.max_risk_fraction * 100:g}% · "
            f"Stop {policy.stop_loss_fraction * 100:g}% · Max {policy.max_positions_per_sector}/sector"
        )
        if st.button('Change Paper Amount / Risk', width='stretch'):
            st.session_state.onboarding_complete = False
            st.rerun()
        if cash_ledger['open_positions'] or cash_ledger['closed_positions']:
            if st.button('Reset Paper Positions', width='stretch'):
                clear_paper_positions()
                st.session_state.scan_cache.clear()
                st.session_state.single_cache.clear()
                st.rerun()

    with st.expander('AI Settings', expanded=False):
        provider_label = st.selectbox(
            'AI mode',
            ['Auto (env key or built-in)', 'OpenAI', 'Anthropic', 'Google Gemini', 'Built-in Synthesis Only'],
            index=0,
        )
        provider_map = {
            'Auto (env key or built-in)': 'auto',
            'OpenAI': 'openai',
            'Anthropic': 'anthropic',
            'Google Gemini': 'gemini',
            'Built-in Synthesis Only': 'none',
        }
        chosen_provider = provider_map[provider_label]
        user_api_key = ''
        if chosen_provider in ('openai', 'anthropic', 'gemini'):
            user_api_key = st.text_input('API key (session only)', type='password')
        llm_cfg = LLMConfig(provider=chosen_provider, api_key=user_api_key or None)


st.title('Multi-Agent Stock Analysis Lab')
st.caption(
    f"Agents only suggest — humans decide manually · "
    f"Available Cash: **${cash_ledger['available_cash']:,.2f}** · "
    f"Portfolio Heat: **{cash_ledger['open_portfolio_heat_pct']:.2f}% / {policy.max_portfolio_heat * 100:g}%** · "
    f"Risk Profile: **{risk_label}**"
)

if st.session_state.get('flash_success'):
    st.success(st.session_state.pop('flash_success'))


# Resolve active scan or manual candidate once so all 4 tabs share it cleanly
known_bars_map: dict[str, pd.DataFrame] = {}
active_data: pd.DataFrame | None = None
active_result: dict | None = None
scan_res: dict | None = None

if discovery_mode == 'Automatic S&P Market Scan':
    scan_key = (
        st.session_state.scan_scope,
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
        prog_bar = st.progress(0.0, text='Initializing S&P market scan...')

        def _update_prog(done: int, total: int, msg: str) -> None:
            frac = min(1.0, max(0.0, done / max(total, 1)))
            prog_bar.progress(frac, text=msg)

        try:
            scan_res_loaded = scan_market_and_suggest(
                scope=st.session_state.scan_scope,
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
            st.error(f'Market scan failed: {exc}')
            st.info('Check your internet connection and Yahoo Finance availability, or try refreshing.')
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
            with st.spinner(f'Running 6-agent suggestion workflow for {ticker}...'):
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
            st.error(f"Unable to load real market history for '{ticker}': {exc}")
            st.info('Verify your internet connection and check that the ticker symbol exists on Yahoo Finance (e.g. AAPL, MSFT, NVDA, SPY).')
            st.stop()

    active_data, active_result = st.session_state.single_cache[single_key]
    known_bars_map[ticker] = active_data


tab_discover, tab_backtest, tab_portfolio, tab_monitor = st.tabs([
    'Discover & Decide',
    'Backtest Lab',
    f'Paper Portfolio ({open_count} Open)',
    'System Monitor & Logs',
])

with tab_discover:
    if discovery_mode == 'Automatic S&P Market Scan' and scan_res is not None:
        scope_title = 'S&P 100' if scan_res['scope'] == 'sp100' else 'S&P 500'
        st.subheader(f'Market Scan Overview — {scope_title} Discovery Funnel')

        f1, f2, f3, f4 = st.columns(4)
        f1.metric('Universe Scanned', f"{scan_res['valid_data_count']} / {scan_res['universe_size']}")
        f2.metric('Affordable Fits', f"{scan_res['affordable_count']}", f"{scan_res.get('sector_blocked_count', 0)} at sector cap", delta_color='off')
        f3.metric('Shortlisted', f"{len(scan_res['candidates'])} diversified")
        f4.metric('Passed Risk Gate', f"{scan_res['passed_count']} ready", f"{scan_res['dropped_count']} dropped")

        if not scan_res['candidates']:
            st.warning(
                f"No new S&P stocks met whole-share affordability, portfolio heat "
                f"({cash_ledger['open_portfolio_heat_pct']:.2f}% / {policy.max_portfolio_heat * 100:g}%), "
                f"and sector caps under ${cash_ledger['available_cash']:,.2f} available cash."
            )
        else:
            st.dataframe(
                scan_res['shortlist_summary_df'],
                width='stretch',
                hide_index=True,
                column_config={
                    'Close ($)': st.column_config.NumberColumn(format='$%.2f'),
                    'Notional ($)': st.column_config.NumberColumn(format='$%.2f'),
                    'Stop ($)': st.column_config.NumberColumn(format='$%.2f'),
                },
            )

            sel_col, ldr_col = st.columns([2.2, 1.0])
            def _format_candidate_option(c: dict) -> str:
                wf = c['workflow']
                c_fund = wf['research'].get('fundamentals') or {}
                c_name = str(c_fund.get('companyName') or c_fund.get('shortName') or '').strip()
                c_sec = wf['risk']['sector']
                c_ind = str(c_fund.get('industry') or '').strip()
                sec_part = f"{c_sec} · {c_ind}" if c_ind else c_sec
                name_part = f" — {c_name}" if (c_name and c_name.upper() != c['ticker'].upper()) else ''
                status_part = 'PASSED' if wf['risk']['passed'] else 'DROPPED'
                return (
                    f"{c['ticker']}{name_part} ({sec_part}) — {status_part} "
                    f"(${wf['market']['price']:.2f} | Conviction {wf['strategy']['conviction_score']:+d}/5)"
                )

            candidate_options = [_format_candidate_option(c) for c in scan_res['candidates']]
            with sel_col:
                selected_candidate_label = st.selectbox(
                    'Select shortlisted candidate to review',
                    options=candidate_options,
                    index=0,
                )
            with ldr_col:
                with st.expander(f'Wider {scope_title} Leaderboard'):
                    st.dataframe(scan_res['leaderboard_df'].head(25), width='stretch', hide_index=True)
                    st.download_button(
                        f'Download {scope_title} Leaderboard (.csv)',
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
                with st.spinner(f"Generating AI suggestion report for {active_result['ticker']}..."):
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
        st.info('Select or scan an eligible stock in **Discover & Decide** to compare historical strategies.')

with tab_portfolio:
    portfolio_state = evaluate_paper_portfolio(
        starting_bankroll=bankroll,
        bars_by_ticker=known_bars_map,
    )
    render_paper_portfolio_tab(portfolio_state, policy)

with tab_monitor:
    render_monitor_and_logs_tab(active_result)
