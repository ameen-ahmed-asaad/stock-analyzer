"""Self-contained interactive HTML report (Plotly loaded from CDN)."""
from __future__ import annotations

import html
import os
from datetime import datetime

import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

PCT = {"Total Return", "CAGR", "Volatility", "Max Drawdown", "Exposure", "Win Rate", "Avg Trade",
       "OOS Return", "IS Return", "Market Return", "Stability", "Luck pct"}


def _fmt(k, v):
    if v is None:
        return "-"
    if k in PCT:
        return f"{v * 100:.1f}%"
    if k == "Final Equity":
        return f"${v:,.0f}"
    if isinstance(v, float):
        return f"{v:.2f}"
    return str(v)


def price_figure(ticker, ind, best=None, max_bars=1100):
    ind = ind.tail(max_bars)  # charts show recent ~3-4 years; backtests still use full history
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.46, 0.11, 0.14, 0.15, 0.14],
                        subplot_titles=(f"{ticker} price - recent years (click legend items to show channels)", "Volume",
                                        "RSI (14)", "MACD", "ADX (trend strength)"))
    fig.add_trace(go.Candlestick(x=ind.index, open=ind["Open"], high=ind["High"], low=ind["Low"],
                                 close=ind["Close"], name="Price", showlegend=False), 1, 1)
    for col, color in (("SMA50", "#f59e0b"), ("SMA200", "#8b5cf6")):
        fig.add_trace(go.Scatter(x=ind.index, y=ind[col], name=col, line=dict(width=1.4, color=color)), 1, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["BB_Upper"], name="BB Upper", line=dict(width=0.8, color="#94a3b8", dash="dot")), 1, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["BB_Lower"], name="BB Lower", line=dict(width=0.8, color="#94a3b8", dash="dot"),
                             fill="tonexty", fillcolor="rgba(148,163,184,0.08)"), 1, 1)
    for col, color, label in (("DC_Upper", "#0891b2", "Donchian"), ("DC_Lower", "#0891b2", "Donchian"),
                              ("KC_Upper", "#db2777", "Keltner"), ("KC_Lower", "#db2777", "Keltner")):
        if col in ind:
            fig.add_trace(go.Scatter(x=ind.index, y=ind[col], name=f"{label} channel", legendgroup=label,
                                     showlegend=col.endswith("Upper"), visible="legendonly",
                                     line=dict(width=1, color=color)), 1, 1)
    if best is not None:
        pos = best.position.reindex(ind.index)
        ch = pos.diff()
        buys, sells = ch[ch > 0].index, ch[ch < 0].index
        fig.add_trace(go.Scatter(x=buys, y=ind.loc[buys, "Low"] * 0.98, mode="markers", name=f"Buy ({best.name})",
                                 marker=dict(symbol="triangle-up", size=10, color="#16a34a")), 1, 1)
        fig.add_trace(go.Scatter(x=sells, y=ind.loc[sells, "High"] * 1.02, mode="markers", name=f"Sell ({best.name})",
                                 marker=dict(symbol="triangle-down", size=10, color="#dc2626")), 1, 1)
    fig.add_trace(go.Bar(x=ind.index, y=ind["Volume"], name="Volume", marker_color="#64748b", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["RSI14"], name="RSI", line=dict(color="#0ea5e9"), showlegend=False), 3, 1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line=dict(color="#94a3b8", dash="dash", width=1), row=3, col=1)
    fig.add_trace(go.Bar(x=ind.index, y=ind["MACD_Hist"], name="Hist", marker_color="#94a3b8", showlegend=False), 4, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["MACD"], name="MACD", line=dict(color="#2563eb", width=1.2), showlegend=False), 4, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["MACD_Signal"], name="Signal", line=dict(color="#f97316", width=1.2), showlegend=False), 4, 1)
    if "ADX" in ind:
        fig.add_trace(go.Scatter(x=ind.index, y=ind["ADX"], name="ADX", line=dict(color="#0f172a", width=1.3), showlegend=False), 5, 1)
        fig.add_trace(go.Scatter(x=ind.index, y=ind["PLUS_DI"], name="+DI", line=dict(color="#16a34a", width=1), showlegend=False), 5, 1)
        fig.add_trace(go.Scatter(x=ind.index, y=ind["MINUS_DI"], name="-DI", line=dict(color="#dc2626", width=1), showlegend=False), 5, 1)
        fig.add_hline(y=25, line=dict(color="#94a3b8", dash="dash", width=1), row=5, col=1)
    fig.update_layout(height=1050, template="plotly_white", xaxis_rangeslider_visible=False,
                      margin=dict(l=40, r=20, t=90, b=20), legend=dict(orientation="h", x=0, y=1.07, yanchor="bottom"))
    return fig


def _thin(series, max_points=700):
    """Plot at most ~max_points per line (keeps the file small; values are not changed)."""
    step = max(1, len(series) // max_points)
    return series.iloc[::step] if step > 1 else series


def equity_figure(results):
    fig = go.Figure()
    for r in results:
        eq = _thin(r.equity)
        fig.add_trace(go.Scatter(x=eq.index, y=eq.round(2), name=r.name,
                                 line=dict(width=2.5 if r.name == "Buy & Hold" else 1.6,
                                           dash="dash" if r.name == "Buy & Hold" else "solid")))
    fig.update_layout(height=420, template="plotly_white", title="Growth of $10,000",
                      margin=dict(l=40, r=20, t=50, b=20), legend=dict(orientation="h", y=-0.15))
    return fig


def wf_equity_figure(wfs, close):
    fig = go.Figure()
    if not wfs:
        return fig
    start = min(w.oos_equity.index[0] for w in wfs)
    bh = close[close.index >= start]
    bh = _thin(10_000 * bh / bh.iloc[0])
    fig.add_trace(go.Scatter(x=bh.index, y=bh.round(2), name="Buy & Hold", line=dict(width=2.5, dash="dash")))
    for w in wfs:
        eq = _thin(w.oos_equity * (10_000 / w.oos_equity.iloc[0])) if len(w.oos_equity) else w.oos_equity
        fig.add_trace(go.Scatter(x=eq.index, y=eq.round(2), name=w.name, line=dict(width=1.5)))
    fig.update_layout(height=420, template="plotly_white", title="Out-of-sample only: $10,000 traded with settings chosen from the past",
                      margin=dict(l=40, r=20, t=50, b=20), legend=dict(orientation="h", y=-0.15))
    return fig


def _verdict(row):
    oos, isr, stab, luck = row["OOS Sharpe"], row["IS Sharpe"], row["Stability"], row.get("Luck pct")
    if oos > 0.5 and stab >= 0.6 and (luck is None or luck != luck or luck >= 0.8):
        return "Promising"
    if oos <= 0 or stab < 0.4:
        return "Fails on unseen data"
    if isr > 0 and oos < isr * 0.4:
        return "Overfit (great past, weak future)"
    return "Mixed"


def wf_table(wfs, luck):
    head = "<th>Strategy</th><th>Train Sharpe</th><th>Unseen Sharpe</th><th>Unseen Return</th><th>Max DD</th><th>Stability</th><th>Luck test</th><th>Verdict</th>"
    rows = ""
    for w in sorted(wfs, key=lambda w: w.oos_metrics["Sharpe"], reverse=True):
        lp = luck.get(w.name, {}).get("percentile")
        row = {"OOS Sharpe": w.oos_metrics["Sharpe"], "IS Sharpe": w.is_metrics["Sharpe"],
               "Stability": w.stability, "Luck pct": lp}
        v = _verdict(row)
        cls = {"Promising": "good", "Mixed": "", "Overfit (great past, weak future)": "meh"}.get(v, "bad")
        lp_txt = "-" if lp is None or lp != lp else f"beats {lp*100:.0f}% of random"
        rows += (f"<tr><td>{html.escape(w.name)}</td><td>{w.is_metrics['Sharpe']:.2f}</td>"
                 f"<td><b>{w.oos_metrics['Sharpe']:.2f}</b></td><td>{_fmt('CAGR', w.oos_metrics['Total Return'])}</td>"
                 f"<td>{_fmt('CAGR', w.oos_metrics['Max Drawdown'])}</td><td>{w.stability*100:.0f}% windows +</td>"
                 f"<td>{lp_txt}</td><td class='v {cls}'>{v}</td></tr>")
    return f"<div class='tablewrap'><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>"


def windows_table(w):
    cols = ["Train from", "Train to", "Test from", "Test to", "Params", "IS Sharpe", "OOS Return", "OOS Sharpe", "Market Return"]
    head = "".join(f"<th>{c}</th>" for c in cols)
    body = ""
    for _, r in w.windows.iterrows():
        body += "<tr>" + "".join(f"<td>{html.escape(_fmt(c, r[c]) if not isinstance(r[c], str) else r[c])}</td>" for c in cols) + "</tr>"
    return f"<div class='tablewrap'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def portfolio_section(pf):
    if not pf:
        return ""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=_thin(pf["bh_equity"]).index, y=_thin(pf["bh_equity"]).round(2),
                             name="Equal-weight buy & hold", line=dict(width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=_thin(pf["equity"]).index, y=_thin(pf["equity"]).round(2),
                             name="Strategy portfolio (unseen data)", line=dict(width=2.5)))
    fig.update_layout(height=380, template="plotly_white", margin=dict(l=40, r=20, t=30, b=20),
                      legend=dict(orientation="h", y=-0.15))
    c = pf["corr"]
    heat = go.Figure(go.Heatmap(z=c.values.round(2), x=list(c.columns), y=list(c.index), zmin=-1, zmax=1,
                                colorscale="RdBu", reversescale=True, text=c.values.round(2), texttemplate="%{text}"))
    heat.update_layout(height=320, margin=dict(l=40, r=20, t=30, b=20), title="Correlation of daily returns")
    keys = ["Total Return", "CAGR", "Volatility", "Sharpe", "Max Drawdown", "Calmar"]
    head = "".join(f"<th>{k}</th>" for k in [""] + keys)
    rows = (f"<tr class='best'><td>Strategy portfolio</td>" + "".join(f"<td>{_fmt(k, pf['metrics'][k])}</td>" for k in keys) + "</tr>"
            f"<tr><td>Equal-weight buy &amp; hold</td>" + "".join(f"<td>{_fmt(k, pf['bh_metrics'][k])}</td>" for k in keys) + "</tr>")
    weights = ", ".join(f"{html.escape(t)} {w*100:.0f}%" for t, w in pf["avg_weights"].items())
    return f"""<section><h2>Portfolio (all assets together)</h2>
<p class="explain">Each asset uses an equal mix of all strategies' <b>unseen-data</b> trades (no cherry-picking the winner).
Assets are weighted by inverse recent volatility (risk parity), rebalanced monthly. Average weights: {weights}.</p>
<div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>
{fig.to_html(full_html=False, include_plotlyjs=False)}{heat.to_html(full_html=False, include_plotlyjs=False)}</section>"""


def _insider_row(t):
    price = "-" if t["price"] is None else f"{t['price']:,.2f}"
    value = "-" if t["value_usd"] is None else f"${t['value_usd']:,.0f}"
    return (f"<tr><td>{html.escape(str(t['date']))}</td><td style='text-align:left'>{html.escape(t['insider'])}</td>"
            f"<td style='text-align:left'>{html.escape(t['role'])}</td><td>{t['shares']:,.0f}</td><td>{price}</td>"
            f"<td>{value}</td><td><a href='{html.escape(t['filing_url'])}' target='_blank'>filing</a></td></tr>")


def plan_section(plan):
    if not plan:
        return ""
    colors = {"BUY": "good", "ADD": "good", "SELL": "bad", "REDUCE": "meh", "SELL SHORT": "bad", "COVER": "meh"}
    rows = ""
    for s in plan:
        voters = "; ".join(f"{html.escape(v['strategy'])} ({v['position']:+.2f})" for v in s.voters) or "-"
        stop = f"{s.stop:,.2f}" if s.stop else "-"
        rows += (f"<tr><td>{html.escape(s.ticker)}</td><td class='v {colors.get(s.action, '')}'><b>{s.action}</b></td>"
                 f"<td>{s.target_weight:.1%}</td><td>{s.close:,.2f}</td><td>{stop}</td>"
                 f"<td style='text-align:left;white-space:normal'>{voters}</td>"
                 f"<td style='text-align:left;white-space:normal'>{html.escape(s.reason)}</td>"
                 f"<td style='text-align:left;white-space:normal'>{html.escape(s.insider or '-')}</td></tr>")
    cash = 1 - sum(abs(s.target_weight) for s in plan)
    return f"""<section><h2>Today's plan</h2>
<p class="explain">Only strategies that passed the unseen-data test (Sharpe, stability, luck test, enough trades) may vote.
Weights are a share of the whole account after risk balancing. Remaining cash: <b>{cash:.1%}</b>.
This is a model output for paper trading and learning - not financial advice.</p>
<div class="tablewrap"><table><thead><tr><th>Asset</th><th>Action</th><th>Target weight</th><th>Close</th><th>Stop</th>
<th style="text-align:left">Qualified strategies</th><th style="text-align:left">Why</th><th style="text-align:left">Insiders (SEC, 90d)</th></tr></thead><tbody>{rows}</tbody></table></div></section>"""


def build_report(items, out_dir, title="Market Analysis Report", portfolio=None, settings="", plan=None):
    """items: list of dicts {ticker, source, ind, snap, results, best}"""
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    sections, summary_rows = [], []
    first_plot = False  # plotly.js is embedded once in <head> below
    for it in items:
        t, s = it["ticker"], it["snap"]
        include = "cdn" if first_plot else False
        first_plot = False
        price_html = price_figure(t, it["ind"], it["best"]).to_html(full_html=False, include_plotlyjs=include)
        eq_html = equity_figure(it["results"]).to_html(full_html=False, include_plotlyjs=False)
        keys = ["Total Return", "CAGR", "Sharpe", "Max Drawdown", "Win Rate", "Profit Factor", "Trades", "Exposure", "Final Equity"]
        head = "".join(f"<th>{k}</th>" for k in ["Strategy"] + keys)
        rows = ""
        for r in it["results"]:
            cls = ' class="best"' if it["best"] is not None and r.name == it["best"].name else ""
            rows += f"<tr{cls}><td>{html.escape(r.name)}</td>" + "".join(f"<td>{_fmt(k, r.metrics.get(k))}</td>" for k in keys) + "</tr>"
        notes = "".join(f"<li>{html.escape(n)}</li>" for n in s["notes"])
        ins = it.get("insider")
        insider_html = ""
        if ins:
            rows_i = "".join(_insider_row(t) for t in ins["latest"])
            table = (f"<div class='tablewrap'><table><thead><tr><th>Date</th><th style='text-align:left'>Insider</th><th style='text-align:left'>Role</th>"
                     f"<th>Shares</th><th>Price</th><th>Value</th><th>Source</th></tr></thead><tbody>{rows_i}</tbody></table></div>") if rows_i else ""
            insider_html = (f"<h3>Insider activity (SEC Form 4, last 90 days)</h3><p class='explain'><b>{html.escape(ins['label'])}</b>. "
                            f"Open-market buys: {ins['buys']} (${ins['buy_value']:,.0f}); sells: {ins['sells']} (${ins['sell_value']:,.0f}); "
                            f"excluded (offerings, 10b5-1 plans, paired transfers): {ins['excluded']}. Context only - not backtested.</p>{table}")
        wfs = it.get("wf") or []
        if wfs:
            wf_html = (wf_table(wfs, it.get("luck", {})) +
                       wf_equity_figure(wfs, it["ind"]["Close"]).to_html(full_html=False, include_plotlyjs=False))
            top = max(wfs, key=lambda w: w.oos_metrics["Sharpe"])
            wf_html += (f"<details><summary>Window-by-window detail for <b>{html.escape(top.name)}</b> "
                        f"(settings it picked each time)</summary>{windows_table(top)}</details>")
        else:
            wf_html = "<p>Not enough history for walk-forward testing (needs ~3 years).</p>"
        q = it.get("quality") or {}
        qhtml = "".join(f"<li>{html.escape(x)}</li>" for x in q.get("issues", []))
        quality = (f"<div class='warn'>Data checks:<ul>{qhtml}</ul></div>" if qhtml else
                   f"<p class='explain'>Data checks passed: {q.get('bars', '?')} bars from {q.get('first', '?')} to {q.get('last', '?')}.</p>")
        warn = ('<div class="warn">Data source: <b>synthetic demo data</b> (no internet access when this ran). '
                'Run on a computer with internet to analyse real prices.</div>') if it["source"] == "synthetic" else ""
        bias_cls = s["bias"].lower()
        sections.append(f"""
<section id="{html.escape(t)}">
  <h2>{html.escape(t)} <span class="pill {bias_cls}">{s['bias']}</span></h2>
  {warn}
  {quality}
  <div class="kpis">
    <div><span>Last close</span><b>{s['close']:,.2f}</b><small>{s['date']}</small></div>
    <div><span>1 month</span><b>{_fmt('CAGR', s['perf_1m'])}</b></div>
    <div><span>3 months</span><b>{_fmt('CAGR', s['perf_3m'])}</b></div>
    <div><span>1 year</span><b>{_fmt('CAGR', s['perf_1y'])}</b></div>
    <div><span>Volatility (60 bars)</span><b>{_fmt('Volatility', s['volatility'])}</b></div>
  </div>
  <h3>Technical snapshot</h3><ul>{notes}</ul>
  {insider_html}
  {price_html}
  <h3>Self-test on unseen data (walk-forward)</h3>
  <p class="explain">Each strategy is tuned on 2 years of past data, then trades the next 6 months it has never seen, then rolls forward.
  Only the unseen months are counted. <b>Unseen Sharpe</b> is the honest number. <b>Stability</b> = share of windows that made money (risk-adjusted).
  <b>Luck test</b> = how the strategy compares with the same trades placed at random dates.</p>
  {wf_html}
  <h3>Full-history backtests (default settings)</h3>
  <div class="tablewrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>
  {eq_html}
</section>""")
        summary_rows.append(f"<tr><td><a href='#{html.escape(t)}'>{html.escape(t)}</a></td><td>{s['close']:,.2f}</td>"
                            f"<td class='{bias_cls}'>{s['bias']}</td><td>{_fmt('CAGR', s['perf_1y'])}</td>"
                            f"<td>{html.escape(it['best'].name) if it['best'] is not None else '-'}</td><td>{it['source']}</td></tr>")

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<script>{get_plotlyjs()}</script>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f8fafc;color:#0f172a}}
main{{max-width:1200px;margin:auto;padding:24px 16px}} h1{{margin:0 0 4px}} .sub{{color:#64748b;margin-bottom:20px}}
section{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:20px;margin:20px 0}}
.kpis{{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}} .kpis div{{flex:1;min-width:130px;background:#f1f5f9;border-radius:10px;padding:10px}}
.kpis span{{display:block;font-size:12px;color:#64748b}} .kpis b{{font-size:20px}} .kpis small{{display:block;color:#94a3b8}}
.pill{{font-size:14px;padding:3px 10px;border-radius:999px;vertical-align:middle}} .bullish{{color:#15803d}} .bearish{{color:#b91c1c}} .neutral{{color:#475569}}
.pill.bullish{{background:#dcfce7}} .pill.bearish{{background:#fee2e2}} .pill.neutral{{background:#e2e8f0}}
.tablewrap{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-size:14px}} th,td{{padding:8px;border-bottom:1px solid #e2e8f0;text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}} tr.best{{background:#eff6ff;font-weight:600}}
.warn{{background:#fef3c7;border:1px solid #fcd34d;padding:10px;border-radius:8px;margin:8px 0}}
.disclaimer{{color:#64748b;font-size:13px}} .explain{{color:#475569;font-size:14px}}
td.v.good{{color:#15803d;font-weight:600}} td.v.bad{{color:#b91c1c}} td.v.meh{{color:#b45309}}
details{{margin:12px 0}} summary{{cursor:pointer;color:#2563eb}}
</style></head><body><main>
<h1>{html.escape(title)}</h1><div class="sub">Generated {stamp} &middot; {html.escape(settings)}</div>
<section><h2>Summary</h2><div class="tablewrap"><table><thead><tr><th>Ticker</th><th>Close</th><th>Bias</th><th>1Y</th><th>Best on unseen data</th><th>Data</th></tr></thead>
<tbody>{''.join(summary_rows)}</tbody></table></div>
<p class="disclaimer">Educational tool only - not financial advice. Backtests use past data, include a 0.1% fee per trade,
and do not guarantee future results. The "bias" is a simple indicator score, not a prediction.</p></section>
{plan_section(plan)}
{portfolio_section(portfolio)}
{''.join(sections)}
</main></body></html>"""
    path = os.path.join(out_dir, f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
    return path
