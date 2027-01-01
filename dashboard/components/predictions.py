"""Forecasting & Prediction page."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import theme as t

METRICS = {"MAE": "MAE (lower is better)", "RMSE": "RMSE (lower is better)",
           "R2 Score": "R² (higher is better)"}
EVAL_COLS = ["Model", "MAE", "RMSE", "R2 Score"]
ONE_STEP = ("One-step-ahead walk-forward evaluation: each month is predicted from the observed "
            "months before it, not forecast many months ahead from a fixed start.")


def _months(df):
    d = df.copy()
    d["month"] = pd.to_datetime(d["month"], errors="coerce")
    return d.dropna(subset=["month"]).sort_values("month")


def _best(ev):
    """Best model by MAE, ignoring the Mean Baseline."""
    e = ev[ev["Model"] != t.EXCLUDED_FROM_CHARTS]
    return (e if not e.empty else ev).sort_values("MAE").iloc[0]


def _gap(values, share=0.06):
    """Minimum vertical gap between end labels: a share of the plotted range."""
    lo, hi = min(values), max(values)
    return (hi - lo) * share or 1


def _line(df, series, y_title, unit_prefix=""):
    """series: list of (column, display model name). Lines are labelled at their right end."""
    fig = go.Figure()
    ends = []
    for col, name in series:
        is_actual = name == "Actual"
        color = t.MODEL_COLORS.get(name, t.MUTED)
        fig.add_scatter(
            x=df["month"], y=df[col], name=name, mode="lines+markers",
            line=dict(color=color, width=2.2 if is_actual else 1.8, dash=t.MODEL_DASH.get(name, "dot")),
            marker=dict(size=5 if is_actual else 4),
            hovertemplate=f"{name}<br>%{{x|%b %Y}}<br>{unit_prefix}%{{y:,.0f}}<extra></extra>",
        )
        ends.append((float(df[col].iloc[-1]), name, color))
    t.style(fig, x_title="Month", y_title=y_title, height=400, legend=False)
    fig.update_layout(hovermode="x unified")
    if unit_prefix:
        fig.update_yaxes(tickprefix=unit_prefix)
    pad = pd.Timedelta(days=20)
    fig.update_xaxes(range=[df["month"].iloc[0] - pad, df["month"].iloc[-1] + pad])
    all_vals = pd.concat([df[c] for c, _ in series])
    t.end_labels(fig, ends, x=df["month"].iloc[-1], min_gap=_gap(all_vals))
    return fig


def _comparison(ev, key, unit="", side_table=False):
    if side_table:
        chart_col, table_col = st.columns([1, 1], gap="large")
    else:
        chart_col = table_col = st.container()
    with chart_col:
        _comparison_chart(ev, key, unit)
    with table_col:
        if side_table:
            st.markdown('<div style="height:6.2rem"></div>', unsafe_allow_html=True)
        st.dataframe(
            ev.sort_values("MAE"), width="stretch", hide_index=True,
            column_config={
                "MAE": st.column_config.NumberColumn(format=f"{unit}%,.1f"),
                "RMSE": st.column_config.NumberColumn(format=f"{unit}%,.1f"),
                "R2 Score": st.column_config.NumberColumn("R²", format="%.3f"),
            },
        )


def _comparison_chart(ev, key, unit=""):
    metric = st.radio("Compare models by", list(METRICS), horizontal=True, key=key,
                      format_func=lambda m: METRICS[m])
    is_r2 = metric == "R2 Score"
    e = ev[ev["Model"] != t.EXCLUDED_FROM_CHARTS].sort_values(metric, ascending=is_r2)
    best = e.iloc[-1]  # bars are sorted worst -> best for every metric
    label = "R²" if is_r2 else metric
    title = f"{best['Model']} has the {'highest' if is_r2 else 'lowest'} {label} of the models shown"
    if is_r2 and (e[metric] < 0).all():
        title += ", but every one is below zero"
    t.chart_title(title, f"{METRICS[metric]}, Mean Baseline not shown")

    fmt = (lambda v: f"{v:.2f}") if is_r2 else (lambda v: f"{unit}{v:,.0f}" if v >= 100 else f"{unit}{v:,.1f}")
    fig = go.Figure(go.Bar(
        y=e["Model"], x=e[metric], orientation="h",
        marker_color=[t.MODEL_COLORS.get(m, t.MUTED) for m in e["Model"]],
        text=e[metric].map(fmt), textposition="outside", cliponaxis=False,
        textfont=dict(color=t.INK),
        hovertemplate="%{y}<br>" + metric + ": %{x:,.3f}<extra></extra>",
    ))
    lo, hi = min(0, e[metric].min()), max(0, e[metric].max())
    pad = (hi - lo) * 0.25 or 0.1
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(range=[lo - (pad if lo < 0 else 0), hi + pad])
    t.style(fig, x_title=METRICS[metric], height=260, legend=False)
    if lo < 0:
        fig.add_vline(x=0, line=dict(color=t.INK2, width=1))
    t.show(fig)
    mb = ev[ev["Model"] == t.EXCLUDED_FROM_CHARTS]
    if not mb.empty:
        st.caption(f"Mean Baseline is left out of this chart because its large error "
                   f"(MAE {unit}{mb['MAE'].iloc[0]:,.0f}, R² {mb['R2 Score'].iloc[0]:.2f}) would squash "
                   "the other models. It is still in the table.")


def _expenditure_tab(preds, ev):
    have_preds = preds is not None and t.has_columns(
        preds, ["month", "actual_expenditure", "predicted_expenditure"], "predictions.csv")
    if have_preds:
        p = _months(preds)
        t.chart_title(
            f"Actual and Random Forest predicted expenditure, {len(p)} test months",
            f"Monthly billed expenditure, {p['month'].iloc[0]:%b %Y} to {p['month'].iloc[-1]:%b %Y}")
        t.show(_line(p, [("actual_expenditure", "Actual"), ("predicted_expenditure", "Random Forest")],
                     "Expenditure ($)", "$"))
        st.caption(ONE_STEP)
    left, right = st.columns([1, 1], gap="large")
    if have_preds:
        with left:
            p["abs_error"] = (p["actual_expenditure"] - p["predicted_expenditure"]).abs()
            worst = p.loc[p["abs_error"].idxmax()]
            t.chart_title(
                f"Random Forest is off by {t.round_money(p['abs_error'].mean())} a month on average; "
                f"worst {t.round_money(worst['abs_error'])} in {worst['month']:%b %Y}",
                "Monthly absolute error (Random Forest)")
            fig = go.Figure(go.Bar(x=p["month"], y=p["abs_error"], marker_color=t.MODEL_COLORS["Random Forest"],
                                   hovertemplate="%{x|%b %Y}<br>Error $%{y:,.0f}<extra></extra>"))
            t.style(fig, x_title="Month", y_title="Absolute error ($)", height=300, legend=False)
            fig.update_layout(bargap=0.25)
            fig.update_yaxes(tickprefix="$")
            t.show(fig)
    if ev is not None and t.has_columns(ev, EVAL_COLS, "model_evaluation.csv"):
        with right if have_preds else st.container():
            _comparison(ev, "exp_metric", unit="$")


def _claims_tab(preds, ev):
    if preds is not None and t.has_columns(preds, ["month", "actual_claims"], "claim_count_predictions.csv"):
        p = _months(preds)
        model_cols = [c for c in p.columns if c not in ("month", "actual_claims")]
        names = {c: t.MODEL_NAMES.get(c, c.replace("_", " ").title()) for c in model_cols}
        options = [c for c in model_cols if names[c] != t.EXCLUDED_FROM_CHARTS]
        default = ([c for c in ("linear_regression", "naive_forecast") if c in options]
                   or options[:2])
        chosen = st.multiselect("Models to show", options, default=default, key="cc_models",
                                format_func=lambda c: names[c])
        series = [("actual_claims", "Actual")] + [(c, names[c]) for c in chosen]
        t.chart_title("Actual and predicted monthly claims",
                      f"Claims per month, {p['month'].iloc[0]:%b %Y} to {p['month'].iloc[-1]:%b %Y}")
        t.show(_line(p, series, "Number of claims"))
        st.caption(ONE_STEP)
    if ev is not None and t.has_columns(ev, EVAL_COLS, "claim_count_model_evaluation.csv"):
        _comparison(ev, "cc_metric", side_table=True)


def _windows_tab(exp_w, cc_w):
    sources = {"Expenditure": (exp_w, "forecast_window_evaluation.csv", "$"),
               "Claim count": (cc_w, "claim_count_window_evaluation.csv", "")}
    available = [k for k, v in sources.items() if v[0] is not None]
    if not available:
        return
    c1, c2 = st.columns(2)
    target = c1.radio("Forecast target", available, horizontal=True, key="win_target")
    metric = c2.radio("Metric", list(METRICS), horizontal=True, key="win_metric",
                      format_func=lambda m: METRICS[m])
    df, fname, unit = sources[target]
    if not t.has_columns(df, ["Model", "Test Months", *METRICS], fname):
        return
    if "Target" in df.columns:  # forecast_window_evaluation.csv holds both targets
        df = df[df["Target"].str.lower() == target.lower()]
        if df.empty:
            st.info(f"No {target.lower()} rows found in outputs/{fname}.")
            return
    d = df[df["Model"] != t.EXCLUDED_FROM_CHARTS].sort_values("Test Months")
    fig = go.Figure()
    ends = []
    last_x = d["Test Months"].max()
    for model in [m for m in t.MODEL_COLORS if m in set(d["Model"])]:
        dm = d[d["Model"] == model]
        color = t.MODEL_COLORS[model]
        fig.add_scatter(x=dm["Test Months"], y=dm[metric], name=model, mode="lines+markers",
                        line=dict(color=color, width=2, dash=t.MODEL_DASH.get(model, "solid")),
                        marker=dict(size=6),
                        hovertemplate=f"{model}<br>%{{x}} test months<br>{metric}: %{{y:,.2f}}<extra></extra>")
        last = dm[dm["Test Months"] == last_x]
        if not last.empty:
            ends.append((float(last[metric].iloc[0]), model, color))
    t.chart_title(f"{target} forecasts: {METRICS[metric]} by length of test window",
                  "One line per model, Mean Baseline not shown")
    fig.update_xaxes(tickvals=sorted(d["Test Months"].unique()))
    t.style(fig, x_title="Held-out test window (months)", y_title=METRICS[metric], height=420, legend=False)
    if metric != "R2 Score" and unit:
        fig.update_yaxes(tickprefix=unit)
    t.end_labels(fig, ends, x=last_x, min_gap=_gap(d[metric]))
    t.show(fig)
    st.caption("Mean Baseline is left out of this chart because its large error would squash "
               "the other models. It is still in the table below.")
    with st.expander("Window evaluation table (all models)"):
        st.dataframe(df.sort_values(["Test Months", "MAE"]), width="stretch", hide_index=True,
                     column_config={"MAE": st.column_config.NumberColumn(format="%,.1f"),
                                    "RMSE": st.column_config.NumberColumn(format="%,.1f"),
                                    "R2 Score": st.column_config.NumberColumn("R²", format="%.3f")})


def _explore_tab(exp_p, cc_p):
    if exp_p is not None:
        t.section_title("Expenditure predictions (Random Forest)")
        e = exp_p.copy()
        if {"actual_expenditure", "predicted_expenditure"}.issubset(e.columns):
            e["absolute_error"] = (e["actual_expenditure"] - e["predicted_expenditure"]).abs()
        st.dataframe(e, width="stretch", hide_index=True, height=300)
        t.download(e, "Download expenditure predictions", "predictions.csv", "dl_exp")
    if cc_p is not None:
        t.section_title("Claim-count predictions (all models)")
        c = cc_p.rename(columns=t.MODEL_NAMES)
        st.dataframe(c, width="stretch", hide_index=True, height=300)
        t.download(c, "Download claim-count predictions", "claim_count_predictions.csv", "dl_cc")


def render():
    t.page_header(
        "Forecasting & Prediction",
        "One-step-ahead forecasts of monthly expenditure and claim volume, compared with simple baselines.",
    )
    exp_p = t.load_csv("predictions.csv")
    exp_ev = t.load_csv("model_evaluation.csv")
    cc_p = t.load_csv("claim_count_predictions.csv")
    cc_ev = t.load_csv("claim_count_model_evaluation.csv")

    exp_ok = exp_ev is not None and set(EVAL_COLS).issubset(exp_ev.columns)
    cc_ok = cc_ev is not None and set(EVAL_COLS).issubset(cc_ev.columns)
    be = _best(exp_ev) if exp_ok else None
    bc = _best(cc_ev) if cc_ok else None
    t.kpi_row([
        ("Expenditure: best MAE", t.short_money(be["MAE"]) if be is not None else "–",
         f"{be['Model']}, mean absolute error per month." if be is not None else None),
        ("Expenditure: R²", f"{be['R2 Score']:.2f}" if be is not None else "–",
         "Below 0 means worse than always predicting the average month." if be is not None else None),
        ("Claim count: best MAE", f"{bc['MAE']:,.0f} claims" if bc is not None else "–",
         f"{bc['Model']}, mean absolute error per month." if bc is not None else None),
        ("Claim count: R²", f"{bc['R2 Score']:.2f}" if bc is not None else "–"),
    ])

    # Keep the weak result visible, not tucked away. All numbers come from the CSVs.
    if exp_ok:
        r2 = lambda v: f"{v:.2f}".replace("-", "−")
        n_months = len(exp_p) if exp_p is not None else None
        over = f" over the {n_months}-month test" if n_months else ""
        best_r2 = exp_ev["R2 Score"].max()
        msg = "<b>Treat spend forecasts as exploratory.</b> "
        if best_r2 < 0:
            msg += f"No model beat a simple average{over} (best R² {r2(best_r2)})."
        else:
            msg += f"The best model explained little of the month-to-month variation{over} (best R² {r2(best_r2)})."
        if cc_ok:
            msg += f" Claim-count forecasts did better (R² {r2(cc_ev['R2 Score'].max())})."
        t.note(msg)

    tabs = st.tabs(["Expenditure", "Claim count", "Test windows", "Explore"])
    with tabs[0]:
        _expenditure_tab(exp_p, exp_ev)
    with tabs[1]:
        _claims_tab(cc_p, cc_ev)
    with tabs[2]:
        exp_w = t.load_csv("forecast_window_evaluation.csv")
        cc_w = t.load_csv("claim_count_window_evaluation.csv")
        _windows_tab(exp_w, cc_w)
        st.caption("Model performance changes with the evaluation period, so a single test "
                   "window should not be over-read.")
    with tabs[3]:
        _explore_tab(exp_p, cc_p)
