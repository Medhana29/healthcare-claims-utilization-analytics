"""Forecasting & Prediction page — complete model and backtest view."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import theme as t

METRICS = {"MAE": "MAE (lower is better)", "RMSE": "RMSE (lower is better)", "R2 Score": "R² (higher is better)"}


def _load(name):
    try:
        return t.load_csv(name)
    except Exception:
        return None


def _valid(df, cols):
    return df is not None and set(cols).issubset(df.columns) and not df.empty


def _money(v):
    return f"${v:,.0f}"


def _metric_table(df, metric_cols=("MAE", "RMSE", "R2 Score")):
    d = df.copy()
    for c in metric_cols:
        if c not in d.columns:
            continue
        if c == "R2 Score":
            d[c] = pd.to_numeric(d[c], errors="coerce").round(3)
        else:
            d[c] = pd.to_numeric(d[c], errors="coerce").round(2)
    st.dataframe(d, width="stretch", hide_index=True)


def _model_comparison(df, key, unit=""):
    if not _valid(df, ["Model", "MAE", "RMSE", "R2 Score"]):
        st.info("Model evaluation file is missing or does not contain the expected columns.")
        return
    d = df.copy()
    d["Model"] = d["Model"].astype(str)
    metric = st.radio("Compare models by", list(METRICS), horizontal=True, key=key,
                      format_func=lambda x: METRICS[x])
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    d = d.dropna(subset=[metric]).sort_values(metric, ascending=(metric == "R2 Score"))
    if d.empty:
        st.info("No valid metric values to plot.")
        return
    best = d.iloc[-1]
    st.caption(f"Best shown by {metric}: **{best['Model']}** ({best[metric]:,.3f}).")
    fig = px.bar(d, x=metric, y="Model", orientation="h", text_auto=".3s")
    fig.update_layout(height=max(300, 34 * len(d) + 100), yaxis={"categoryorder": "total ascending"})
    if metric != "R2 Score" and unit:
        fig.update_xaxes(tickprefix=unit)
    t.show(fig)
    _metric_table(d.sort_values("MAE"))



def _prediction_chart(df, title, month_col, actual_col, model_cols, unit=""):
    if not _valid(df, [month_col, actual_col]):
        st.info("Prediction series is unavailable.")
        return

    d = df.copy()
    d[month_col] = pd.to_datetime(d[month_col], errors="coerce")
    d = d.dropna(subset=[month_col]).sort_values(month_col)

    available = [c for c in model_cols if c in d.columns]

    if not available:
        st.dataframe(d, width="stretch", hide_index=True)
        return

    def display_name(col):
        return col.replace("_", " ").title()

    selected = st.multiselect(
        "Prediction models to display",
        available,
        default=available,
        format_func=display_name,
        key="models_" + title.lower().replace(" ", "_").replace("/", "_")
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=d[month_col],
        y=d[actual_col],
        name="Actual",
        mode="lines+markers",
        line=dict(width=3),
        marker=dict(size=6)
    ))

    for col in selected:
        fig.add_trace(go.Scatter(
            x=d[month_col],
            y=d[col],
            name=display_name(col),
            mode="lines+markers",
            line=dict(width=2.5),
            marker=dict(size=5)
        ))

    fig.update_layout(
        title=dict(
            text=title,
            x=0,
            xanchor="left",
            font=dict(size=23)
        ),
        height=480,
        hovermode="x unified",

        # Clean horizontal legend below the heading
        legend=dict(
            title_text="",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=13)
        ),

        margin=dict(
            l=65,
            r=25,
            t=115,
            b=65
        ),

        font=dict(size=13),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )

    fig.update_yaxes(
        title_text=unit or "Value",
        tickprefix="$" if unit == "USD" else "",
        showgrid=True,
        gridcolor="rgba(128,128,128,0.18)"
    )

    fig.update_xaxes(
        title_text="Month",
        showgrid=False
    )

    t.show(fig)



def _window_view(df, key):
    if not _valid(df, ["Target", "Model", "Test Months", "MAE", "RMSE", "R2 Score"]):
        st.info("Window evaluation file is unavailable or incomplete.")
        return
    d = df.copy()
    targets = list(d["Target"].dropna().unique())
    target = st.selectbox("Forecast target", targets, key=key + "_target")
    metric = st.selectbox("Metric", list(METRICS), key=key + "_metric", format_func=lambda x: METRICS[x])
    d = d[d["Target"] == target].copy()
    d["Test Months"] = pd.to_numeric(d["Test Months"], errors="coerce")
    d[metric] = pd.to_numeric(d[metric], errors="coerce")
    fig = px.line(d, x="Test Months", y=metric, color="Model", markers=True,
                  title=f"{target}: {metric} across test-window lengths")
    fig.update_layout(height=440, hovermode="x unified")
    t.show(fig)
    _metric_table(d.sort_values(["Test Months", "MAE"]))



def _rolling_view(summary, predictions):
    if not _valid(summary, ["Target", "Horizon", "Model", "MAE", "RMSE"]):
        st.info("Rolling-origin summary is unavailable. Check rolling_origin_backtest_summary.csv.")
        return

    d = summary.copy()

    target = st.radio(
        "Backtest target",
        list(d["Target"].dropna().unique()),
        horizontal=True,
        key="roll_target"
    )

    metric_options = ["MAE", "RMSE"] + (["R2"] if "R2" in d.columns else [])

    metric = st.selectbox(
        "Backtest metric",
        metric_options,
        key="roll_metric"
    )

    d = d[d["Target"] == target].copy()

    fig = px.line(
        d,
        x="Horizon",
        y=metric,
        color="Model",
        markers=True
    )

    fig.update_layout(
        title=dict(
            text=f"{target}: Rolling-Origin {metric} by Forecast Horizon",
            x=0,
            xanchor="left",
            font=dict(size=23)
        ),
        height=490,
        hovermode="x unified",

        legend=dict(
            title_text="",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=12)
        ),

        margin=dict(
            l=70,
            r=30,
            t=125,
            b=70
        ),

        font=dict(size=13),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)"
    )

    fig.update_xaxes(
        title_text="Forecast horizon (months)",
        dtick=1,
        showgrid=False
    )

    fig.update_yaxes(
        title_text=metric,
        showgrid=True,
        gridcolor="rgba(128,128,128,0.18)"
    )

    t.show(fig)

    st.caption(
        "Fixed-horizon forecasts are recursive: future actual values "
        "are not fed back into the forecast. Metrics pool forecast "
        "instances across rolling origins."
    )

    with st.expander("Rolling-origin summary table"):
        _metric_table(d.sort_values(["Horizon", "MAE"]))

    if _valid(predictions, ["Target", "Model", "Horizon", "Origin", "Lead", "month", "actual", "predicted"]):
        with st.expander("Inspect rolling-origin forecast predictions"):

            p = predictions[predictions["Target"] == target].copy()

            horizons = sorted(
                pd.to_numeric(p["Horizon"], errors="coerce").dropna().unique()
            )

            h = st.selectbox(
                "Horizon",
                horizons,
                key="roll_pred_horizon"
            )

            models = sorted(p["Model"].dropna().unique())

            m = st.selectbox(
                "Model",
                models,
                key="roll_pred_model"
            )

            p = p[(p["Horizon"] == h) & (p["Model"] == m)]

            origins = sorted(p["Origin"].dropna().unique())

            if origins:
                origin = st.selectbox(
                    "Backtest origin",
                    origins,
                    key="roll_pred_origin"
                )

                p = p[p["Origin"] == origin].copy()
                p["month"] = pd.to_datetime(p["month"], errors="coerce")
                p = p.dropna(subset=["month"]).sort_values("month")

                fig = go.Figure()

                fig.add_trace(go.Scatter(
                    x=p["month"],
                    y=p["actual"],
                    name="Actual",
                    mode="lines+markers",
                    line=dict(width=3)
                ))

                fig.add_trace(go.Scatter(
                    x=p["month"],
                    y=p["predicted"],
                    name="Predicted",
                    mode="lines+markers",
                    line=dict(width=2.5)
                ))

                fig.update_layout(
                    title=dict(
                        text=f"{m}: {h}-Month Forecast from Origin {origin}",
                        x=0,
                        xanchor="left",
                        font=dict(size=21)
                    ),
                    height=420,
                    hovermode="x unified",

                    legend=dict(
                        title_text="",
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="left",
                        x=0
                    ),

                    margin=dict(
                        l=65,
                        r=25,
                        t=110,
                        b=65
                    ),

                    font=dict(size=13),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                fig.update_xaxes(title_text="Month")
                fig.update_yaxes(title_text="Value")

                t.show(fig)

                st.dataframe(p, width="stretch", hide_index=True)


def render():
    t.page_header(
        "Forecasting & Prediction",
        "Comparison of baseline, regression, tree-based, time-series, growth-rate and rolling-origin forecasting experiments."
    )

    # Main consolidated evaluation plus specialist experiment outputs.
    all_results = _load("all_forecasting_model_results.csv")
    if not _valid(all_results, ["Target", "Model", "Test Months", "MAE", "RMSE", "R2 Score"]):
        all_results = _load("forecast_window_evaluation.csv")
    growth = _load("growth_rate_model_evaluation.csv")
    sarima = _load("sarima_model_evaluation.csv")
    partial = _load("partial_month_sensitivity.csv")
    rolling = _load("rolling_origin_backtest_summary.csv")
    rolling_predictions = _load("rolling_origin_predictions.csv")

    exp_pred = _load("predictions.csv")
    cc_pred = _load("claim_count_predictions.csv")
    sarima_pred = _load("sarima_predictions.csv")
    growth_pred = _load("growth_rate_predictions.csv")
    xgb_exp = _load("xgboost_expenditure_46m_predictions.csv")
    xgb_cc = _load("xgboost_claim_count_46m_predictions.csv")

    if _valid(all_results, ["Target", "Model", "Test Months", "MAE", "RMSE", "R2 Score"]):
        primary46 = all_results[all_results["Test Months"] == 46]
        exp46 = primary46[primary46["Target"].str.lower() == "expenditure"]
        cc46 = primary46[primary46["Target"].str.lower() == "claim count"]
        if not exp46.empty and not cc46.empty:
            e = exp46.sort_values("MAE").iloc[0]
            er2 = exp46.sort_values("R2 Score").iloc[-1]
            c = cc46.sort_values("MAE").iloc[0]
            cr2 = cc46.sort_values("R2 Score").iloc[-1]
            t.kpi_row([
                ("Best expenditure MAE (46m)", _money(e["MAE"]), str(e["Model"])),
                ("Best expenditure R² (46m)", f"{er2['R2 Score']:.3f}", str(er2["Model"])),
                ("Best claim-count MAE (46m)", f"{c['MAE']:.1f} claims", str(c["Model"])),
                ("Best claim-count R² (46m)", f"{cr2['R2 Score']:.3f}", str(cr2["Model"]))
            ])

    st.info("Interpretation: monthly expenditure is billed CHARGE amount, not confirmed paid expenditure. November 2021 is partial and is excluded from the primary complete-month evaluation. Negative R² is not an accuracy percentage.")

    tabs = st.tabs(["Model comparison", "Actual vs predicted", "Test windows", "Rolling-origin backtest", "Additional experiments", "Explore data"])

    with tabs[0]:
        st.subheader("All standard and transformed model results")
        if _valid(all_results, ["Target", "Model", "Test Months", "MAE", "RMSE", "R2 Score"]):
            target = st.radio("Target", list(all_results["Target"].dropna().unique()), horizontal=True, key="all_target")
            window = st.selectbox("Test-window length", sorted(all_results[all_results["Target"] == target]["Test Months"].dropna().unique()), key="all_window")
            view = all_results[(all_results["Target"] == target) & (all_results["Test Months"] == window)].copy()
            _model_comparison(view[["Model", "MAE", "RMSE", "R2 Score"]], "all_metric_" + str(target) + str(window), "$" if str(target).lower() == "expenditure" else "")
            st.caption("This consolidated file includes baseline, linear regression, random forest, log-transformed variants and XGBoost experiments where available.")
        else:
            st.warning("all_forecasting_model_results.csv was not found. Upload it to the project's outputs folder.")

    with tabs[1]:
        st.subheader("Monthly predictions")
        if _valid(exp_pred, ["month", "actual_expenditure", "predicted_expenditure"]):
            _prediction_chart(exp_pred, "Expenditure: Random Forest walk-forward predictions", "month", "actual_expenditure", ["predicted_expenditure"], "USD")
        if _valid(cc_pred, ["month", "actual"]):
            cols = [c for c in cc_pred.columns if c not in ["month", "actual"]]
            _prediction_chart(cc_pred, "Claim count: walk-forward predictions", "month", "actual", cols, "Claims")
        if _valid(sarima_pred, ["month", "actual"]):
            cols = [c for c in sarima_pred.columns if c not in ["month", "actual"]]
            _prediction_chart(sarima_pred, "Expenditure: fixed-origin SARIMA experiment", "month", "actual", cols, "USD")
        if _valid(xgb_exp, ["month", "actual", "xgboost"]):
            _prediction_chart(xgb_exp, "Expenditure: XGBoost 46-month predictions", "month", "actual", ["xgboost"], "USD")
        if _valid(xgb_cc, ["month", "actual", "xgboost"]):
            _prediction_chart(xgb_cc, "Claim count: XGBoost 46-month predictions", "month", "actual", ["xgboost"], "Claims")

    with tabs[2]:
        st.subheader("Performance across test-window lengths")
        windows = _load("forecast_window_evaluation.csv")
        if _valid(windows, ["Target", "Model", "Test Months", "MAE", "RMSE", "R2 Score"]):
            _window_view(windows, "exp_window")
        else:
            st.warning("forecast_window_evaluation.csv is unavailable.")
        cc_windows = _load("claim_count_window_evaluation.csv")
        if _valid(cc_windows, ["Target", "Model", "Test Months", "MAE", "RMSE", "R2 Score"]):
            st.subheader("Claim-count window results")
            _window_view(cc_windows, "cc_window")

    with tabs[3]:
        st.subheader("Fixed-horizon rolling-origin backtesting")
        _rolling_view(rolling, rolling_predictions)

    with tabs[4]:
        st.subheader("Additional forecasting experiments")
        if _valid(sarima, ["Model", "MAE", "RMSE", "R2 Score"]):
            st.markdown("**SARIMA and log-SARIMA — fixed-origin 12-month experiment**")
            _metric_table(sarima)
            st.caption("These fixed-origin results are not directly comparable with the walk-forward test-window results above.")
        if _valid(growth, ["Model", "MAE", "RMSE", "R2 Score"]):
            st.markdown("**Year-over-year growth reconstruction**")
            _metric_table(growth)
            st.caption("Growth forecasts are converted back to expenditure using the corresponding prior-year actual expenditure as the base. This is an experimental comparison, not a fully recursive long-horizon forecast.")
        if _valid(growth_pred, ["month", "actual_expenditure", "predicted_expenditure"]):
            model_options = sorted(growth_pred["Model"].dropna().unique()) if "Model" in growth_pred.columns else []
            if model_options:
                model = st.selectbox("Growth model", model_options, key="growth_model")
                gp = growth_pred[growth_pred["Model"] == model]
                _prediction_chart(gp, f"Growth reconstruction: {model}", "month", "actual_expenditure", ["predicted_expenditure"], "USD")
        if _valid(partial, ["Target", "Evaluation Set", "Model", "Test Months", "MAE", "RMSE", "R2 Score"]):
            st.markdown("**Partial-November sensitivity analysis**")
            st.caption("These results include the partial November 2021 month and should be interpreted separately from the complete-month primary evaluation.")
            _metric_table(partial[partial["Test Months"] == 46].sort_values(["Target", "MAE"]))

    with tabs[5]:
        st.subheader("Download and inspect generated results")
        for label, df, filename in [
            ("Consolidated model evaluation", all_results, "all_forecasting_model_results.csv"),
            ("Rolling-origin summary", rolling, "rolling_origin_backtest_summary.csv"),
            ("Rolling-origin predictions", rolling_predictions, "rolling_origin_predictions.csv"),
            ("Growth-rate model evaluation", growth, "growth_rate_model_evaluation.csv"),
            ("SARIMA model evaluation", sarima, "sarima_model_evaluation.csv"),
        ]:
            if df is not None:
                with st.expander(label):
                    st.dataframe(df, width="stretch", hide_index=True)
                    st.download_button(f"Download {filename}", df.to_csv(index=False).encode("utf-8"), filename, "text/csv", key="download_" + filename)
        st.caption("Place the CSV files generated by the notebook in the repository's outputs/ folder. The dashboard reads them through dashboard.components.theme.load_csv().")
