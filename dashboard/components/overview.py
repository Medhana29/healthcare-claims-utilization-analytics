"""Overview page: headline finding, key numbers, cost concentration and monthly trend."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import theme as t


def _stats(clusters, claims):
    patients = clusters["PATIENT"].nunique() if clusters is not None else None
    segments = (
        clusters.loc[clusters["cluster"] != -1, "cluster"].nunique()
        if clusters is not None else None
    )
    n_claims = len(claims) if claims is not None else None
    flagged = int((claims["anomaly_label"] == 1).sum()) if claims is not None else None
    t.stat_row([
        ("Patients", f"{patients:,}" if patients is not None else "–"),
        ("Claims analysed", f"{n_claims:,}" if n_claims is not None else "–"),
        ("Claims flagged for review",
         f"{flagged:,}" if flagged is not None else "–",
         f"{flagged / n_claims * 100:.1f}% of all claims. Flagged for human review, "
         "not confirmed as wrong." if flagged is not None and n_claims else None),
        ("Patient segments (K-Means)", f"{segments}" if segments is not None else "–"),
    ])


def _segment_shares(features):
    """Share of clustered members and of spend per segment, from patient_features.csv."""
    g = features.groupby("cluster").agg(members=("PATIENT", "nunique"), spend=("total_cost", "sum"))
    g["pct_members"] = g["members"] / g["members"].sum() * 100
    g["pct_spend"] = g["spend"] / g["spend"].sum() * 100
    g = g.reset_index()
    g["Segment"] = g["cluster"].map(t.segment_label)
    return g


def _headline(features):
    if not t.has_columns(features, ["PATIENT", "cluster", "total_cost"], "patient_features.csv"):
        return None
    shares = _segment_shares(features)
    top = shares.sort_values("pct_spend", ascending=False).iloc[0]
    years = (
        round(features["EXPOSURE_YEARS"].max())
        if "EXPOSURE_YEARS" in features.columns else None
    )
    window = f"the {years}-year analysis window" if years else "the analysis window"
    name = t.SEGMENT_NAMES.get(int(top["cluster"]), f"segment {int(top['cluster'])}")
    t.headline(
        f"{top['pct_members']:.0f}% of members account for "
        f"<span class='hl'>{top['pct_spend']:.0f}%</span> of spend",
        f"The {int(top['members']):,} patients in the {name} segment (segment {int(top['cluster'])}) "
        f"are {top['pct_members']:.1f}% of the {int(shares['members'].sum()):,} clustered members, "
        f"but accounted for {top['pct_spend']:.1f}% of total billed cost over {window}.",
    )
    return shares


def _concentration_chart(shares):
    order = t.segment_labels_in_order(shares["cluster"])
    s = shares.set_index("Segment").loc[order].reset_index()
    top = s.loc[s["pct_spend"].idxmax()]
    is_top = s["Segment"] == top["Segment"]
    top_name = t.SEGMENT_NAMES.get(int(top["cluster"]), top["Segment"])

    member_text = [f"{v:.0f}% of members" if hit else f"{v:.0f}%"
                   for v, hit in zip(s["pct_members"], is_top)]
    spend_text = [f"{v:.0f}% of spend" if hit else f"{v:.0f}%"
                  for v, hit in zip(s["pct_spend"], is_top)]

    fig = go.Figure()
    fig.add_bar(y=s["Segment"], x=s["pct_members"], name="Share of members", orientation="h",
                marker_color=t.TAN, text=member_text, textposition="outside",
                textfont=dict(color=t.INK2),
                hovertemplate="%{y}<br>%{x:.1f}% of members<extra></extra>")
    fig.add_bar(y=s["Segment"], x=s["pct_spend"], name="Share of spend", orientation="h",
                marker_color=[t.RUST if hit else t.GREEN for hit in is_top],
                text=spend_text, textposition="outside",
                textfont=dict(color=[t.RUST if hit else t.INK for hit in is_top]),
                hovertemplate="%{y}<br>%{x:.1f}% of spend<extra></extra>")
    fig.update_layout(barmode="group", bargroupgap=0.1, legend=dict(traceorder="normal"))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    t.style(fig, x_title="Share (%)", y_title="", height=400)
    fig.update_layout(margin=dict(t=36))
    t.chart_title("Share of members and share of spend, by segment",
                  "Clustered members and total billed cost over the analysis window")
    fig.update_xaxes(range=[0, s[["pct_members", "pct_spend"]].max().max() * 1.22], ticksuffix="%")
    t.show(fig)
    st.caption("Clustered members only (Not clustered patients are excluded). "
               "Spend is total billed cost per patient over the analysis window.")


def _step_index(m):
    """First month whose spend is over 5x the median of all earlier months (after year one)."""
    spend = m["actual_expenditure"]
    prior_median = spend.expanding().median().shift(1)
    idx = spend[(spend > 5 * prior_median) & (m.index >= 12)].index
    return idx[0] if len(idx) else None


def _trend_chart(m, col, title, subtitle, y_title, hover, step, prefix=""):
    fig = go.Figure(go.Scatter(x=m["month"], y=m[col], mode="lines",
                               line=dict(color=t.GREEN, width=1.6), name=y_title,
                               hovertemplate=hover))
    if step is not None:
        x = m.loc[step, "month"]
        fig.add_vline(x=x, line=dict(color=t.INK2, width=1, dash="dot"))
        fig.add_annotation(x=x, y=1, yref="paper", text=f"{x:%b %Y}", showarrow=False,
                           xanchor="right", yanchor="top", xshift=-4,
                           font=dict(color=t.INK2, size=12))
    last = m.iloc[-1]
    fig.add_annotation(x=last["month"], y=last[col], text=f"{last['month']:%b %Y}<br>incomplete",
                       showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=t.INK2,
                       ax=-46, ay=26, font=dict(color=t.INK2, size=11), align="right")
    t.style(fig, x_title="Month", y_title=y_title, legend=False, height=340)
    fig.update_layout(margin=dict(t=24))
    t.chart_title(title, subtitle)
    if prefix:
        fig.update_yaxes(tickprefix=prefix)
    return fig


def _trend(monthly):
    if not t.has_columns(monthly, ["month", "actual_expenditure", "total_claims"],
                         "monthly_forecasting_data.csv"):
        return
    m = monthly.copy()
    m["month"] = pd.to_datetime(m["month"], errors="coerce")
    m = m.dropna(subset=["month"]).sort_values("month").reset_index(drop=True)
    step = _step_index(m)
    span = f"{m['month'].iloc[0]:%Y}–{m['month'].iloc[-1]:%Y}"
    step_note = ("The step likely reflects how much history Synthea exports, not real growth."
                 if step is not None else "")

    if step is not None:
        sb, sa = m["actual_expenditure"].iloc[:step].mean(), m["actual_expenditure"].iloc[step:].mean()
        cb, ca = m["total_claims"].iloc[:step].mean(), m["total_claims"].iloc[step:].mean()
        when = f"{m.loc[step, 'month']:%B %Y}"
        spend_title = (f"Spend is about {t.round_money(sb)} a month before {when} "
                       f"and {t.round_money(sa)} from then on")
        claims_title = (f"Claims are about {cb:,.0f} a month before {when} "
                        f"and {ca:,.0f} from then on")
    else:
        spend_title, claims_title = "Monthly billed expenditure", "Monthly claim volume"

    c1, c2 = st.columns(2, gap="large")
    with c1:
        t.show(_trend_chart(m, "actual_expenditure", spend_title,
                            f"Monthly billed expenditure, {span}. {step_note}", "Expenditure ($)",
                            "%{x|%b %Y}<br>$%{y:,.0f}<extra></extra>", step, prefix="$"))
    with c2:
        t.show(_trend_chart(m, "total_claims", claims_title,
                            f"Monthly claim volume, {span}. {step_note}", "Number of claims",
                            "%{x|%b %Y}<br>%{y:,} claims<extra></extra>", step))

    # Data notes, calculated from the series where possible.
    notes = []
    last = m["month"].iloc[-1]
    notes.append(f"**{last:%B %Y} is incomplete**: the data ends on 19 November 2021, "
                 "so the last point is lower than a full month.")
    if step is not None:
        notes.append(
            f"**Spend steps up sharply in {m.loc[step, 'month']:%B %Y}** (average "
            f"{t.short_money(sb)} a month before it, {t.short_money(sa)} from then on). "
            "This is probably because of how much history Synthea exports for each patient, "
            "not a real change in care."
        )
    st.caption("  \n".join(notes))


def render():
    t.masthead(
        t.SITE,
        "Overview · Synthea synthetic records",
        "Patient segments, claims flagged for review and expenditure forecasts, "
        "built on Synthea synthetic healthcare records.",
    )
    clusters = t.load_csv("patient_clusters.csv")
    claims = t.load_csv("claims_anomalies.csv")
    features = t.load_csv("patient_features.csv")

    shares = _headline(features) if features is not None else None
    _stats(clusters, claims)

    tab1, tab2, tab3 = st.tabs(["Cost concentration", "Monthly trend", "About the project"])
    with tab1:
        if shares is not None:
            _concentration_chart(shares)
    with tab2:
        monthly = t.load_csv("monthly_forecasting_data.csv")
        if monthly is not None:
            _trend(monthly)
    with tab3:
        t.modules([
            ("Patient Clustering",
             "Groups patients by utilisation and cost with K-Means, compared "
             "with hierarchical clustering and DBSCAN."),
            ("Claims Flagged for Review",
             "Flags unusual claims with Isolation Forest and a duplicate-claim "
             "rule, for a person to review."),
            ("Forecasting",
             "Forecasts monthly expenditure and claim volume, and compares models "
             "against simple baselines."),
        ])
        st.caption("All data is synthetic (Synthea). No real patients are included.")
