"""Claims Anomalies page: claims flagged for review (not confirmed as wrong)."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import theme as t

REPORT_COLUMNS = ["CLAIMID", "claim_cost", "reason", "Segment", "line_items",
                  "model_flag", "duplicate_flag", "anomaly_score", "price_ratio", "repeats", "patient"]


def _clean_reasons(report):
    r = report.copy()
    r["reason"] = (
        r["reason"].fillna("Not specified").astype(str)
        .str.split(";").map(lambda parts: "; ".join(p.strip() for p in parts if p.strip()))
        .replace("", "Not specified")
    )
    r["reason"] = r["reason"].str[:1].str.upper() + r["reason"].str[1:]
    return r


def _paired(titles, figs, widths=(1, 1)):
    """Titles in one row, charts in the next, so bars line up across columns."""
    for col, (title, sub) in zip(st.columns(widths, gap="large"), titles):
        with col:
            t.chart_title(title, sub)
    for col, fig in zip(st.columns(widths, gap="large"), figs):
        with col:
            t.show(fig)


def _why_tab(report):
    r = report
    by_reason = (r.groupby("reason")["claim_cost"]
                 .agg(count="size", total="sum", median="median")
                 .sort_values("count", ascending=False).reset_index())
    top_n = by_reason.iloc[0]
    top_c_idx = int(by_reason["total"].idxmax())
    top_c = by_reason.loc[top_c_idx]
    share = top_c["total"] / by_reason["total"].sum() * 100

    count_fig = t.hbar(by_reason["reason"], by_reason["count"], by_reason["count"].map(lambda v: f"{v:,}"),
                       "%{y}<br>%{x:,} claims<extra></extra>", "Number of claims", height=300)
    cost_fig = t.hbar(by_reason["reason"], by_reason["total"], by_reason["total"].map(t.short_money),
                      "%{y}<br>$%{x:,.0f}<extra></extra>", "Total claim cost ($)",
                      highlight=top_c_idx, height=300, show_labels=False, tickprefix="$")
    _paired(
        [(f"“{top_n['reason']}” is the most common reason, with {int(top_n['count']):,} claims",
          "Flagged claims by reason"),
         (f"“{top_c['reason']}” claims carry {t.round_money(top_c['total'])}, "
          f"{share:.0f}% of flagged cost", "Total cost of flagged claims by reason")],
        [count_fig, cost_fig], widths=(1.25, 1),
    )

    if "duplicate_flag" in r.columns:
        dup = r.loc[r["duplicate_flag"] == 1, "claim_cost"]
        if len(dup):
            st.caption(
                f"Possible duplicates are numerous but cheap: their median cost is "
                f"{t.money(dup.median(), 2)}, and {(dup < 1).mean() * 100:.0f}% cost under $1 "
                f"(total {t.short_money(dup.sum())}). Most flagged cost comes from "
                f"“{by_reason.sort_values('total').iloc[-1]['reason']}” claims."
            )

    if {"model_flag", "duplicate_flag"}.issubset(r.columns):
        mf, df_ = r["model_flag"] == 1, r["duplicate_flag"] == 1
        methods = pd.DataFrame({
            "Method": ["Isolation Forest only", "Duplicate rule only", "Both"],
            "Claims": [int((mf & ~df_).sum()), int((~mf & df_).sum()), int((mf & df_).sum())],
        })
        left, right = st.columns([3, 1.3], gap="large")
        with left:
            t.chart_title(
                f"Isolation Forest alone flagged {methods['Claims'][0]:,} claims; "
                f"{methods['Claims'][2]:,} were flagged by both methods",
                "Claims flagged, by detection method")
            t.show(t.hbar(methods["Method"], methods["Claims"], methods["Claims"].map(lambda v: f"{v:,}"),
                          "%{y}<br>%{x:,} claims<extra></extra>", "Number of claims", height=220))
        with right:
            st.markdown('<div style="height:4.4rem"></div>', unsafe_allow_html=True)
            t.sidenote("A claim is flagged if either method marks it. Claims flagged by both "
                       "are counted once in the totals.")


def _segment_tab(seg):
    if not t.has_columns(seg, ["cluster", "flag_rate_%", "flagged_cost"], "anomaly_by_segment.csv"):
        return
    s = seg.copy()
    s["Segment"] = s["cluster"].map(t.segment_label)
    s = s.set_index("Segment").loc[t.segment_labels_in_order(s["cluster"])].reset_index()
    name = lambda c: t.SEGMENT_NAMES.get(int(c), f"Segment {int(c)}")

    low_i = int(s["flag_rate_%"].idxmin())
    top_i = int(s["flagged_cost"].idxmax())
    share_top = s.loc[top_i, "flagged_cost"] / s["flagged_cost"].sum() * 100

    rate_fig = t.hbar(s["Segment"], s["flag_rate_%"], s["flag_rate_%"].map(lambda v: f"{v:.1f}%"),
                      "%{y}<br>%{x:.1f}% of claims flagged<extra></extra>", "Claims flagged (%)",
                      height=300, ticksuffix="%")
    cost_fig = t.hbar(s["Segment"], s["flagged_cost"], s["flagged_cost"].map(t.short_money),
                      "%{y}<br>$%{x:,.0f}<extra></extra>", "Flagged claim cost ($)",
                      highlight=top_i, height=300, show_labels=False, tickprefix="$")
    _paired(
        [(f"{name(s.loc[low_i, 'cluster'])} claims are flagged least often "
          f"({s.loc[low_i, 'flag_rate_%']:.1f}%)", "Share of each segment's claims flagged"),
         (f"{name(s.loc[top_i, 'cluster'])} holds {share_top:.0f}% of flagged cost",
          "Total cost of flagged claims")],
        [rate_fig, cost_fig], widths=(1.25, 1),
    )

    seg_only = s[s["cluster"] != -1]
    if len(seg_only) >= 2:
        low = seg_only.sort_values("flag_rate_%").iloc[0]
        rest = seg_only[seg_only["cluster"] != low["cluster"]]["flag_rate_%"]
        top_cost = s.sort_values("flagged_cost").iloc[-1]
        share = top_cost["flagged_cost"] / s["flagged_cost"].sum() * 100
        st.caption(
            f"Segment {low['Segment']} has the lowest flag rate ({low['flag_rate_%']:.1f}%); the other "
            f"segments are between {rest.min():.1f}% and {rest.max():.1f}%. "
            f"Segment {top_cost['Segment']} holds {share:.0f}% of all flagged cost. "
            "Claims from patients without a segment are shown as Not clustered."
        )

    with st.expander("Segment table"):
        cols = ["Segment", "claims", "flagged", "flag_rate_%", "share_of_all_flags_%",
                "total_cost", "flagged_cost", "flagged_cost_%_of_segment"]
        st.dataframe(
            s[[c for c in cols if c in s.columns]], width="stretch", hide_index=True,
            column_config={
                "claims": st.column_config.NumberColumn("Claims", format="%,d"),
                "flagged": st.column_config.NumberColumn("Flagged", format="%,d"),
                "flag_rate_%": st.column_config.NumberColumn("Flag rate", format="%.1f%%"),
                "share_of_all_flags_%": st.column_config.NumberColumn("Share of all flags", format="%.1f%%"),
                "total_cost": st.column_config.NumberColumn("Total cost", format="$%,.0f"),
                "flagged_cost": st.column_config.NumberColumn("Flagged cost", format="$%,.0f"),
                "flagged_cost_%_of_segment": st.column_config.NumberColumn(
                    "Flagged cost, % of segment", format="%.1f%%"),
            },
        )


def _sensitivity_tab(sens, model_flags):
    if not t.has_columns(sens, ["inflation", "contamination", "detection_rate_%"],
                         "anomaly_sensitivity.csv"):
        return
    s = sens.sort_values(["contamination", "inflation"]).copy()
    levels = sorted(s["contamination"].unique())

    # The setting used in the final model: the one whose unchanged-claims run flags
    # the same number of claims as the Isolation Forest in anomaly_report.csv.
    chosen = None
    if model_flags is not None and "total_flagged" in s.columns:
        base = s[s["inflation"] == 1.0]
        if not base.empty:
            chosen = base.iloc[(base["total_flagged"] - model_flags).abs().argmin()]["contamination"]

    n_planted = None
    if "detected" in s.columns and (s["detected"] > 0).any():
        r = s[s["detected"] > 0].iloc[0]
        n_planted = round(r["detected"] / (r["detection_rate_%"] / 100))

    # Context settings in tan / green (light -> dark = more contamination); the setting used in rust.
    context = [t.TAN, t.GREEN, t.INK2]
    x_labels = [f"{v:g}×" for v in sorted(s["inflation"].unique())]
    fig = go.Figure()
    labels = []
    ci = 0
    for c in levels:
        d = s[s["contamination"] == c]
        used = c == chosen
        color = t.RUST if used else context[ci % len(context)]
        ci += 0 if used else 1
        name = f"{c * 100:g}% contamination" + (" (used)" if used else "")
        fig.add_scatter(
            x=d["inflation"].map(lambda v: f"{v:g}×"), y=d["detection_rate_%"], mode="lines+markers",
            name=name, line=dict(color=color, width=3 if used else 1.8), marker=dict(size=7 if used else 6),
            hovertemplate=f"{name}<br>Inflated %{{x}}<br>%{{y:.1f}}% caught<extra></extra>",
        )
        labels.append((float(d["detection_rate_%"].iloc[-1]), name, color))
    fig.update_xaxes(categoryorder="array", categoryarray=x_labels)
    t.style(fig, x_title="Inflation factor (1× = unchanged)", y_title="Detection rate (%)",
            height=420, legend=False)
    fig.update_yaxes(range=[0, 105], ticksuffix="%")
    t.end_labels(fig, labels, x=x_labels[-1], min_gap=6)

    title = "Share of planted inflated claims caught"
    if chosen is not None:
        c = s[s["contamination"] == chosen]
        big = c[c["inflation"] >= 5]["detection_rate_%"]
        if len(big):
            title = (f"At the {chosen * 100:g}% setting used, overcharges of 5× and above are caught "
                     f"{big.min():.0f}–{big.max():.0f}% of the time")
    sub = ("Share of " + (f"{n_planted:,} " if n_planted else "") +
           "planted inflated claims caught, by inflation factor and contamination setting")
    t.chart_title(title, sub)
    t.show(fig)

    msg = (f"{n_planted:,} real claims were inflated in place " if n_planted else
           "Real claims were inflated in place ")
    msg += f"and Isolation Forest was run at {len(levels)} contamination settings. "
    if chosen is not None:
        c = s[s["contamination"] == chosen]
        big, small = c[c["inflation"] >= 5]["detection_rate_%"], c[c["inflation"] <= 2]["detection_rate_%"]
        if len(big) and len(small):
            msg += (f"At the {chosen * 100:g}% setting used, large overcharges (5× and above) are caught "
                    f"{big.min():.0f}–{big.max():.0f}% of the time, but small ones (2× or less) only "
                    f"{small.max():.0f}% at most. ")
    msg += "Higher contamination catches more but also flags more normal claims."
    st.caption(msg)


def _explore_tab(report, clusters):
    r = report.copy()
    if clusters is not None:
        seg_map = clusters.drop_duplicates("PATIENT").set_index("PATIENT")["cluster"]
        r["cluster"] = r["patient"].map(seg_map).fillna(-1).astype(int)
    else:
        r["cluster"] = -1
    r["Segment"] = r["cluster"].map(t.segment_label)

    c1, c2, c3 = st.columns([2, 2, 1])
    reasons = sorted(r["reason"].unique())
    segs = t.segment_labels_in_order(r["cluster"])
    pick_reason = c1.multiselect("Reason", reasons, default=reasons, key="an_reason")
    pick_seg = c2.multiselect("Segment", segs, default=segs, key="an_seg")
    min_cost = c3.number_input("Minimum claim cost ($)", min_value=0.0, value=0.0, step=100.0,
                               key="an_min")
    f = r[r["reason"].isin(pick_reason) & r["Segment"].isin(pick_seg) & (r["claim_cost"] >= min_cost)]
    f = f.sort_values("claim_cost", ascending=False)
    cols = [c for c in REPORT_COLUMNS if c in f.columns]

    st.caption(f"{len(f):,} of {len(r):,} flagged claims shown, highest cost first. "
               "Every row is flagged for review, not confirmed as wrong.")
    st.dataframe(
        f[cols], width="stretch", hide_index=True, height=440,
        column_config={
            "CLAIMID": "Claim ID", "patient": "Patient",
            "claim_cost": st.column_config.NumberColumn("Claim cost", format="$%,.2f"),
            "line_items": "Line items", "reason": "Reason",
            "model_flag": st.column_config.CheckboxColumn("Isolation Forest"),
            "duplicate_flag": st.column_config.CheckboxColumn("Duplicate rule"),
            "anomaly_score": st.column_config.NumberColumn("Anomaly score", format="%.3f"),
            "price_ratio": st.column_config.NumberColumn("Price ratio", format="%.2f"),
            "repeats": "Repeats",
        },
    )
    t.download(f[cols], "Download filtered claims", "claims_flagged_for_review.csv", "dl_an")


def render():
    t.page_header(
        "Claims Anomalies",
        "Unusual claims found by Isolation Forest and a duplicate-claim rule. "
        "A flag means “worth a second look”, not confirmed fraud or error.",
    )
    claims = t.load_csv("claims_anomalies.csv")
    report = t.load_csv("anomaly_report.csv")
    if report is not None and t.has_columns(report, ["claim_cost", "reason"], "anomaly_report.csv"):
        report = _clean_reasons(report)
    else:
        report = None

    if claims is not None and t.has_columns(claims, ["anomaly_label"], "claims_anomalies.csv"):
        n, flagged = len(claims), int((claims["anomaly_label"] == 1).sum())
        t.kpi_row([
            ("Claims analysed", f"{n:,}"),
            ("Flagged for review", f"{flagged:,}"),
            ("Share flagged", f"{flagged / n * 100:.2f}%" if n else "–"),
            ("Cost of flagged claims",
             t.short_money(report["claim_cost"].sum()) if report is not None else "–",
             "Total billed cost of all claims flagged for review."),
        ])

    tabs = st.tabs(["Why flagged", "By segment", "Detection sensitivity", "Explore claims"])
    with tabs[0]:
        if report is not None:
            _why_tab(report)
    with tabs[1]:
        seg = t.load_csv("anomaly_by_segment.csv")
        if seg is not None:
            _segment_tab(seg)
    with tabs[2]:
        sens = t.load_csv("anomaly_sensitivity.csv")
        if sens is not None:
            model_flags = (int(report["model_flag"].sum())
                           if report is not None and "model_flag" in report.columns else None)
            _sensitivity_tab(sens, model_flags)
    with tabs[3]:
        if report is not None:
            clusters = t.load_csv("patient_clusters.csv")
            _explore_tab(report, clusters)
