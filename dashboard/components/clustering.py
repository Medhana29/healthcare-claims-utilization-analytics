"""Patient Clustering page."""
import plotly.graph_objects as go
import streamlit as st

from dashboard.components import theme as t

PROFILE_COLUMNS = {
    "Segment": "Segment",
    "members": "Members",
    "pct_members": "% of members",
    "pct_spend": "% of spend",
    "mean_annual_cost": "Mean annual cost ($)",
    "median_annual_cost": "Median annual cost ($)",
    "median_age": "Median age",
    "encounters_per_year": "Encounters / year",
    "er_visits_per_year": "ER visits / year",
    "inpatient_days_per_year": "Inpatient days / year",
    "active_conditions": "Active conditions",
    "medications": "Medications",
}

FEATURE_COLUMNS = [
    "PATIENT", "Segment", "AGE", "AGE_GROUP", "GENDER", "n_encounters", "annual_cost",
    "annual_out_of_pocket", "n_active_conditions", "n_medications", "n_procedures",
    "er_visits_per_year", "inpatient_days_per_year",
]


def _segments_tab(profiles, n_excluded):
    if not t.has_columns(profiles, ["cluster", "members", "mean_annual_cost"], "cluster_profiles.csv"):
        return
    p = profiles.copy()
    p["Segment"] = p["cluster"].map(t.segment_label)
    p = p.set_index("Segment").loc[t.segment_labels_in_order(p["cluster"])].reset_index()
    name = lambda c: t.SEGMENT_NAMES.get(int(c), f"Segment {int(c)}")

    big = p.loc[p["members"].idxmax()]
    hi, lo = p.loc[p["mean_annual_cost"].idxmax()], p.loc[p["mean_annual_cost"].idxmin()]
    ratio = hi["mean_annual_cost"] / lo["mean_annual_cost"] if lo["mean_annual_cost"] else None

    c1, c2 = st.columns([5, 6], gap="large")
    with c1:
        t.chart_title(f"{name(big['cluster'])} is the largest segment, with {int(big['members']):,} patients",
                      "Patients per segment")
        t.show(t.hbar(p["Segment"], p["members"], p["members"].map(lambda v: f"{v:,}"),
                      "%{y}<br>%{x:,} patients<extra></extra>", "Patients", height=300))
    with c2:
        title = f"{name(hi['cluster'])} patients cost {t.round_money(hi['mean_annual_cost'])} a year on average"
        if ratio:
            title += f", {ratio:.0f}× the {name(lo['cluster'])} segment"
        t.chart_title(title, "Mean annual billed cost per patient")
        t.show(t.hbar(p["Segment"], p["mean_annual_cost"], p["mean_annual_cost"].map(t.short_money),
                      "%{y}<br>$%{x:,.0f} a year<extra></extra>", "Mean annual cost ($)",
                      highlight=int(p.index[p["Segment"] == hi["Segment"]][0]), height=300,
                      tickprefix="$"))

    if n_excluded:
        st.caption(f"{n_excluded:,} patients are labelled −1 **Not clustered**: they were outside "
                   "the analysis window. This is not a fifth K-Means segment.")

    t.section_title("Segment profiles")
    cols = [c for c in PROFILE_COLUMNS if c in p.columns]
    table = p[cols].rename(columns=PROFILE_COLUMNS)
    st.dataframe(
        table, width="stretch", hide_index=True,
        column_config={
            "% of members": st.column_config.NumberColumn(format="%.1f%%"),
            "% of spend": st.column_config.NumberColumn(format="%.1f%%"),
            "Mean annual cost ($)": st.column_config.NumberColumn(format="$%,.0f"),
            "Median annual cost ($)": st.column_config.NumberColumn(format="$%,.0f"),
            "Encounters / year": st.column_config.NumberColumn(format="%.1f"),
            "ER visits / year": st.column_config.NumberColumn(format="%.2f"),
            "Inpatient days / year": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def _algorithms_tab(metrics):
    m = metrics.rename(columns={
        "method": "Method", "clusters": "Clusters", "noise_%": "Noise (%)",
        "silhouette": "Silhouette ↑",
        "davies_bouldin": "Davies-Bouldin ↓",
        "calinski_harabasz": "Calinski-Harabasz ↑",
    })
    t.chart_title(f"{len(metrics)} clustering methods compared",
                  "Internal validity scores for each method. ↑ higher is better, ↓ lower is better")
    st.dataframe(
        m, width="stretch", hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.3f")
                       for c in m.columns if c.endswith(("↑", "↓"))},
    )
    text = "<b>K-Means (k=4) was used for the segments.</b> "
    if {"method", "noise_%", "silhouette"}.issubset(metrics.columns):
        db = metrics[metrics["method"].str.startswith("DBSCAN")]
        if not db.empty:
            row = db.iloc[0]
            if row["silhouette"] >= metrics["silhouette"].max():
                text += "DBSCAN has the highest silhouette"
            else:
                text += f"DBSCAN's silhouette is {row['silhouette']:.3f}"
            text += (
                f", but its score leaves out the {row['noise_%']:.1f}% of patients it marks as noise, "
                f"and it finds only {int(row['clusters'])} clusters. So its score is not directly "
                "comparable with K-Means and hierarchical clustering, which assign every patient."
            )
    left, _ = st.columns([2, 1])
    with left:
        t.sidenote(text)


def _explore_tab(features, clusters):
    seg_options = t.segment_labels_in_order(features["cluster"])
    c1, c2 = st.columns([2, 1])
    chosen = c1.multiselect("Segment", seg_options, default=seg_options, key="clu_seg")
    ages = sorted(features["AGE_GROUP"].dropna().unique()) if "AGE_GROUP" in features else []
    chosen_age = c2.multiselect("Age group", ages, default=ages, key="clu_age") if ages else []

    f = features.copy()
    f["Segment"] = f["cluster"].map(t.segment_label)
    f = f[f["Segment"].isin(chosen)]
    if ages:
        f = f[f["AGE_GROUP"].isin(chosen_age)]
    f = f.sort_values("annual_cost", ascending=False)
    cols = [c for c in FEATURE_COLUMNS if c in f.columns]

    st.caption(f"{len(f):,} patients shown, highest annual cost first.")
    st.dataframe(
        f[cols], width="stretch", hide_index=True, height=420,
        column_config={
            "annual_cost": st.column_config.NumberColumn("Annual cost ($)", format="$%,.0f"),
            "annual_out_of_pocket": st.column_config.NumberColumn("Annual out of pocket ($)", format="$%,.0f"),
            "er_visits_per_year": st.column_config.NumberColumn("ER visits / year", format="%.2f"),
            "inpatient_days_per_year": st.column_config.NumberColumn("Inpatient days / year", format="%.2f"),
        },
    )
    t.download(f[cols], "Download filtered patients", "patient_segments_filtered.csv", "dl_clu")

    if clusters is not None:
        excluded = clusters[clusters["cluster"] == -1]
        with st.expander(f"Not clustered patients ({len(excluded):,})"):
            st.write("These patients were outside the analysis window, so they have no segment "
                     "and no utilisation features.")
            st.dataframe(excluded, width="stretch", hide_index=True, height=300)
            t.download(excluded, "Download not clustered patients", "patients_not_clustered.csv",
                       "dl_clu_ex")


def render():
    t.page_header(
        "Patient Clustering",
        "Patients grouped into segments by how much care they use and what it costs.",
    )
    clusters = t.load_csv("patient_clusters.csv")
    metrics = t.load_csv("cluster_metrics.csv")

    n_excluded = 0
    if clusters is not None and t.has_columns(clusters, ["PATIENT", "cluster"], "patient_clusters.csv"):
        clustered = clusters[clusters["cluster"] != -1]
        n_excluded = clusters.loc[clusters["cluster"] == -1, "PATIENT"].nunique()
        sil = "–"
        if metrics is not None and {"method", "silhouette"}.issubset(metrics.columns):
            km = metrics[metrics["method"].str.startswith("K-Means")]
            if not km.empty:
                sil = f"{km['silhouette'].iloc[0]:.2f}"
        t.kpi_row([
            ("Patients clustered", f"{clustered['PATIENT'].nunique():,}"),
            ("Not clustered", f"{n_excluded:,}", "Outside the analysis window (label −1)."),
            ("K-Means segments", f"{clustered['cluster'].nunique()}"),
            ("K-Means silhouette", sil, "From −1 to 1; higher means better-separated segments."),
        ])

    tab1, tab2, tab3 = st.tabs(["Segments", "Algorithm comparison", "Explore patients"])
    with tab1:
        profiles = t.load_csv("cluster_profiles.csv")
        if profiles is not None:
            _segments_tab(profiles, n_excluded)
    with tab2:
        if metrics is not None:
            _algorithms_tab(metrics)
    with tab3:
        features = t.load_csv("patient_features.csv")
        if features is not None and t.has_columns(features, ["cluster", "annual_cost"],
                                                  "patient_features.csv"):
            _explore_tab(features, clusters)
