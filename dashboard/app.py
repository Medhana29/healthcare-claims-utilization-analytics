import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Healthcare Claims & Utilization Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. FILE PATHS AND DATA LOADING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(BASE_DIR))
OUTPUT_DIR = BASE_DIR / "outputs"


@st.cache_data
def load_data(filename):
    file_path = OUTPUT_DIR / filename

    if file_path.exists():
        return pd.read_csv(file_path)

    return pd.DataFrame()


patient_clusters = load_data("patient_clusters.csv")
patient_features = load_data("patient_features.csv")
cluster_profiles = load_data("cluster_profiles.csv")
cluster_metrics = load_data("cluster_metrics.csv")

claims_anomalies = load_data("claims_anomalies.csv")
anomaly_report = load_data("anomaly_report.csv")

anomaly_by_segment = load_data("anomaly_by_segment.csv")
anomaly_sensitivity = load_data("anomaly_sensitivity.csv")

predictions = load_data("predictions.csv")
model_evaluation = load_data("model_evaluation.csv")
claim_count_predictions = load_data("claim_count_predictions.csv")
claim_count_model_evaluation = load_data("claim_count_model_evaluation.csv")
forecast_window_evaluation = load_data("forecast_window_evaluation.csv")
claim_count_window_evaluation = load_data("claim_count_window_evaluation.csv")
monthly_forecasting_data = load_data("monthly_forecasting_data.csv")


# ============================================================
# 3. HEADER
# ============================================================

st.title("🏥 Healthcare Claims & Utilization Analytics")

st.markdown(
    """
    An AI/ML-based healthcare analytics platform for understanding
    patient utilization patterns, detecting unusual claims,
    and predicting healthcare expenditure.
    """
)

st.caption("Dataset: Synthea Synthetic Healthcare Records")

# ============================================================
# 4. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🏥 Healthcare Analytics")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Patient Clustering",
        "Claims Anomalies",
        "Forecasting & Prediction",
        "Claims Copilot"
    ]
)

st.sidebar.divider()

st.sidebar.caption("AI/ML Healthcare Analytics Project")


# ============================================================
# 5. OVERVIEW
# ============================================================

if page == "Overview":

    st.header("Project Overview")

    # Patient statistics
    if not patient_clusters.empty:

        total_patients = patient_clusters["PATIENT"].nunique()

        clustered_data = patient_clusters[
            patient_clusters["cluster"] != -1
        ]

        excluded_data = patient_clusters[
            patient_clusters["cluster"] == -1
        ]

        clustered_patients = clustered_data["PATIENT"].nunique()
        excluded_patients = excluded_data["PATIENT"].nunique()

        total_clusters = clustered_data["cluster"].nunique()

    else:
        total_patients = 0
        clustered_patients = 0
        excluded_patients = 0
        total_clusters = 0

    # Claims statistics
    total_claims = (
        claims_anomalies["CLAIM_ID"].nunique()
        if not claims_anomalies.empty
        else 0
    )

    potential_anomalies = (
        int((claims_anomalies["anomaly_label"] == 1).sum())
        if not claims_anomalies.empty
        else 0
    )

    anomaly_percentage = (
        potential_anomalies / len(claims_anomalies) * 100
        if not claims_anomalies.empty
        else 0
    )

    # KPI row 1
    st.subheader("Key Statistics")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Patients", f"{total_patients:,}")
    c2.metric("Patients Clustered", f"{clustered_patients:,}")
    c3.metric("Excluded Patients", f"{excluded_patients:,}")
    c4.metric("K-Means Clusters", total_clusters)

    # KPI row 2
    c5, c6, c7 = st.columns(3)

    c5.metric("Claims Analyzed", f"{total_claims:,}")
    c6.metric("Potential Anomalies", f"{potential_anomalies:,}")
    c7.metric("Anomaly Percentage", f"{anomaly_percentage:.2f}%")

    st.caption(
        "Excluded patients were outside the clustering analysis window. "
        "Potential anomalies are records flagged for human review, "
        "not confirmed fraud."
    )

    st.divider()

    # Module descriptions
    st.subheader("Project Modules")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### 👥 Patient Clustering")
        st.write(
            "Groups patients according to healthcare utilization "
            "and expenditure patterns using K-Means clustering."
        )

    with c2:
        st.markdown("### 🔎 Claims Anomaly Detection")
        st.write(
            "Identifies unusual claims using Isolation Forest "
            "and duplicate detection."
        )

    with c3:
        st.markdown("### 📈 Expenditure Prediction")
        st.write(
            "Uses machine learning to estimate monthly "
            "healthcare expenditure."
        )

    st.divider()

    # Expenditure overview chart
    if not predictions.empty:

        overview_data = predictions.copy()

        overview_data["month"] = pd.to_datetime(
            overview_data["month"],
            errors="coerce"
        )

        overview_data = overview_data.dropna(
            subset=["month"]
        ).sort_values("month")

        st.subheader("Monthly Expenditure Trend")

        fig = px.line(
            overview_data,
            x="month",
            y=["actual_expenditure", "predicted_expenditure"],
            markers=True,
            title="Actual vs Predicted Monthly Expenditure",
            labels={
                "value": "Expenditure",
                "month": "Month",
                "variable": "Series"
            }
        )

        st.plotly_chart(fig, use_container_width=True)


# ============================================================
# 6. PATIENT CLUSTERING
# ============================================================

elif page == "Patient Clustering":

    st.header("👥 Patient Utilization & Clustering")

    if not patient_clusters.empty:

        # Separate clustered and excluded patients
        clustered_data = patient_clusters[
            patient_clusters["cluster"] != -1
        ].copy()

        excluded_data = patient_clusters[
            patient_clusters["cluster"] == -1
        ].copy()

        total_clustered = clustered_data["PATIENT"].nunique()
        total_excluded = excluded_data["PATIENT"].nunique()

        # KPIs
        c1, c2, c3 = st.columns(3)

        c1.metric("Patients Clustered", f"{total_clustered:,}")
        c2.metric("Excluded Patients", f"{total_excluded:,}")
        c3.metric(
            "K-Means Clusters",
            clustered_data["cluster"].nunique()
        )

        st.divider()

        # Cluster distribution
        st.subheader("Patient Distribution Across Clusters")

        cluster_counts = (
            clustered_data["cluster"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        cluster_counts.columns = ["Cluster", "Patients"]

        fig = px.bar(
            cluster_counts,
            x="Cluster",
            y="Patients",
            color="Cluster",
            text="Patients",
            title="Distribution Across Four K-Means Clusters"
        )

        fig.update_traces(textposition="outside")

        st.plotly_chart(fig, use_container_width=True)

        st.info(
            f"{total_excluded:,} patients were excluded from clustering "
            "because they were outside the analysis window. "
            "Label -1 represents these patients, not a fifth K-Means cluster."
        )

        # Cluster profiles
        st.divider()

        st.subheader("Cluster Profiles")

        if not cluster_profiles.empty:

            st.dataframe(
                cluster_profiles,
                use_container_width=True,
                hide_index=True
            )

        # Cluster spend comparison
        if (
            not cluster_profiles.empty
            and "mean_annual_cost" in cluster_profiles.columns
        ):

            st.subheader("Average Annual Cost by Cluster")

            fig = px.bar(
                cluster_profiles,
                x="cluster",
                y="mean_annual_cost",
                color="cluster",
                text_auto=".2s",
                title="Mean Annual Cost Across Patient Clusters",
                hover_data=["name", "members"]
            )

            st.plotly_chart(fig, use_container_width=True)

        # Clustering metrics
        st.divider()

        st.subheader("Clustering Algorithm Evaluation")

        if not cluster_metrics.empty:

            st.dataframe(
                cluster_metrics,
                use_container_width=True,
                hide_index=True
            )

        # Patient filtering
        st.divider()

        st.subheader("Explore Patient Assignments")

        available_clusters = sorted(
            clustered_data["cluster"].dropna().unique().tolist()
        )

        selected_cluster = st.selectbox(
            "Select a cluster",
            ["All"] + available_clusters
        )

        filtered_data = clustered_data.copy()

        if selected_cluster != "All":

            filtered_data = filtered_data[
                filtered_data["cluster"] == selected_cluster
            ]

        st.write(f"Patients displayed: {len(filtered_data):,}")

        st.dataframe(
            filtered_data,
            use_container_width=True,
            hide_index=True
        )

        # Download assignments
        st.download_button(
            "Download Patient Cluster Assignments",
            data=filtered_data.to_csv(index=False).encode("utf-8"),
            file_name="patient_clusters_filtered.csv",
            mime="text/csv"
        )

        # Excluded patient details
        with st.expander("View Excluded Patients (Label -1)"):

            st.write(
                "These patients were outside the analysis window "
                "and were not clustered."
            )

            st.dataframe(
                excluded_data,
                use_container_width=True,
                hide_index=True
            )

        # Patient feature exploration
        if not patient_features.empty:

            st.divider()

            st.subheader("Patient Utilization Features")

            feature_columns = [
                "AGE",
                "AGE_GROUP",
                "n_encounters",
                "annual_cost",
                "n_active_conditions",
                "n_medications",
                "n_procedures",
                "er_visits_per_year",
                "cluster_name"
            ]

            available_columns = [
                col for col in feature_columns
                if col in patient_features.columns
            ]

            st.dataframe(
                patient_features[available_columns],
                use_container_width=True,
                hide_index=True
            )

    else:
        st.warning("Patient clustering data not found.")


# ============================================================
# 7. CLAIMS ANOMALY DETECTION
# ============================================================

elif page == "Claims Anomalies":

    st.header("🔎 Claims Anomaly Detection")

    if not claims_anomalies.empty:

        # Overall statistics
        total_claims = len(claims_anomalies)

        flagged = claims_anomalies[
            claims_anomalies["anomaly_label"] == 1
        ]

        normal = claims_anomalies[
            claims_anomalies["anomaly_label"] == 0
        ]

        total_flagged = len(flagged)
        total_normal = len(normal)

        percentage = (
            total_flagged / total_claims * 100
            if total_claims > 0
            else 0
        )

        # Detailed report method statistics
        model_flags = (
            int(anomaly_report["model_flag"].sum())
            if "model_flag" in anomaly_report.columns
            else 0
        )

        duplicate_flags = (
            int(anomaly_report["duplicate_flag"].sum())
            if "duplicate_flag" in anomaly_report.columns
            else 0
        )

        both_flags = (
            int(
                (
                    (anomaly_report["model_flag"] == 1) &
                    (anomaly_report["duplicate_flag"] == 1)
                ).sum()
            )
            if {"model_flag", "duplicate_flag"}.issubset(
                anomaly_report.columns
            )
            else 0
        )

        # KPI row
        st.subheader("Anomaly Detection Overview")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Claims", f"{total_claims:,}")
        c2.metric("Potential Anomalies", f"{total_flagged:,}")
        c3.metric("Normal Claims", f"{total_normal:,}")
        c4.metric("Flagged Percentage", f"{percentage:.2f}%")

        st.caption(
            "A claim is flagged if Isolation Forest or duplicate "
            "detection identifies it as unusual."
        )

        st.divider()

        # Method breakdown
        st.subheader("Detection Method Breakdown")

        c1, c2, c3 = st.columns(3)

        c1.metric("Isolation Forest Flags", f"{model_flags:,}")
        c2.metric("Possible Duplicate Flags", f"{duplicate_flags:,}")
        c3.metric("Flagged by Both", f"{both_flags:,}")

        st.write(
            "Final anomaly labels combine both detection methods. "
            "Claims flagged by both methods are counted only once."
        )

        # Pie chart
        st.divider()

        st.subheader("Normal vs Potentially Anomalous Claims")

        distribution = pd.DataFrame({
            "Category": [
                "Potential Anomalies",
                "Normal Claims"
            ],
            "Count": [
                total_flagged,
                total_normal
            ]
        })

        fig = px.pie(
            distribution,
            names="Category",
            values="Count",
            hole=0.45,
            title="Distribution of Claims"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Method comparison
        st.subheader("Anomaly Detection Method Comparison")

        methods = pd.DataFrame({
            "Method": [
                "Isolation Forest",
                "Duplicate Detection"
            ],
            "Flagged Claims": [
                model_flags,
                duplicate_flags
            ]
        })

        fig = px.bar(
            methods,
            x="Method",
            y="Flagged Claims",
            color="Method",
            text="Flagged Claims",
            title="Claims Flagged by Each Method"
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Claims anomaly output not found.")

    # Detailed report
    st.divider()

    st.subheader("Reasons for Flagging")

    if not anomaly_report.empty:

        if "reason" in anomaly_report.columns:

            reason_data = anomaly_report.copy()

            reason_data["reason"] = (
                reason_data["reason"]
                .fillna("Not specified")
                .str.strip()
            )

            reason_counts = (
                reason_data["reason"]
                .value_counts()
                .reset_index()
            )

            reason_counts.columns = ["Reason", "Count"]

            fig = px.bar(
                reason_counts,
                x="Count",
                y="Reason",
                orientation="h",
                text="Count",
                title="Reasons for Flagging Claims"
            )

            fig.update_layout(
                yaxis={"categoryorder": "total ascending"}
            )

            st.plotly_chart(fig, use_container_width=True)

        # Score distribution
        if "anomaly_score" in anomaly_report.columns:

            st.subheader("Anomaly Score Distribution")

            fig = px.histogram(
                anomaly_report,
                x="anomaly_score",
                nbins=30,
                title="Distribution of Anomaly Scores"
            )

            st.plotly_chart(fig, use_container_width=True)

        # Filtering
        st.divider()

        st.subheader("Explore Potentially Anomalous Claims")

        filtered_report = anomaly_report.copy()

        if "reason" in filtered_report.columns:

            reasons = sorted(
                filtered_report["reason"]
                .dropna()
                .unique()
                .tolist()
            )

            selected_reason = st.selectbox(
                "Filter by anomaly reason",
                ["All"] + reasons
            )

            if selected_reason != "All":

                filtered_report = filtered_report[
                    filtered_report["reason"] == selected_reason
                ]

        display_columns = [
            "CLAIMID",
            "patient",
            "claim_cost",
            "line_items",
            "anomaly_score",
            "reason",
            "duplicate_flag",
            "model_flag"
        ]

        display_columns = [
            col for col in display_columns
            if col in filtered_report.columns
        ]

        st.write(
            f"Records displayed: {len(filtered_report):,}"
        )

        st.dataframe(
            filtered_report[display_columns],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Anomaly Report",
            data=filtered_report.to_csv(index=False).encode("utf-8"),
            file_name="anomaly_report.csv",
            mime="text/csv"
        )

    else:
        st.warning("Detailed anomaly report not found.")

    
    # ---------- Flagged claims by patient segment ----------
    st.divider()
    st.subheader("Flagged Claims by Patient Segment")

    if not anomaly_by_segment.empty:
        seg = anomaly_by_segment.copy()
        seg["Segment"] = seg["cluster"].apply(
            lambda c: "Not clustered" if c == -1 else f"Segment {c}"
        )

        col1, col2 = st.columns(2)

        with col1:
            fig = px.bar(
                seg, x="Segment", y="flag_rate_%", text="flag_rate_%",
                hover_data=["segment"],
                title="Share of Claims Flagged (%)"
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = px.bar(
                seg, x="Segment", y="flagged_cost",
                hover_data=["segment"],
                title="Total Cost of Flagged Claims"
            )
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            seg[["Segment", "segment", "claims", "flagged", "flag_rate_%",
                 "share_of_all_flags_%", "flagged_cost",
                 "flagged_cost_%_of_segment"]],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Flags are spread evenly across the three active segments (about 3%), "
            "but the high-cost segment holds most of the flagged cost. "
            "Claims from patients without a segment are shown as 'Not clustered'."
        )
    else:
        st.info("Segment breakdown not found (outputs/anomaly_by_segment.csv).")

    # ---------- Detection sensitivity ----------
    st.divider()
    st.subheader("How Well Does the Model Detect Overcharges?")

    if not anomaly_sensitivity.empty:
        sens = anomaly_sensitivity.copy()
        sens["Contamination"] = (sens["contamination"] * 100).round().astype(int).astype(str) + "%"

        fig = px.line(
            sens, x="inflation", y="detection_rate_%",
            color="Contamination", markers=True,
            title="Share of Planted Inflated Claims Caught (%)",
            labels={"inflation": "Inflation factor (1 = unchanged)",
                    "detection_rate_%": "Detection rate (%)"}
        )
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "200 real claims were inflated in place and Isolation Forest was run at "
            "three settings. At the chosen 2% setting, large overcharges (5x and above) "
            "are caught about 92-96% of the time, but small ones (2x or less) are mostly "
            "missed. Higher contamination catches more but flags more normal claims."
        )
    else:
        st.info("Sensitivity results not found (outputs/anomaly_sensitivity.csv).")
# ============================================================
# 8. EXPENDITURE PREDICTION
# ============================================================

elif page == "Forecasting & Prediction":

    st.header("📈 Healthcare Expenditure Prediction")

    if not predictions.empty:

        prediction_data = predictions.copy()

        prediction_data["month"] = pd.to_datetime(
            prediction_data["month"],
            errors="coerce"
        )

        prediction_data = prediction_data.dropna(
            subset=["month"]
        ).sort_values("month")

        # Actual vs predicted chart
        st.subheader("Actual vs Predicted Monthly Expenditure")

        fig = px.line(
            prediction_data,
            x="month",
            y=[
                "actual_expenditure",
                "predicted_expenditure"
            ],
            markers=True,
            title="Monthly Expenditure Comparison",
            labels={
                "value": "Expenditure",
                "month": "Month",
                "variable": "Series"
            }
        )

        fig.update_layout(
            legend_title="Expenditure Type",
            xaxis_title="Month",
            yaxis_title="Expenditure"
        )

        st.plotly_chart(fig, use_container_width=True)

        # Error calculation
        prediction_data["absolute_error"] = (
            prediction_data["actual_expenditure"] -
            prediction_data["predicted_expenditure"]
        ).abs()

        # Prediction KPIs
        st.subheader("Prediction Summary")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Mean Absolute Error",
            f"{prediction_data['absolute_error'].mean():,.2f}"
        )

        c2.metric(
            "Average Actual Expenditure",
            f"{prediction_data['actual_expenditure'].mean():,.2f}"
        )

        c3.metric(
            "Prediction Months",
            f"{len(prediction_data):,}"
        )

        # Prediction table
        st.divider()

        st.subheader("Prediction Results")

        display_predictions = prediction_data.copy()

        display_predictions["month"] = (
            display_predictions["month"].dt.strftime("%Y-%m")
        )

        st.dataframe(
            display_predictions,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Prediction Results",
            data=display_predictions.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv"
        )

        # Error visualization
        st.subheader("Prediction Error by Month")

        error_fig = px.bar(
            prediction_data,
            x="month",
            y="absolute_error",
            title="Absolute Prediction Error",
            labels={
                "absolute_error": "Absolute Error",
                "month": "Month"
            }
        )

        st.plotly_chart(error_fig, use_container_width=True)

    else:
        st.warning("Prediction results not found.")

    # Model evaluation
    st.divider()

    st.subheader("Machine Learning Model Evaluation")

    if not model_evaluation.empty:

        st.dataframe(
            model_evaluation,
            use_container_width=True,
            hide_index=True
        )

        # MAE
        if "MAE" in model_evaluation.columns:

            fig = px.bar(
                model_evaluation,
                x="Model",
                y="MAE",
                color="Model",
                title="Model Comparison - MAE"
            )

            st.plotly_chart(fig, use_container_width=True)

        # RMSE
        if "RMSE" in model_evaluation.columns:

            fig = px.bar(
                model_evaluation,
                x="Model",
                y="RMSE",
                color="Model",
                title="Model Comparison - RMSE"
            )

            st.plotly_chart(fig, use_container_width=True)

        # R2
        if "R2 Score" in model_evaluation.columns:

            fig = px.bar(
                model_evaluation,
                x="Model",
                y="R2 Score",
                color="Model",
                title="Model Comparison - R² Score"
            )

            st.plotly_chart(fig, use_container_width=True)

        st.info(
            "The Random Forest model achieved lower MAE and RMSE "
            "than the tested baseline models. However, its negative "
            "test-set R² indicates limited predictive performance. "
            "Interpret predictions with caution."
        )

    else:
        st.warning("Model evaluation file not found.")

    # Full historical monthly series (context for the test-period forecasts)
    if not monthly_forecasting_data.empty:
        history = monthly_forecasting_data.copy()
        if "month" in history.columns:
            history["month"] = pd.to_datetime(history["month"], errors="coerce")
            history = history.dropna(subset=["month"]).sort_values("month")
            st.divider()
            st.subheader("Historical Monthly Utilization and Expenditure")
            history_tabs = st.tabs(["Expenditure", "Claim Volume"])
            with history_tabs[0]:
                if "actual_expenditure" in history.columns:
                    hist_fig = px.line(
                        history, x="month", y="actual_expenditure", markers=False,
                        title="Historical Monthly Billed Expenditure",
                        labels={"month": "Month", "actual_expenditure": "Expenditure"}
                    )
                    st.plotly_chart(hist_fig, use_container_width=True)
            with history_tabs[1]:
                if "total_claims" in history.columns:
                    hist_claim_fig = px.line(
                        history, x="month", y="total_claims", markers=False,
                        title="Historical Monthly Claim Volume",
                        labels={"month": "Month", "total_claims": "Number of claims"}
                    )
                    st.plotly_chart(hist_claim_fig, use_container_width=True)

    # ------------------------------------------------------------
    # Claim-count forecasting
    # ------------------------------------------------------------
    st.divider()
    st.header("Monthly Claim-Count Forecasting")
    st.caption(
        "This section forecasts the number of claims per month. "
        "It is evaluated separately from expenditure forecasting."
    )

    if not claim_count_predictions.empty:
        claim_data = claim_count_predictions.copy()
        claim_data["month"] = pd.to_datetime(claim_data["month"], errors="coerce")
        claim_data = claim_data.dropna(subset=["month"]).sort_values("month")

        claim_actual_col = "actual_claims"
        claim_model_cols = [
            col for col in claim_data.columns
            if col not in ["month", claim_actual_col]
        ]

        if claim_actual_col in claim_data.columns and claim_model_cols:
            selected_claim_models = st.multiselect(
                "Select claim-count forecast models to display",
                options=claim_model_cols,
                default=[c for c in ["linear_regression", "naive_forecast"] if c in claim_model_cols]
                    or claim_model_cols[:2],
                key="claim_count_models"
            )
            chart_cols = [claim_actual_col] + selected_claim_models
            claim_chart = px.line(
                claim_data,
                x="month",
                y=chart_cols,
                markers=True,
                title="Actual vs Predicted Monthly Claim Count",
                labels={"value": "Number of claims", "month": "Month", "variable": "Series"}
            )
            claim_chart.update_layout(legend_title="Series", xaxis_title="Month", yaxis_title="Claims")
            st.plotly_chart(claim_chart, use_container_width=True)

            if selected_claim_models:
                chosen_model = st.selectbox(
                    "Choose a model for the claim-count error view",
                    selected_claim_models,
                    key="claim_count_error_model"
                )
                claim_data["absolute_error"] = (
                    claim_data[claim_actual_col] - claim_data[chosen_model]
                ).abs()
                k1, k2, k3 = st.columns(3)
                k1.metric("Mean Absolute Error", f"{claim_data['absolute_error'].mean():,.2f} claims")
                k2.metric("Average Actual Claims", f"{claim_data[claim_actual_col].mean():,.1f}")
                k3.metric("Months Evaluated", f"{len(claim_data):,}")

                claim_error_fig = px.bar(
                    claim_data,
                    x="month",
                    y="absolute_error",
                    title=f"Monthly Absolute Error — {chosen_model.replace('_', ' ').title()}",
                    labels={"absolute_error": "Absolute error (claims)", "month": "Month"}
                )
                st.plotly_chart(claim_error_fig, use_container_width=True)

            claim_table = claim_data.copy()
            claim_table["month"] = claim_table["month"].dt.strftime("%Y-%m")
            st.subheader("Claim-Count Prediction Results")
            st.dataframe(claim_table, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Claim-Count Predictions",
                data=claim_table.to_csv(index=False).encode("utf-8"),
                file_name="claim_count_predictions.csv",
                mime="text/csv"
            )
        else:
            st.warning("Claim-count predictions must contain 'month', 'actual_claims', and at least one forecast column.")
    else:
        st.info("Claim-count predictions not found. Add outputs/claim_count_predictions.csv to enable this section.")

    # Claim-count model evaluation
    st.subheader("Claim-Count Model Evaluation")
    if not claim_count_model_evaluation.empty:
        st.dataframe(claim_count_model_evaluation, use_container_width=True, hide_index=True)
        metric_choice = st.selectbox(
            "Compare claim-count models by",
            ["MAE", "RMSE", "R2 Score"],
            key="claim_count_metric"
        )
        if metric_choice in claim_count_model_evaluation.columns and "Model" in claim_count_model_evaluation.columns:
            metric_fig = px.bar(
                claim_count_model_evaluation,
                x="Model",
                y=metric_choice,
                color="Model",
                title=f"Claim-Count Model Comparison — {metric_choice}"
            )
            st.plotly_chart(metric_fig, use_container_width=True)
        if {"Model", "R2 Score"}.issubset(claim_count_model_evaluation.columns):
            best_row = claim_count_model_evaluation.sort_values("MAE").iloc[0] if "MAE" in claim_count_model_evaluation.columns else None
            if best_row is not None:
                st.info(
                    f"By MAE, {best_row['Model']} is the strongest claim-count model "
                    f"in the reported evaluation (MAE: {best_row['MAE']:.2f} claims; "
                    f"R²: {best_row['R2 Score']:.2f}). This is a moderate result, "
                    "not a guarantee of accurate future predictions."
                )
    else:
        st.info("Claim-count model evaluation not found.")

    # Evaluation across different held-out windows
    st.divider()
    st.header("Forecast Evaluation Across Test Windows")
    st.caption(
        "These tables compare model performance over 12-, 24-, 36-, and 46-month "
        "test windows. Lower MAE/RMSE is better; higher R² is better."
    )

    eval_tabs = st.tabs(["Expenditure", "Claim Count"])
    window_sources = [forecast_window_evaluation, claim_count_window_evaluation]
    for tab, window_df, target_label in zip(
        eval_tabs, window_sources, ["Expenditure", "Claim Count"]
    ):
        with tab:
            if not window_df.empty:
                required = {"Model", "Test Months", "MAE", "RMSE", "R2 Score"}
                if required.issubset(window_df.columns):
                    st.dataframe(
                        window_df.sort_values(["Test Months", "MAE"]),
                        use_container_width=True,
                        hide_index=True
                    )
                    window_metric = st.selectbox(
                        f"Metric for {target_label.lower()} window comparison",
                        ["MAE", "RMSE", "R2 Score"],
                        key=f"{target_label.lower().replace(' ', '_')}_window_metric"
                    )
                    window_fig = px.line(
                        window_df,
                        x="Test Months",
                        y=window_metric,
                        color="Model",
                        markers=True,
                        title=f"{target_label} Models Across Test Windows — {window_metric}",
                        labels={"Test Months": "Held-out test window (months)"}
                    )
                    st.plotly_chart(window_fig, use_container_width=True)
                else:
                    st.warning(f"{target_label} window evaluation file is missing expected columns: {sorted(required)}")
            else:
                st.info(f"{target_label} window evaluation not found.")

    st.info(
        "Interpretation: the expenditure model's negative R² over the full 46-month "
        "test window indicates that its predictions do not explain the variation in "
        "monthly expenditure well. Claim-count forecasting performs better in the "
        "reported 46-month evaluation, but its R² is still moderate. The window results "
        "also show that model performance changes with the evaluation period. "
        "These are one-step-ahead walk-forward evaluations using observed prior months, "
        "not a fixed-origin forecast many months into the future."
    )
elif page == "Claims Copilot":
    from agent.copilot_page import render
    render()

# ============================================================
# 9. FOOTER
# ============================================================

st.sidebar.divider()

st.sidebar.caption(
    "Healthcare Claims & Utilization Analytics"
)

st.sidebar.caption(
    "Powered by Python, Streamlit and Machine Learning"
)