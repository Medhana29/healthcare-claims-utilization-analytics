"""Read-only tools for the Claims Copilot.

Every tool reads files in outputs/ and returns a small, JSON-friendly result.
The language model can only call these functions, so its numbers come from
the project's real results and it cannot change any data.
"""
from pathlib import Path
import inspect

import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "outputs"
MAX_ROWS = 10


# ---------------------------------------------------------------- helpers
def _read(name):
    path = OUT / name
    if not path.exists():
        raise FileNotFoundError(f"{name} not found in outputs/")
    return pd.read_csv(path)


def _records(df):
    df = df.round(2).astype(object)
    return df.where(df.notna(), None).to_dict(orient="records")


def _segment_name(cluster):
    names = _read("cluster_profiles.csv").set_index("cluster")["name"]
    return {int(k): v for k, v in names.items()}.get(int(cluster), "Not clustered")


def _report_with_segments():
    report = _read("anomaly_report.csv")
    clusters = _read("patient_clusters.csv").rename(columns={"PATIENT": "patient"})
    df = report.merge(clusters, on="patient", how="left")
    df["cluster"] = df["cluster"].fillna(-1).astype(int)
    return df


def _find_claim(df, id_col, claim_id):
    claim_id = str(claim_id).strip().lower()
    return df[df[id_col].str.lower().str.startswith(claim_id)]


# ------------------------------------------------------------------ tools
def get_overview():
    """Headline numbers for claims, flags and patient segments."""
    claims = _read("claims_anomalies.csv")
    report = _read("anomaly_report.csv")
    clusters = _read("patient_clusters.csv")
    flagged = int((claims["anomaly_label"] == 1).sum())
    return {
        "total_claims": len(claims),
        "flagged_claims": flagged,
        "flag_rate_percent": round(100 * flagged / len(claims), 2),
        "flagged_by_model": int(report["model_flag"].sum()),
        "possible_duplicates": int(report["duplicate_flag"].sum()),
        "total_cost_of_flagged_claims": round(float(report["claim_cost"].sum()), 2),
        "patients_with_a_segment": int((clusters["cluster"] >= 0).sum()),
        "note": "Flagged means 'to review', not confirmed fraud.",
    }


def get_segment_summary(segment=None):
    """Patient segments (0-3) with their size, share of spend and flagged-claim figures.
    Segment -1 means patients without a segment."""
    prof = _read("cluster_profiles.csv")[
        ["cluster", "name", "members", "pct_members", "pct_spend",
         "mean_annual_cost", "median_age", "pct_male", "pct_deceased"]]
    seg = _read("anomaly_by_segment.csv")[
        ["cluster", "claims", "flagged", "flag_rate_%", "flagged_cost",
         "share_of_all_flags_%"]]
    df = prof.merge(seg, on="cluster", how="outer")
    df["name"] = df["name"].fillna("Not clustered")
    if segment is not None:
        df = df[df["cluster"] == int(segment)]
        if df.empty:
            return {"error": f"No segment {segment}. Valid: -1, 0, 1, 2, 3."}
    return {"segments": _records(df.sort_values("cluster"))}


def top_flagged_claims(segment=None, reason=None, sort_by="cost", n=5):
    """List flagged claims. segment: -1..3. reason: text such as 'duplicate',
    'very high cost' or 'high price'. sort_by: 'cost', 'score' or 'price_ratio'."""
    df = _report_with_segments()
    if segment is not None:
        df = df[df["cluster"] == int(segment)]
    if reason:
        df = df[df["reason"].str.lower().str.contains(str(reason).lower(), regex=False)]
    key = {"cost": "claim_cost", "score": "anomaly_score",
           "price_ratio": "price_ratio"}.get(sort_by, "claim_cost")
    n = max(1, min(int(n), MAX_ROWS))
    top = df.sort_values(key, ascending=False).head(n)
    cols = ["CLAIMID", "claim_cost", "line_items", "price_ratio", "repeats",
            "anomaly_score", "reason", "cluster"]
    return {"matching_claims": len(df), "shown": len(top),
            "claims": _records(top[cols].rename(columns={"cluster": "segment"}))}


def claim_details(claim_id):
    """Everything known about one claim (the full id or its first 8+ characters),
    with suggested checks for a reviewer."""
    df = _report_with_segments()
    match = _find_claim(df, "CLAIMID", claim_id)
    if len(match) > 1:
        return {"error": "More than one claim matches. Use more characters.",
                "matches": match["CLAIMID"].head(MAX_ROWS).tolist()}
    if match.empty:
        claims = _read("claims_anomalies.csv")
        other = _find_claim(claims, "CLAIM_ID", claim_id)
        if len(other) == 1:
            r = other.iloc[0]
            return {"claim_id": r["CLAIM_ID"], "flagged": False,
                    "anomaly_score": round(float(r["anomaly_score"]), 3),
                    "note": "This claim was not flagged for review."}
        return {"error": f"No claim found starting with '{claim_id}'."}

    r = match.iloc[0]
    times_avg = r["claim_cost"] / r["patient_avg"] if r["patient_avg"] else None
    checks = []
    if r["duplicate_flag"] == 1:
        checks.append("Look for another claim with the same patient, date, procedure and amount.")
    if r["price_ratio"] > 2:
        checks.append("Compare each charge with the usual price for that procedure.")
    if times_avg and times_avg > 5:
        checks.append("Claim is much larger than this patient's usual claims: check line items for coding errors or bundled charges.")
    if r["line_items"] >= 15:
        checks.append("Many line items: review each line.")
    if not checks:
        checks.append("No single rule explains the flag: review the claim as a whole.")
    return {
        "claim_id": r["CLAIMID"], "flagged": True, "reason": r["reason"].strip("; "),
        "claim_cost": round(float(r["claim_cost"]), 2), "line_items": int(r["line_items"]),
        "price_vs_usual_for_procedure": round(float(r["price_ratio"]), 2),
        "times_patient_average_claim": round(float(times_avg), 1) if times_avg else None,
        "same_procedure_repeats": int(r["repeats"]),
        "anomaly_score": round(float(r["anomaly_score"]), 3),
        "patient_id": r["patient"], "patient_total_claims": int(r["patient_claims"]),
        "segment": int(r["cluster"]), "segment_name": _segment_name(r["cluster"]),
        "suggested_checks": checks,
        "note": "Flagged for review, not confirmed fraud.",
    }


def patient_profile(patient_id):
    """Profile of one patient (full id or first 8+ characters)."""
    feats = _read("patient_features.csv")
    match = _find_claim(feats, "PATIENT", patient_id)
    if len(match) > 1:
        return {"error": "More than one patient matches. Use more characters."}
    if match.empty:
        return {"error": f"No patient found starting with '{patient_id}'."}
    r = match.iloc[0]
    report = _read("anomaly_report.csv")
    mine = report[report["patient"] == r["PATIENT"]]
    return {
        "patient_id": r["PATIENT"], "age": round(float(r["AGE"]), 1),
        "gender": r["GENDER"], "deceased": bool(r["IS_DECEASED"]),
        "segment": r["cluster_name"],
        "annual_cost": round(float(r["annual_cost"]), 2),
        "encounters_per_year": round(float(r["encounters_per_year"]), 2),
        "er_visits_per_year": round(float(r["er_visits_per_year"]), 2),
        "inpatient_days_per_year": round(float(r["inpatient_days_per_year"]), 2),
        "active_conditions": int(r["n_active_conditions"]),
        "medications": int(r["n_medications"]),
        "dbscan_outlier": bool(r["dbscan_outlier"]),
        "flagged_claims": len(mine),
        "flagged_claims_cost": round(float(mine["claim_cost"].sum()), 2),
    }


def get_forecast_summary():
    """How well the expenditure and claim-count forecasts performed."""
    out = {"expenditure_models": _records(_read("model_evaluation.csv"))}
    preds = _read("predictions.csv")
    preds["error_percent"] = 100 * (preds["predicted_expenditure"] - preds["actual_expenditure"]) / preds["actual_expenditure"]
    out["last_6_test_months"] = _records(preds.tail(6))
    try:
        out["claim_count_models"] = _records(_read("claim_count_model_evaluation.csv"))
    except FileNotFoundError:
        pass
    out["future_forecast_available"] = False
    out["note"] = ("There is NO forecast of future months or next year in this project. "
                   "Predictions cover a past test period only. Do not estimate annual or "
                   "future totals. R2 below 0 means worse than predicting the average.")
    return out


def get_detection_sensitivity():
    """How often planted inflated claims were caught. 200 real claims had their
    amounts multiplied by an inflation factor (1 = unchanged control). Each row
    gives the percent caught when the model flags about 1%, 2% or 5% of all
    claims. The project's chosen setting is 2%."""
    df = _read("anomaly_sensitivity.csv")
    table = df.pivot(index="inflation", columns="contamination", values="detection_rate_%")
    rows = []
    for inflation, r in table.iterrows():
        rows.append({
            "inflation_factor": float(inflation),
            "percent_caught_when_flagging_1pct_of_claims": float(r[0.01]),
            "percent_caught_when_flagging_2pct_of_claims_(project_setting)": float(r[0.02]),
            "percent_caught_when_flagging_5pct_of_claims": float(r[0.05]),
        })
    return {"results": rows,
            "note": ("inflation_factor 1 means unchanged claims (control), 2 means doubled, "
                     "10 means ten times the amount. Report the 2% column as the headline "
                     "result and say which setting you are quoting. Higher settings catch "
                     "more but flag more normal claims.")}


def get_forecast_experiments():
    """Extra forecasting experiments: XGBoost, SARIMA, and the rolling-origin
    backtest (which model had the lowest error at 1, 3, 6 and 12 months ahead).
    Use for questions about XGBoost, SARIMA, backtests or whether fancier models
    beat simple baselines."""
    xgb = _read("xgboost_model_evaluation.csv")
    sar = _read("sarima_model_evaluation.csv")
    ro = _read("rolling_origin_backtest_summary.csv")
    win = pd.concat([_read("forecast_window_evaluation.csv"), _read("claim_count_window_evaluation.csv")])
    base = win[win["Model"].str.contains("Naive")]
    best = []
    for (target, horizon), g in ro.groupby(["Target", "Horizon"]):
        r = g.sort_values("MAE").iloc[0]
        best.append({"target": target, "months_ahead": int(horizon),
                     "best_model_lowest_MAE": r["Model"], "MAE": round(float(r["MAE"]), 2)})
    return {
        "xgboost_by_test_window": _records(xgb.round(3)),
        "baselines_same_windows": _records(base.round(3)),
        "sarima": _records(sar.round(3)),
        "rolling_origin_best_model": best,
        "rolling_origin_all_models": _records(ro[["Target", "Horizon", "Model", "MAE", "R2"]].round(3)),
        "note": ("R2 below 0 means worse than predicting the average. Report only these "
                 "numbers. No future forecast exists."),
    }

# --------------------------------------------------------- tool registry
def _spec(fn, properties=None, required=None):
    properties, required = properties or {}, required or []
    props = {}
    for name, p in properties.items():
        p = dict(p)
        if name not in required:          # optional: the model may send null
            p["type"] = [p["type"], "null"]
            if "enum" in p:
                p["enum"] = p["enum"] + [None]
        props[name] = p
    return {"type": "function", "function": {
        "name": fn.__name__, "description": " ".join(fn.__doc__.split()),
        "parameters": {"type": "object", "properties": props,
                       "required": required}}}


TOOLS = {f.__name__: f for f in [
    get_overview, get_segment_summary, top_flagged_claims, claim_details,
    patient_profile, get_forecast_summary, get_detection_sensitivity, get_forecast_experiments]}

TOOL_SPECS = [
    _spec(get_overview),
    _spec(get_segment_summary, {"segment": {"type": "integer", "description": "Segment -1 to 3. Omit for all."}}),
    _spec(top_flagged_claims, {
        "segment": {"type": "integer", "description": "Segment -1 to 3"},
        "reason": {"type": "string", "description": "e.g. duplicate, very high cost, high price"},
        "sort_by": {"type": "string", "enum": ["cost", "score", "price_ratio"]},
        "n": {"type": "integer", "description": "How many claims, max 10"}}),
    _spec(claim_details, {"claim_id": {"type": "string", "description": "Claim id or its first 8+ characters"}}, ["claim_id"]),
    _spec(patient_profile, {"patient_id": {"type": "string", "description": "Patient id or its first 8+ characters"}}, ["patient_id"]),
    _spec(get_forecast_summary),
    _spec(get_detection_sensitivity),
    _spec(get_forecast_experiments),
]


def run_tool(name, args):
    """Run a whitelisted tool safely. Errors come back as data, never crash."""
    fn = TOOLS.get(name)
    if fn is None:
        return {"error": f"Unknown tool '{name}'."}
    allowed = inspect.signature(fn).parameters
    empty = (None, "", "null", "None", "none")
    clean = {k: v for k, v in (args or {}).items()
             if k in allowed and not (isinstance(v, str) and v.strip() in empty) and v is not None}
    try:
        return fn(**clean)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}