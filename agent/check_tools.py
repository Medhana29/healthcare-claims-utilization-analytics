"""Quick offline check: runs every tool without the language model."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent.tools import run_tool, get_overview, top_flagged_claims  # noqa: E402

top = top_flagged_claims(n=1)["claims"][0]["CLAIMID"]
patient = run_tool("claim_details", {"claim_id": top})["patient_id"]

calls = [
    ("get_overview", {}),
    ("get_segment_summary", {}),
    ("get_segment_summary", {"segment": 3}),
    ("top_flagged_claims", {"segment": 3, "n": 3}),
    ("top_flagged_claims", {"reason": "duplicate", "n": 2}),
    ("claim_details", {"claim_id": top[:8]}),
    ("claim_details", {"claim_id": "zzzzzzzz"}),
    ("patient_profile", {"patient_id": patient[:8]}),
    ("get_forecast_summary", {}),
    ("get_detection_sensitivity", {}),
    ("not_a_tool", {}),
]
for name, args in calls:
    result = run_tool(name, args)
    status = "ERROR" if "error" in result else "ok"
    print(f"[{status}] {name} {args}")
    print("   ", json.dumps(result, default=str)[:300])