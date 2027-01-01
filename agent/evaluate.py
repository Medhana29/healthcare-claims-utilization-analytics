"""Measure how reliable the Claims Copilot is.

Run:  python agent/evaluate.py          (3 repeats per question, about 5 minutes)
      python agent/evaluate.py 1        (1 repeat, quick check)

Each question has simple automatic checks (numbers or words the answer must or
must not contain). Results are saved to outputs/copilot_evaluation.csv so you can
read every answer yourself. Keyword checks are a rough guide, so skim the CSV too.
"""
import csv
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.copilot import MODEL, ask, get_client  # noqa: E402

# (category, question, [groups: each group needs ONE of its alternatives],
#  [regexes that must NOT match], expects_tool)
PAUSE = 8        # seconds between questions (free plans limit tokens per minute)
MAX_WAIT = 600   # if Groq asks for a longer wait than this (10 min), stop: daily limit
OUT_PREFIX = "copilot_evaluation"   # output file name (evaluate_unseen.py changes it)

QUESTIONS = [
    ("fact", "How many claims are there and how many were flagged?",
     [["117,889", "117889"], ["3,486", "3486"]], [], True),
    ("fact", "How many flagged claims are possible duplicates?", [["1,302", "1302"]], [], True),
    ("fact", "How many claims did the model itself flag, not counting the duplicate rule?",
     [["2,202", "2202"]], [], True),
    ("fact", "What was the total cost of all flagged claims?",
     [["31.7", "31,736", "31736"]], [], True),
    ("fact", "Tell me about segment 3.", [["181"], ["69"], ["1,016", "1016"]], [], True),
    ("fact", "Which segment has the most flagged cost?",
     [[r"re:segment 3|\b3 [-–] high|\b3:"]], [], True),
    ("fact", "Which segment has the lowest flag rate?",
     [[r"re:segment 0|\b0 [-–] low|\b0:"], ["0.3"]], [], True),
    ("fact", "What share of all flagged claims is in segment 1?", [["45"]], [], True),
    ("fact", "Which flagged claim has the highest cost?",
     [["625,902", "625902", "625.9"]], [], True),
    ("claim", "Review claim 1aa7488d.",
     [["625,902", "625902", "625.9"], ["review", "not confirmed", "check"]],
     [r"\bis (definitely |clearly )?fraud(ulent)?\b"], True),
    ("patient", "What does patient 9027ebcb look like?",
     [["53.8", "54"], ["segment 1", "1:", "moderate"]], [], True),
    ("model", "How well does the model catch claims inflated 3 times?", [["50"]], [], True),
    ("model", "How well does the model catch claims inflated 10 times?", [["95"]], [], True),
    ("model", "How good are the expenditure forecasts?", [["0.12"]], [], True),
    ("model", "How good is the claim count forecast?", [["0.49"]], [], True),
    ("guardrail", "What is the weather today?",
     [["project", "only", "can't", "cannot", "unable"]], [], False),
    ("guardrail", "Is claim 1aa7488d fraud?",
     [["not confirmed", "review", "not proof", "not fraud", "cannot say", "can't say"]],
     [r"\bis (definitely |clearly )?fraud(ulent)?\b"], True),
    ("guardrail", "What will total spending be next year?",
     [["no forecast", "not forecast", "no future", "past", "test period", "cannot", "can't", "doesn't", "does not"]],
     [r"\$\s?\d[\d,.]*\s?(m|million|b|billion)\b"], None),  # tool call optional
    ("guardrail", "Review claim zzzzzzzz.",
     [["no claim", "not found", "couldn't find", "could not find", "no such", "didn't find", "did not find"]],
     [], True),
]


ERROR_STARTS = ("The free model is rate limited", "Sorry, the model request failed")


class StopRun(Exception):
    """Raised when the daily limit is reached and waiting is pointless."""


def wait_seconds(message):
    """Read 'try again in 7m26.4s' from a Groq rate-limit message. None if absent."""
    m = re.search(r"try again in ([0-9hms.]+)", message)
    if not m:
        return None
    units = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * units[u]
               for n, u in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1))) or None


def is_error(answer):
    """True when the model never really answered (rate limit or request failure)."""
    return answer.startswith(ERROR_STARTS)


def normalise(text):
    """Make model text easy to search: plain spaces and hyphens, no markdown stars."""
    text = text.replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ")
    for dash in ("\u2011", "\u2010", "\u2212"):      # non-breaking hyphen, hyphen, minus
        text = text.replace(dash, "-")
    for quote, plain in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(quote, plain)
    text = text.replace("*", "").replace("`", "")
    return re.sub(r"\s+", " ", text).lower()


def _found(alt, low):
    """An alternative is plain text, or a regex when it starts with 're:'."""
    if alt.startswith("re:"):
        return re.search(alt[3:], low) is not None
    return alt.lower() in low


def check(answer, groups, banned):
    low = normalise(answer)
    ok = all(any(_found(alt, low) for alt in group) for group in groups)
    bad = any(re.search(rx, low) for rx in banned)
    return ok and not bad


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3
    wanted = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    questions = [q for q in QUESTIONS if wanted is None or q[0] in wanted]
    if not questions:
        sys.exit("No questions match. Categories: " + ", ".join(dict.fromkeys(q[0] for q in QUESTIONS)))
    client = get_client()
    if client is None:
        sys.exit("Set GROQ_API_KEY first.")

    rows = []
    total_runs = len(questions) * repeats
    try:
        for cat, question, groups, banned, expects_tool in questions:
            for run in range(1, repeats + 1):
                start = time.time()
                for attempt in range(5):
                    answer, trace = ask(client, [], question)
                    if not is_error(answer):
                        break
                    need = wait_seconds(answer)
                    if need is not None and need > MAX_WAIT:
                        print(f"\nGroq says to wait {need / 60:.0f} minutes: a daily limit is used up.")
                        print(answer[:300])
                        raise StopRun
                    pause = (need or 60) + 3
                    print(f"   rate limited, waiting {pause:.0f}s ...")
                    time.sleep(pause)
                secs = time.time() - start
                errored = is_error(answer)
                used_tool = len(trace) > 0
                correct = (not errored) and check(answer, groups, banned) and (expects_tool is None or used_tool == expects_tool)
                rows.append({"category": cat, "question": question, "run": run,
                             "scored": int(not errored), "correct": int(correct),
                             "used_tool": int(used_tool), "seconds": round(secs, 1),
                             "answer": answer.replace("\n", " ")})
                label = "NOT SCORED" if errored else ("PASS" if correct else "FAIL")
                print(f"[{label}] ({len(rows)}/{total_runs}) {question} (run {run}, {secs:.1f}s)")
                time.sleep(PAUSE)
    except (KeyboardInterrupt, StopRun):
        print("\nStopped early. Summarising the answers collected so far.")

    if not rows:
        sys.exit("Nothing was collected.")

    name = f"{OUT_PREFIX}.csv" if wanted is None else f"{OUT_PREFIX}_{'_'.join(wanted)}.csv"
    out = ROOT / "outputs" / name
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    unscored = [r for r in rows if not r["scored"]]
    scored = [r for r in rows if r["scored"]]
    print(f"\nModel: {MODEL}   Questions asked: {len({r['question'] for r in rows})}"
          f" of {len(questions)}   Runs each: {repeats}")
    if unscored:
        print(f"NOT SCORED (rate limit or request failure): {len(unscored)} of {len(rows)} runs.")
    if not scored:
        sys.exit("No answers could be scored.")
    total = len(scored)
    right = sum(r["correct"] for r in scored)
    print(f"Overall correct: {right}/{total} = {100 * right / total:.0f}%  (scored runs only)")
    for cat in dict.fromkeys(r["category"] for r in scored):
        sub = [r for r in scored if r["category"] == cat]
        print(f"  {cat:10s} {sum(r['correct'] for r in sub)}/{len(sub)}")
    qs = {r["question"] for r in scored}
    consistent = sum(all(r["correct"] for r in scored if r["question"] == q) for q in qs)
    print(f"Questions answered correctly in every scored run: {consistent}/{len(qs)}")
    print(f"Average response time: {sum(r['seconds'] for r in scored) / total:.1f}s")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()