"""Shared styling, data loading and small UI helpers for every dashboard page.

The look is a printed report / newspaper data page: warm paper, deep green accent,
rust used sparingly for the one item that matters, serif headings, thin rules.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "outputs"

# ------------------------------------------------------------------
# Colours (match .streamlit/config.toml)
# ------------------------------------------------------------------
PAPER = "#F6F1E7"         # page
INK = "#22201C"           # text
INK2 = "#5F584D"          # secondary text
RULE = "#D8CFBE"          # thin rules
FAINT_GRID = "#E8E0D0"    # gridlines, barely visible on paper
GREEN = "#1F4D3F"         # main accent
RUST = "#B5502F"          # highlight: at most one item per chart
TAN = "#CBBFA8"           # context bars / lines
SERIF = "'Source Serif', Georgia, 'Times New Roman', serif"
SANS = "'Source Sans', 'Helvetica Neue', Arial, sans-serif"

ACCENT = GREEN
MUTED = TAN

# One fixed colour and dash per model on every chart. Rust is reserved for Random Forest.
MODEL_COLORS = {
    "Actual": INK,
    "Random Forest": RUST,
    "Linear Regression": "#2F6DA3",
    "Naive Forecast": "#B8862B",
    "Seasonal Naive": "#8A4F7D",
    "Mean Baseline": "#8C8577",
}
MODEL_DASH = {
    "Actual": "solid",
    "Random Forest": "dash",
    "Linear Regression": "dot",
    "Naive Forecast": "dashdot",
    "Seasonal Naive": "longdash",
    "Mean Baseline": "longdashdot",
}

# Column names in claim_count_predictions.csv -> display names
MODEL_NAMES = {
    "actual_claims": "Actual",
    "random_forest": "Random Forest",
    "linear_regression": "Linear Regression",
    "naive_forecast": "Naive Forecast",
    "seasonal_naive": "Seasonal Naive",
    "mean_baseline": "Mean Baseline",
}

# Kept in tables, left out of comparison charts (its error squashes the others)
EXCLUDED_FROM_CHARTS = "Mean Baseline"

SEGMENT_NAMES = {
    0: "Low cost",
    1: "Moderate cost (chronic)",
    2: "Hospital stays",
    3: "High cost",
    -1: "Not clustered",
}
SEGMENT_ORDER = [0, 1, 2, 3, -1]


def segment_label(cluster) -> str:
    """'3 · High cost' style label for a cluster id."""
    try:
        cid = int(cluster)
    except (TypeError, ValueError):
        return str(cluster)
    name = SEGMENT_NAMES.get(cid, f"Segment {cid}")
    return name if cid == -1 else f"{cid} · {name}"


def segment_labels_in_order(ids) -> list:
    present = {int(i) for i in ids}
    return [segment_label(i) for i in SEGMENT_ORDER if i in present]


# ------------------------------------------------------------------
# Plotly template
# ------------------------------------------------------------------
_axis = dict(
    showgrid=True, gridcolor=FAINT_GRID, gridwidth=0.6, zeroline=False,
    showline=True, linecolor=RULE, ticks="", tickfont=dict(color=INK2, size=12),
    title=dict(standoff=10, font=dict(color=INK2, size=12)), automargin=True,
)
pio.templates["report"] = go.layout.Template(
    layout=dict(
        font=dict(family=SANS, size=13, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[GREEN],
        xaxis=_axis,
        yaxis={**_axis, "showline": False},
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text="",
                    font=dict(color=INK2, size=12)),
        margin=dict(l=4, r=24, t=30, b=8),
        hoverlabel=dict(bgcolor=PAPER, bordercolor=RULE, font=dict(family=SANS, size=13, color=INK)),
        bargap=0.35,
    )
)
pio.templates.default = "report"


def style(fig, x_title=None, y_title=None, height=380, legend=True):
    """Apply the shared look and axis titles to a Plotly figure."""
    fig.update_layout(template="report", height=height, showlegend=legend)
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    fig.update_traces(selector=dict(type="bar"), marker_line_width=0)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "displayModeBar": False})


def hbar(labels, values, text, hover, x_title, highlight=None, height=320, show_labels=True,
         pad=1.25, tickprefix="", ticksuffix=""):
    """Horizontal green bars; at most one bar (index `highlight`) in rust."""
    labels, values = list(labels), list(values)
    colors = [RUST if i == highlight else GREEN for i in range(len(values))]
    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h", marker_color=colors,
        text=list(text), textposition="outside", cliponaxis=False,
        textfont=dict(color=[RUST if i == highlight else INK for i in range(len(values))]),
        hovertemplate=hover,
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False, showticklabels=show_labels)
    fig.update_xaxes(range=[0, max(values) * pad] if values else None,
                     tickprefix=tickprefix, ticksuffix=ticksuffix)
    style(fig, x_title=x_title, height=height, legend=False)
    return fig


def end_labels(fig, items, x, min_gap):
    """Label lines at their right end, nudged apart so labels never overlap.
    items: list of (y, text, color). min_gap is in y-axis units."""
    placed = []
    for y, text, color in sorted(items, key=lambda i: i[0]):
        ly = y if not placed or y - placed[-1] >= min_gap else placed[-1] + min_gap
        placed.append(ly)
        fig.add_annotation(x=x, y=ly, text=text, showarrow=False, xanchor="left", xshift=8,
                           font=dict(color=INK2 if color == TAN else color, size=12))
    fig.update_layout(margin=dict(r=150))


# ------------------------------------------------------------------
# Data loading
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _read(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def load_csv(filename: str):
    """Return the CSV from outputs/, or None (with a friendly message) if missing."""
    path = OUTPUT_DIR / filename
    if not path.exists():
        st.info(
            f"**outputs/{filename}** was not found, so this part is hidden. "
            "Run the analysis notebooks in notebooks/ to create it, then refresh the page."
        )
        return None
    try:
        return _read(str(path), path.stat().st_mtime)
    except Exception as exc:  # unreadable / empty file
        st.warning(f"Could not read outputs/{filename}: {exc}")
        return None


def has_columns(df, cols, filename) -> bool:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        st.warning(f"outputs/{filename} is missing expected columns: {', '.join(missing)}")
        return False
    return True


# ------------------------------------------------------------------
# CSS
# ------------------------------------------------------------------
def inject_css():
    st.markdown(
        f"""
        <style>
        .block-container {{ padding-top: 2.4rem; max-width: 1280px; }}
        h1, h2, h3, h4 {{ color: {INK}; }}

        /* Sidebar: deep green with cream text */
        section[data-testid="stSidebar"] .brand {{
            font-family: {SERIF}; font-size: 1.35rem; font-weight: 700; line-height: 1.2;
            border-bottom: 1px solid #4E7A6B; padding-bottom: .7rem; margin-bottom: .6rem;
        }}
        section[data-testid="stSidebar"] .brand small {{
            display: block; font-family: {SANS}; font-size: .8rem; font-weight: 400;
            opacity: .85; margin-bottom: .2rem;
        }}
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: #E4DCCB; opacity: 1; }}
        section[data-testid="stSidebar"] [role="radiogroup"] label p {{ font-size: 1rem; }}

        /* Tabs: plain text with a rule underneath */
        button[data-baseweb="tab"] p {{ font-size: 1rem; }}
        button[data-baseweb="tab"][aria-selected="false"] p {{ color: {INK2}; }}

        /* Captions in secondary ink, not washed-out grey */
        [data-testid="stCaptionContainer"] {{ opacity: 1; }}
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {INK2}; font-size: .9rem; }}

        /* Expanders and buttons: flat, ruled */
        [data-testid="stExpander"] details {{ background: transparent; }}
        [data-testid="stExpander"] summary p {{ font-weight: 600; }}
        .stDownloadButton button, .stButton button {{ background: transparent; border-color: {INK2}; color: {INK}; }}
        .stDownloadButton button:hover, .stButton button:hover {{ border-color: {GREEN}; color: {GREEN}; }}
        .stButton button {{ height: auto; min-height: 2.6rem; padding-top: .45rem; padding-bottom: .45rem; }}
        .stButton button * {{ white-space: normal !important; overflow: visible !important;
                              text-overflow: clip !important; }}

        /* ---- Printed-report pieces ---- */
        .kicker {{
            border-top: 1px solid {INK}; padding-top: .45rem; margin-bottom: .15rem;
            display: flex; justify-content: space-between; flex-wrap: wrap; gap: .2rem 1rem;
            font-family: {SANS}; font-size: .9rem; color: {INK2};
        }}
        .masthead-desc {{ color: {INK2}; font-size: .95rem; border-bottom: 1px solid {RULE};
                          padding-bottom: .6rem; margin-bottom: 1.6rem; }}
        .headline {{
            font-family: {SERIF}; font-weight: 700; color: {INK};
            font-size: clamp(2.1rem, 3.6vw, 3.1rem); line-height: 1.08; letter-spacing: -0.015em;
            max-width: 20em; margin: 0 0 .7rem 0; text-wrap: balance;
        }}
        .headline .hl {{ color: {RUST}; }}
        .dek {{ font-size: 1.15rem; line-height: 1.5; color: {INK2}; max-width: 44em; margin-bottom: 1.6rem; }}

        .page-title {{ font-family: {SERIF}; font-weight: 700; color: {INK}; font-size: 2.2rem;
                       line-height: 1.15; margin: .9rem 0 .3rem 0; }}
        .page-desc {{ color: {INK2}; font-size: 1.05rem; line-height: 1.5; max-width: 48em;
                      margin-bottom: 1.3rem; }}

        .stats {{ display: flex; border-top: 1px solid {INK}; border-bottom: 1px solid {RULE};
                  padding: .9rem 0 1rem; margin: 0 0 1.6rem 0; }}
        .stat {{ flex: 1; padding: 0 1.4rem; border-left: 1px solid {RULE}; min-width: 0; }}
        .stat:first-child {{ border-left: none; padding-left: 0; }}
        .stat .label {{ font-size: .74rem; font-weight: 600; letter-spacing: .1em;
                        text-transform: uppercase; color: {INK2}; }}
        .stat .value {{ font-family: {SERIF}; font-size: 2.2rem; font-weight: 600; line-height: 1.15;
                        color: {INK}; font-variant-numeric: lining-nums tabular-nums;
                        overflow-wrap: anywhere; }}
        .stat .value.rust {{ color: {RUST}; }}
        .stat .note {{ font-size: .85rem; color: {INK2}; line-height: 1.35; margin-top: .15rem; }}

        .chart-title {{ font-family: {SERIF}; font-size: 1.28rem; font-weight: 600; line-height: 1.25;
                        color: {INK}; margin: .6rem 0 .15rem 0; text-wrap: balance; }}
        .chart-sub {{ font-size: .92rem; color: {INK2}; margin-bottom: .1rem; }}
        .section-title {{ font-family: {SERIF}; font-size: 1.05rem; font-weight: 600; color: {INK};
                          border-top: 1px solid {RULE}; padding-top: .7rem; margin: 1.4rem 0 .4rem 0; }}

        .note-rule {{ border-left: 3px solid {RUST}; padding: .15rem 0 .15rem 1rem; margin: 0 0 1.6rem 0;
                      color: {INK}; font-size: 1rem; line-height: 1.55; max-width: 62em; }}
        .note-rule b {{ font-weight: 700; }}

        .sidenote {{ border-left: 1px solid {RULE}; padding-left: 1.2rem; color: {INK2};
                     font-size: .95rem; line-height: 1.55; }}
        .sidenote b {{ color: {INK}; }}

        .modules {{ display: flex; padding-top: .6rem; margin: .2rem 0 1.4rem 0; }}
        .module {{ flex: 1; padding: 0 1.4rem; border-left: 1px solid {RULE}; }}
        .module:first-child {{ border-left: none; padding-left: 0; }}
        .module h4 {{ font-family: {SERIF}; font-size: 1.2rem; font-weight: 600; margin: 0 0 .4rem 0;
                      padding: 0; color: {INK}; }}
        .module p {{ color: {INK2}; font-size: .98rem; line-height: 1.5; margin: 0; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Page pieces
# ------------------------------------------------------------------
SITE = "Healthcare claims and utilization analytics"


def masthead(kicker_left: str, kicker_right: str, description: str):
    """Masthead: sentence-case line on a thin rule, then a one-line description."""
    st.markdown(
        f'<div class="kicker"><span>{kicker_left}</span><span>{kicker_right}</span></div>'
        f'<div class="masthead-desc">{description}</div>',
        unsafe_allow_html=True,
    )


def headline(text_html: str, dek: str):
    """Large serif headline that states the finding, with one plain sentence under it."""
    st.markdown(f'<div class="headline" role="heading" aria-level="1">{text_html}</div>'
                f'<div class="dek">{dek}</div>',
                unsafe_allow_html=True)


def page_header(title: str, description: str):
    """Section page header: site line on a thin rule, serif page title, one-line description."""
    st.markdown(
        f'<div class="kicker"><span>{SITE}</span><span>Synthea synthetic records</span></div>'
        f'<div class="page-title" role="heading" aria-level="1">{title}</div>'
        f'<div class="page-desc">{description}</div>',
        unsafe_allow_html=True,
    )


def stat_row(items):
    """Key numbers in one row, separated by thin vertical rules.
    items: list of (label, value) or (label, value, note) or (label, value, note, highlight)."""
    cells = []
    for label, value, *rest in items:
        note = f'<div class="note">{rest[0]}</div>' if rest and rest[0] else ""
        cls = "value rust" if len(rest) > 1 and rest[1] else "value"
        label = label.replace("-", "\u2011")  # non-breaking hyphen: never split "K-Means"
        cells.append(f'<div class="stat"><div class="label">{label}</div>'
                     f'<div class="{cls}">{value}</div>{note}</div>')
    st.markdown(f'<div class="stats">{"".join(cells)}</div>', unsafe_allow_html=True)


kpi_row = stat_row  # older name used by some pages


def chart_title(title: str, subtitle: str = ""):
    """Serif chart title and a plain subtitle, set above the chart so it wraps."""
    sub = f'<div class="chart-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="chart-title">{title}</div>{sub}', unsafe_allow_html=True)


def section_title(text: str):
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)


def note(html: str):
    """Plain note with a rust left rule (for results that must not be missed)."""
    st.markdown(f'<div class="note-rule">{html}</div>', unsafe_allow_html=True)


def sidenote(html: str):
    st.markdown(f'<div class="sidenote">{html}</div>', unsafe_allow_html=True)


def modules(items):
    """Short text columns separated by thin rules. items: list of (title, text)."""
    cols = "".join(f'<div class="module"><h4>{t}</h4><p>{x}</p></div>' for t, x in items)
    st.markdown(f'<div class="modules">{cols}</div>', unsafe_allow_html=True)


def download(df: pd.DataFrame, label: str, file_name: str, key: str):
    st.download_button(
        label, data=df.to_csv(index=False).encode("utf-8"),
        file_name=file_name, mime="text/csv", key=key,
    )


# ------------------------------------------------------------------
# Number formatting
# ------------------------------------------------------------------
def money(x: float, decimals: int = 0) -> str:
    return f"${x:,.{decimals}f}"


def short_money(x: float) -> str:
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= size:
            return f"${x / size:,.1f}{suffix}"
    return f"${x:,.0f}"


def round_money(x: float) -> str:
    """Headline-style money: $102k, $1.4M."""
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if abs(x) >= 1e3:
        return f"${x / 1e3:,.0f}k"
    return f"${x:,.0f}"


def pct(x: float, decimals: int = 0) -> str:
    return f"{x:.{decimals}f}%"
