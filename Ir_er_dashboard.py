import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import os
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="IR / ER Review Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# THEME / STYLE
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid #1e293b;
}
section[data-testid="stSidebar"] * {
    color: #cbd5e1 !important;
}
section[data-testid="stSidebar"] h1, 
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #f1f5f9 !important;
}

/* Main background */
.main .block-container {
    background: #f8fafc;
    padding-top: 0.5rem;
}

/* KPI Cards */
.kpi-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 20px 24px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 4px; height: 100%;
    background: var(--accent);
}
.kpi-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 8px;
}
.kpi-value {
    font-size: 36px;
    font-weight: 700;
    color: #0f172a;
    line-height: 1;
    font-family: 'DM Mono', monospace;
}
.kpi-sub {
    font-size: 12px;
    color: #94a3b8;
    margin-top: 6px;
}

/* Section headers */
.section-header {
    font-size: 14px;
    font-weight: 600;
    color: #475569;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 8px;
    margin-bottom: 16px;
    margin-top: 8px;
}

/* Chart containers */
.chart-card {
    background: #ffffff;
    border-radius: 12px;
    padding: 20px;
    border: 1px solid #e2e8f0;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    margin-bottom: 16px;
}

/* Dashboard title */
.dashboard-title {
    font-size: 28px;
    font-weight: 700;
    color: #0f172a;
    margin: 0;
}
.dashboard-subtitle {
    font-size: 14px;
    color: #64748b;
    margin-top: 4px;
}

/* Hide streamlit branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Metric delta */
[data-testid="stMetricDelta"] { font-size: 12px; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: #f1f5f9;
    border-radius: 10px;
    padding: 4px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 6px 18px;
    font-size: 13px;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background: white !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.1);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# COLOR PALETTE
# ─────────────────────────────────────────────
C = {
    "ir":      "#3b82f6",   # blue
    "er":      "#f59e0b",   # amber
    "other":   "#a78bfa",   # purple
    "no_ir":   "#94a3b8",   # slate
    "good":    "#10b981",   # green
    "bad":     "#ef4444",   # red
    "neutral": "#6366f1",   # indigo
    "bg":      "#f8fafc",
    "card":    "#ffffff",
}

PLOTLY_TEMPLATE = dict(
    layout=dict(
        font=dict(family="DM Sans", color="#334155"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        xaxis=dict(gridcolor="#f1f5f9", linecolor="#e2e8f0"),
        yaxis=dict(gridcolor="#f1f5f9", linecolor="#e2e8f0"),
        dragmode="zoom",
        modebar=dict(bgcolor="rgba(255,255,255,0.8)", color="#64748b", activecolor="#3b82f6"),
    )
)

# ─────────────────────────────────────────────
# DATA LOADING & CLASSIFICATION
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    """Read CSV from same folder as this script. Cached until file changes."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for fname in ["IRER_Synthetic_Data.csv", "IRER_Data.csv",'IRER Data 003 031626.csv']:
        fpath = os.path.join(script_dir, fname)
        if os.path.exists(fpath):
            df = pd.read_csv(fpath)
            df.columns = df.columns.str.strip()
            col_map = {
                "Service Date": "Service_Date", "ServiceDate": "Service_Date",
                "DOS": "Service_Date", "Date of Service": "Service_Date",
                "Entry Date": "Entry_Date", "EntryDate": "Entry_Date",
                "Incident ID": "Incident", "Incident Id": "Incident",
                "IncidentID": "Incident", "Incident_ID": "Incident",
                "Facility Alias": "Facility_Alias", "FacilityAlias": "Facility_Alias",
                "Provider Name": "Provider_Name", "ProviderName": "Provider_Name",
                "IR Number": "IR_Number", "IRNumber": "IR_Number",
                "IR Status": "IRStatus", "Notes Category": "Notes_Category",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
            return df, fname
    raise FileNotFoundError("No data CSV found. Place IRER_Synthetic_Data.csv next to ir_er_dashboard.py")

def classify_incident(notes_list):
    """
    Given all Notes for one incident, classify as ER/IR/No IR/Other.
    Rules:
      - Any note starts with ER/ → ER
      - Notes have both IR/ and ER/ → ER
      - Only IR/ notes → IR
      - Blank/null → No IR
      - None of above → Other
    """
    notes = [str(n).strip() for n in notes_list if pd.notna(n) and str(n).strip() not in ("", "nan", "NULL")]
    if not notes:
        return "No IR"
    has_er = any(n.upper().startswith("ER/") for n in notes)
    has_ir = any(n.upper().startswith("IR/") for n in notes)
    if has_er:
        return "ER"
    if has_ir:
        return "IR"
    return "Other"

def get_ir_type(notes_list):
    """Billable / Non-Billable from IR notes"""
    for n in notes_list:
        n = str(n)
        if "IR/HIM/Billable" in n:
            return "Billable"
        if "IR/HIM/NB" in n:
            return "Non-Billable"
    return "Unknown"

def get_er_type(notes_list):
    """Billable / Non-Billable from ER notes"""
    for n in notes_list:
        n = str(n)
        if "ER/HIM/Billable" in n:
            return "Billable"
        if "ER/HIM/NB" in n:
            return "Non-Billable"
    return "Unknown"

# ── Regex Issue Taxonomy ─────────────────────────────────────────────────────
# Each entry: (Issue_Type, Issue_Category, regex_pattern)
# Applied against the Notes text directly — no Notes_Category column needed.
# A single note can match MULTIPLE categories — all matches are recorded.
import re as _re

# ISSUE_TAXONOMY = [
#     ("Documentation", "Block Note Missing",          r"block note missing"),
#     ("Documentation", "Block Documentation Missing", r"block documentation missing"),
#     ("Documentation", "Incomplete Documentation",    r"incomplete\s+documentation|incomplete/block"),
#     ("Clinical",      "Post Op Pain Block",           r"post op pain block|lfcn|femoral block"),
#     ("Clinical",      "Need Op Note",                 r"need op note|relevant diagnosis"),
#     ("Provider",      "Missing Provider Signature",   r"missing provider signature|missing crna signature"),
#     ("Provider",      "Add CRNA / Provider",          r"\badd crna\b|\badd provider\b"),
#     ("Provider",      "Missing Anesthesia Record",    r"missing anesthesia record"),
#     ("External",      "Client Auth Required",         r"client auth required|diagnosis missing"),
#     ("External",      "Payer Denial",                 r"payer denial|insurance query"),
#     ("External",      "Escalated from IR",            r"previously ir/him|escalated from ir"),
#     ("External",      "External / Client Review",     r"external review needed|client response pending|client response needed|client review needed"),
# ]

ISSUE_TAXONOMY = [

    # ── No / New Information ─────────────────────────
    ("Other", "NO NOTE", r"^$"),
    ("Documentation", "NEW DOCUMENT", r"new document attached"),

    # ── Clinical Issues ─────────────────────────────
    ("Clinical", "CONCURRENCY ISSUE", r"concurrency"),

    ("Clinical", "BLOCK DOCUMENTATION",
     r"block documentation|block note|intent.*block|erector spinae"),

    ("Clinical", "START STOP TIME",
     r"start\s*/\s*stop time|stop time missing|time illegible"),

    ("Documentation", "MISSING CHART",
     r"missing\s*/?\s*incomplete chart|missingchart"),

        # ── Authorization / Insurance ───────────────────
    ("External", "AUTHORIZATION MISSING",
     r"authorization missing|auth no\.?|verify auth"),

    ("External", "MISSING DEMO INSURANCE",
     r"missing demo|missing insurance|primary insurance|verify pos|pos missing"),
    # ── Documentation Review / Records ──────────────
    ("Documentation", "DOCUMENTATION REVIEW",
     r"documentation general|verify anesthesia|review coding|verify pos"),

    ("Documentation", "OP NOTE REQUIRED",
     r"need op note|procedure specifics|compatible diagnosis|screening.*diagnostic"),

    # ── Provider Issues ─────────────────────────────
    ("Provider", "PROVIDER SIGNATURE",
     r"signature missing|crna signature|provider signature"),

    ("Provider", "TEACHING ATTESTATION MISSING",
     r"teaching attestation missing"),

    # ── Authorization / Insurance ───────────────────
    ("External", "AUTHORIZATION MISSING",
     r"authorization missing|auth no\.?|verify auth"),

    ("External", "MISSING DEMO INSURANCE",
     r"missing demo|missing insurance|primary insurance|verify pos|pos missing"),
]
def get_issue_categories(notes_list):
    """
    Scan ALL Notes for an incident using regex.
    Returns list of (Issue_Type, Issue_Category) — one per unique match.
    A note can match multiple categories.
    """
    seen, results = set(), []
    for n in notes_list:
        t = str(n).lower()
        for itype, icat, pattern in ISSUE_TAXONOMY:
            if icat not in seen and _re.search(pattern, t, _re.I):
                seen.add(icat)
                results.append((itype, icat))
    return results if results else [("Other", "Other")]

def get_ir_category(notes_list):
    """Primary category for IR (first match)."""
    cats = get_issue_categories(notes_list)
    return cats[0][1] if cats else "Other"

def get_er_category(notes_list):
    """Primary category for ER (first match)."""
    cats = get_issue_categories(notes_list)
    return cats[0][1] if cats else "Other"

@st.cache_data(show_spinner="Processing data…")
def process_data(df_bytes):
    """Accepts raw CSV bytes — bytes hash reliably for Streamlit cache."""
    import io
    df = pd.read_csv(io.BytesIO(df_bytes))

    # ── Normalise column names — handle spaces/underscores and common variants ──
    # Strip whitespace, then build a canonical mapping
    df.columns = df.columns.str.strip()
    col_map = {
        # Service Date variants
        "Service Date":    "Service_Date",
        "ServiceDate":     "Service_Date",
        "DOS":             "Service_Date",
        "Date of Service": "Service_Date",
        # Entry Date variants
        "Entry Date":      "Entry_Date",
        "EntryDate":       "Entry_Date",
        # Incident variants
        "Incident ID":     "Incident",
        "Incident Id":     "Incident",
        "IncidentID":      "Incident",
        "Incident_ID":     "Incident",
        # Facility variants
        "Facility Alias":  "Facility_Alias",
        "FacilityAlias":   "Facility_Alias",
        # Provider variants
        "Provider Name":   "Provider_Name",
        "ProviderName":    "Provider_Name",
        # IR Number variants
        "IR Number":       "IR_Number",
        "IRNumber":        "IR_Number",
        # IR Status variants
        "IR Status":       "IRStatus",
        # Notes Category variants
        "Notes Category":  "Notes_Category",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    df["Service_Date"] = pd.to_datetime(df["Service_Date"], errors="coerce")
    df["Entry_Date"]   = pd.to_datetime(df.get("Entry_Date", pd.Series(dtype="object")), errors="coerce")
    df["Charge"]       = pd.to_numeric(df["Charge"], errors="coerce")
    df["Notes"]        = df["Notes"].fillna("").astype(str)

    # ── Incident-level aggregation ──────────────
    inc_grp = df.groupby("Incident")

    inc_df = pd.DataFrame()
    inc_df["Incident"]       = list(inc_grp.groups.keys())
    inc_df = inc_df.set_index("Incident")
    inc_df["Facility_Alias"] = inc_grp["Facility_Alias"].first()
    inc_df["Facility"]       = inc_grp["Facility"].first()
    inc_df["Service_Date"]   = inc_grp["Service_Date"].min()
    inc_df["Entry_Date"]     = inc_grp["Entry_Date"].min()
    inc_df["Provider_Name"]  = inc_grp["Provider_Name"].first()
    inc_df["Max_Charge"]     = inc_grp["Charge"].max()

    # Classification
    inc_df["Type"] = inc_grp["Notes"].apply(classify_incident)

    # Charge filter: keep ONLY if Max_Charge != 0 OR all charges are null
    # Incidents where Charge = 0 (and not null) are excluded
    all_null_mask = inc_grp["Charge"].apply(lambda x: x.isna().all())
    inc_df["Keep"] = (inc_df["Max_Charge"] != 0) | all_null_mask
    inc_df = inc_df[inc_df["Keep"]].copy()

    # Result aggregation — normalize "Void" → "Voided" so both treated as same
    def clean_result(val):
        v = str(val).strip()
        if v.lower() == "void":
            return "Voided"
        return v

    inc_df["Result"] = inc_grp["Result"].apply(
        lambda x: " | ".join(
            clean_result(v) for v in x.unique()
            if pd.notna(v) and str(v).strip() not in ("NULL", "nan", "")
        )
    )
    inc_df["Result"] = inc_df["Result"].replace("", "NULL")

    # IR/ER sub-types (Billable / Non-Billable)
    inc_df["IR_Type"]     = inc_grp["Notes"].apply(get_ir_type)
    inc_df["ER_Type"]     = inc_grp["Notes"].apply(get_er_type)

    # Issue categories from Notes column (regex-based)
    inc_df["IR_Category"] = inc_grp["Notes"].apply(get_ir_category)
    inc_df["ER_Category"] = inc_grp["Notes"].apply(get_er_category)

    # ── Open / Closed via Status column ──────────────────────────────────────
    # Open  = Status <> 99 AND not null
    # Closed = Status = 99
    def derive_status(statuses):
        # Open  = at least one non-null Status value that is NOT 99
        # Closed = all non-null Status values are 99
        # Unknown = all Status values are null (ignore these)
        for v in statuses:
            if pd.isna(v):
                continue
            try:
                if int(float(str(v).strip())) != 99:
                    return "Open"
            except:
                continue
        # Only reach here if every non-null value was 99
        has_any = any(pd.notna(v) for v in statuses)
        return "Closed" if has_any else "Unknown"

    inc_df["Status_Label"] = inc_grp["Status"].apply(derive_status)

    # ── Result flags — keyword matching ──────────────────────────────────────
    VOID_KW = r"(?i)\bvoid(?:ed)?\b"
    BAI_KW  = r"(?i)(?:bill\s+as\s+is|BAI)"
    NB_KW   = r"(?i)(?:non[-\s]?billable|non\s+bill\b|NB\b)"

    inc_df["Voided"]       = inc_df["Result"].str.contains(VOID_KW, na=False, regex=True)
    inc_df["Bill_As_Is"]   = inc_df["Result"].str.contains(BAI_KW,  na=False, regex=True)
    inc_df["Non_Billable"] = inc_df["Result"].str.contains(NB_KW,   na=False, regex=True)

    # ── Aging: days from Service_Date to today ────────────────────────────────
    today = pd.Timestamp.today().normalize()
    inc_df["Age_Days"] = (today - inc_df["Service_Date"]).dt.days.clip(lower=0)
    inc_df["Age_Bucket"] = pd.cut(
        inc_df["Age_Days"],
        bins=[-1, 30, 60, 90, 180, 99999],
        labels=["0-30d", "31-60d", "61-90d", "91-180d", "180d+"]
    )

    # ── Total Charge per incident (sum across rows) ───────────────────────────
    charge_sum = inc_grp["Charge"].sum()
    inc_df["Total_Charge"] = inc_df.index.map(charge_sum).fillna(0)

    inc_df = inc_df.reset_index()

    # ── Open flags — computed AFTER reset_index to avoid index misalignment ──
    inc_df["IR_Open"] = (inc_df["Type"] == "IR") & (inc_df["Status_Label"] == "Open")
    inc_df["ER_Open"] = (inc_df["Type"] == "ER") & (inc_df["Status_Label"] == "Open")

    # ── IR → ER Escalation: incidents that have BOTH IR/ and ER/ notes ───────
    # Compute per-incident flags as a Series indexed by Incident, then map onto inc_df
    def has_ir_notes(notes_list):
        return any(str(n).strip().upper().startswith(("IR/","EIR/")) for n in notes_list)
    def has_er_notes(notes_list):
        return any(str(n).strip().upper().startswith("ER/") for n in notes_list)

    had_ir_map = inc_grp["Notes"].apply(has_ir_notes)   # index = Incident ID
    had_er_map = inc_grp["Notes"].apply(has_er_notes)   # index = Incident ID

    inc_df["Had_IR"]       = inc_df["Incident"].map(had_ir_map)
    inc_df["Had_ER"]       = inc_df["Incident"].map(had_er_map)
    inc_df["IR_Escalated"] = inc_df["Had_IR"] & inc_df["Had_ER"]

    # ── Multi-category expansion — fast dict lookup ────────────────────────────
    notes_by_inc = df.groupby("Incident")["Notes"].apply(list)
    inc_meta = inc_df.set_index("Incident")[["Type","Facility_Alias","Service_Date"]].to_dict("index")
    inc_set  = set(inc_meta.keys())

    cat_rows = []
    for inc_id, notes_list in notes_by_inc.items():
        if inc_id not in inc_set:
            continue
        meta = inc_meta[inc_id]
        for itype, icat in get_issue_categories(notes_list):
            cat_rows.append({
                "Incident":       inc_id,
                "Type":           meta["Type"],
                "Facility_Alias": meta["Facility_Alias"],
                "Service_Date":   meta["Service_Date"],
                "Issue_Type":     itype,
                "Issue_Category": icat,
            })
    inc_cats_df = pd.DataFrame(cat_rows) if cat_rows else pd.DataFrame(
        columns=["Incident","Type","Facility_Alias","Service_Date","Issue_Type","Issue_Category"]
    )

    return inc_df, inc_cats_df

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏥 IR / ER Dashboard")
    st.markdown("---")

    st.markdown("### 📅 Time Period")
    period = st.radio("", ["12 Months", "6 Months", "3 Months"], index=0, label_visibility="collapsed")

    period_map = {"12 Months": 365, "6 Months": 180, "3 Months": 90}
    days_back = period_map[period]

    st.markdown("### 🏨 Facilities")

# ── Load data always from script folder ──────────────────────────────────────
_raw_df, _loaded_file = load_data()

# Convert to bytes once for stable cache key into process_data
import io as _io
_buf = _io.BytesIO()
_raw_df.to_csv(_buf, index=False)
_csv_bytes = _buf.getvalue()

inc_df_all, inc_cats_all = process_data(_csv_bytes)
df_raw = _raw_df.copy()

# ── Derive available years and months from actual DOS in data ──
all_years  = sorted(inc_df_all["Service_Date"].dt.year.dropna().unique().astype(int).tolist(), reverse=True)
all_months_in_data = sorted(inc_df_all["Service_Date"].dt.month.dropna().unique().astype(int).tolist())
MONTH_NAMES = {1:"January",2:"February",3:"March",4:"April",5:"May",6:"June",
               7:"July",8:"August",9:"September",10:"October",11:"November",12:"December"}

all_facilities = sorted(inc_df_all["Facility_Alias"].unique())
with st.sidebar:
    selected_facilities = st.multiselect(
        "Filter facilities",
        options=all_facilities,
        default=all_facilities,
        label_visibility="collapsed",
    )

    st.markdown("### 📆 Year (DOS)")
    selected_years = st.multiselect(
        "Filter years",
        options=all_years,
        default=all_years,
        label_visibility="collapsed",
    )

    # Months available for selected years only
    if selected_years:
        months_for_years = sorted(
            inc_df_all[inc_df_all["Service_Date"].dt.year.isin(selected_years)]
            ["Service_Date"].dt.month.dropna().unique().astype(int).tolist()
        )
    else:
        months_for_years = all_months_in_data

    st.markdown("### 🗓 Month (DOS)")
    selected_months = st.multiselect(
        "Filter months",
        options=months_for_years,
        default=months_for_years,
        format_func=lambda x: MONTH_NAMES[x],
        label_visibility="collapsed",
    )

    st.markdown("### 👤 Provider")
    all_providers = sorted(df_raw["Provider_Name"].dropna().unique())
    selected_providers = st.multiselect(
        "Filter providers",
        options=all_providers,
        default=all_providers,
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(f"<small style='color:#475569'>📂 <b>{_loaded_file}</b><br>Data as of {datetime.today().strftime('%b %d, %Y')}</small>", unsafe_allow_html=True)

# ── Date filter — period + DOS year + DOS month ───────────────────────────────
cutoff = inc_df_all["Service_Date"].max() - timedelta(days=days_back)

if selected_years and selected_months:
    inc_df = inc_df_all[
        (inc_df_all["Service_Date"] >= cutoff) &
        (inc_df_all["Facility_Alias"].isin(selected_facilities)) &
        (inc_df_all["Service_Date"].dt.year.isin(selected_years)) &
        (inc_df_all["Service_Date"].dt.month.isin(selected_months))
    ].copy()
else:
    inc_df = pd.DataFrame(columns=inc_df_all.columns)

# Filter category expansion to same incidents
filtered_incidents = set(inc_df["Incident"])
inc_cats_df = inc_cats_all[inc_cats_all["Incident"].isin(filtered_incidents)].copy()

# Also filter raw by provider (for row-level views)
df = df_raw[
    (df_raw["Provider_Name"].isin(selected_providers)) &
    (df_raw["Facility_Alias"].isin(selected_facilities))
].copy()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
col_h1, col_h2 = st.columns([3, 1])
with col_h1:
    st.markdown(f"""
        <div class="dashboard-title">IR / ER Review Dashboard</div>
        <div class="dashboard-subtitle">
            {period} · {', '.join(selected_facilities) if len(selected_facilities) < 4 else f'{len(selected_facilities)} facilities selected'}
            · {', '.join(str(y) for y in sorted(selected_years)) if len(selected_years) < 4 else f'{len(selected_years)} years'}
            · {', '.join(MONTH_NAMES[m][:3] for m in sorted(selected_months)) if len(selected_months) < 6 else 'All months'}
        </div>
    """, unsafe_allow_html=True)
with col_h2:
    st.markdown(f"<div style='text-align:right;padding-top:12px;'><span style='background:#dbeafe;color:#1e40af;padding:4px 12px;border-radius:20px;font-size:12px;font-weight:600;'>Period: {period}</span></div>", unsafe_allow_html=True)

st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)

# ── Empty state guard ─────────────────────────────────────────────────────────
if len(inc_df) == 0:
    if not selected_years or not selected_months:
        st.warning("⚠️ Please select at least one Year and one Month to view data.")
    else:
        yr_str  = ", ".join(str(y) for y in sorted(selected_years))
        mo_str  = ", ".join(MONTH_NAMES[m] for m in sorted(selected_months))
        fac_str = ", ".join(selected_facilities) if len(selected_facilities) <= 4 else f"{len(selected_facilities)} facilities"
        st.info(
            f"📭 **No data found** for the selected filters:\n\n"
            f"- **Period:** {period}\n"
            f"- **Year(s):** {yr_str}\n"
            f"- **Month(s):** {mo_str}\n"
            f"- **Facilities:** {fac_str}\n\n"
            f"Try selecting a wider time period, different years, or different months."
        )
    st.stop()

# ─────────────────────────────────────────────
# KPI CALCULATIONS
# ─────────────────────────────────────────────
total_incidents  = len(inc_df)
ir_df            = inc_df[inc_df["Type"] == "IR"]
er_df            = inc_df[inc_df["Type"] == "ER"]
no_ir_df         = inc_df[inc_df["Type"] == "No IR"]
other_df         = inc_df[inc_df["Type"] == "Other"]

ir_count         = len(ir_df)
er_count         = len(er_df)
no_ir_count      = len(no_ir_df)
other_count      = len(other_df)
ir_er_total      = ir_count + er_count
ir_er_pct        = (ir_er_total / total_incidents * 100) if total_incidents else 0

ir_open          = int(ir_df["IR_Open"].sum())
er_open          = int(er_df["ER_Open"].sum())
voided_count     = int(inc_df["Voided"].sum())
bill_as_is       = int(inc_df["Bill_As_Is"].sum())
non_billable     = int(inc_df["Non_Billable"].sum())

# ─────────────────────────────────────────────
# KPI CARDS ROW 1
# ─────────────────────────────────────────────
def kpi(label, value, sub="", accent="#6366f1"):
    return f"""
    <div class="kpi-card" style="--accent:{accent}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub}</div>
    </div>"""

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    st.markdown(kpi("Total Unique Incidents", f"{total_incidents:,}", f"Charge ≠ 0 or null", "#6366f1"), unsafe_allow_html=True)
with k2:
    st.markdown(kpi("Unique IR Count", f"{ir_count:,}", f"{ir_count/total_incidents*100:.1f}% of incidents" if total_incidents else "—", C["ir"]), unsafe_allow_html=True)
with k3:
    st.markdown(kpi("Unique ER Count", f"{er_count:,}", f"{er_count/total_incidents*100:.1f}% of incidents" if total_incidents else "—", C["er"]), unsafe_allow_html=True)
with k4:
    st.markdown(kpi("No IR", f"{no_ir_count:,}", "Blank / Null notes", C["no_ir"]), unsafe_allow_html=True)
with k5:
    st.markdown(kpi("Other", f"{other_count:,}", "No IR/, ER/ prefix", C["other"]), unsafe_allow_html=True)

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

k6, k7, k8, k9, k10, k11 = st.columns(6)
with k6:
    st.markdown(kpi("IR+ER % of Incidents", f"{ir_er_pct:.1f}%", f"{ir_er_total:,} of {total_incidents:,}", C["good"]), unsafe_allow_html=True)
with k7:
    st.markdown(kpi("IR Open", f"{ir_open:,}", f"{ir_open/ir_count*100:.1f}% of IRs" if ir_count else "—", C["bad"]), unsafe_allow_html=True)
with k8:
    st.markdown(kpi("ER Open", f"{er_open:,}", f"{er_open/er_count*100:.1f}% of ERs" if er_count else "—", C["bad"]), unsafe_allow_html=True)
with k9:
    st.markdown(kpi("Voided", f"{voided_count:,}", "From Result column", C["neutral"]), unsafe_allow_html=True)
with k10:
    st.markdown(kpi("Bill As Is", f"{bill_as_is:,}", "From Result column", C["neutral"]), unsafe_allow_html=True)
with k11:
    st.markdown(kpi("Non-Billable", f"{non_billable:,}", "From Result column", C["bad"]), unsafe_allow_html=True)

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview & Trends",
    "🏨 Facility Analysis",
    "🔍 IR Deep Dive",
    "🔍 ER Deep Dive",
    "📈 Analytics & Alerts",
])

# ═══════════════════════════════════════════
# TAB 1 — OVERVIEW & TRENDS
# ═══════════════════════════════════════════
with tab1:
    r1c1, r1c2 = st.columns([1, 1])

    # — Incident Type Donut — IR and ER only —
    with r1c1:
        donut_df = inc_df[inc_df["Type"].isin(["IR", "ER"])]
        type_counts = donut_df["Type"].value_counts().reset_index()
        type_counts.columns = ["Type", "Count"]
        color_map = {"IR": C["ir"], "ER": C["er"]}
        ir_er_total_donut = type_counts["Count"].sum()
        fig_donut = px.pie(
            type_counts, values="Count", names="Type",
            hole=0.62, color="Type", color_discrete_map=color_map,
            title="IR vs ER Breakdown",
        )
        fig_donut.update_traces(textposition="outside", textinfo="percent+label",
                                 marker_line_width=2, marker_line_color="white")
        fig_donut.update_layout(**PLOTLY_TEMPLATE["layout"],
                                 height=320,
                                 annotations=[dict(text=f"<b>{ir_er_total_donut}</b><br>IR+ER", x=0.5, y=0.5,
                                                    font_size=16, showarrow=False, font_color="#0f172a")])
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    # — Monthly Trend — stacked bar (IR+ER count) + % line on secondary axis —
    with r1c2:
        inc_df["Month"] = inc_df["Service_Date"].dt.to_period("M").astype(str)

        month_totals = inc_df.groupby("Month").size().reset_index(name="Total")
        monthly = (
            inc_df[inc_df["Type"].isin(["IR","ER"])]
            .groupby(["Month","Type"]).size()
            .reset_index(name="Count")
        )
        monthly = monthly.merge(month_totals, on="Month", how="left")
        monthly["Pct"] = (monthly["Count"] / monthly["Total"] * 100).round(1)

        # Pivot for stacked bars
        monthly_pivot = monthly.pivot(index="Month", columns="Type", values="Count").fillna(0).reset_index()
        monthly_pivot.columns.name = None

        # Merge totals and % back
        month_irer_pct = (
            monthly.groupby("Month")
            .apply(lambda x: (x["Count"].sum() / x["Total"].iloc[0] * 100).round(1))
            .reset_index(name="IR_ER_Pct")
        )
        monthly_pivot = monthly_pivot.merge(month_irer_pct, on="Month", how="left")
        monthly_pivot = monthly_pivot.merge(month_totals, on="Month", how="left")

        fig_trend = go.Figure()

        # Stacked bars
        if "IR" in monthly_pivot.columns:
            fig_trend.add_trace(go.Bar(
                x=monthly_pivot["Month"], y=monthly_pivot["IR"],
                name="IR", marker_color=C["ir"],
                text=monthly_pivot["IR"].astype(int),
                textposition="inside",
            ))
        if "ER" in monthly_pivot.columns:
            fig_trend.add_trace(go.Bar(
                x=monthly_pivot["Month"], y=monthly_pivot["ER"],
                name="ER", marker_color=C["er"],
                text=monthly_pivot["ER"].astype(int),
                textposition="inside",
            ))

        # Total incidents label on top of stacked bar
        ir_col = monthly_pivot["IR"] if "IR" in monthly_pivot.columns else 0
        er_col = monthly_pivot["ER"] if "ER" in monthly_pivot.columns else 0
        monthly_pivot["StackTop"] = ir_col + er_col
        monthly_pivot["TotalLabel"] = monthly_pivot["Total"].astype(int).astype(str)
        fig_trend.add_trace(go.Scatter(
            x=monthly_pivot["Month"],
            y=monthly_pivot["StackTop"],
            mode="text",
            text=monthly_pivot["TotalLabel"],
            textposition="top center",
            textfont=dict(size=10, color="#334155", family="DM Sans"),
            showlegend=False,
            hoverinfo="skip",
        ))

        # % line on secondary axis
        fig_trend.add_trace(go.Scatter(
            x=monthly_pivot["Month"],
            y=monthly_pivot["IR_ER_Pct"],
            name="% of Total",
            mode="lines+markers+text",
            line=dict(color="#0f172a", width=2, dash="dot"),
            marker=dict(size=7),
            text=[f"{v:.1f}%" for v in monthly_pivot["IR_ER_Pct"]],
            textposition="top center",
            textfont=dict(size=10, color="#0f172a"),
            yaxis="y2",
        ))

        fig_trend.update_layout(
            **PLOTLY_TEMPLATE["layout"],
            height=370,
            title="Monthly IR/ER Count (Stacked) & % of Total Incidents",
            barmode="stack",
            xaxis_tickangle=-30,
        )
        fig_trend.layout.yaxis.update(title="Count", gridcolor="#f1f5f9")
        fig_trend.layout.yaxis2 = dict(
            title="% of Total Incidents",
            overlaying="y",
            side="right",
            showgrid=False,
            range=[0, max(monthly_pivot["IR_ER_Pct"].max() * 1.4, 10)],
            ticksuffix="%",
        )
        fig_trend.layout.legend.update(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    r2c1, r2c3 = st.columns([1, 1])

    # — IR/ER % of incidents per facility —
    with r2c1:
        fac_total  = inc_df.groupby("Facility_Alias").size().reset_index(name="Total")
        fac_irer   = inc_df[inc_df["Type"].isin(["IR","ER"])].groupby("Facility_Alias").size().reset_index(name="IR_ER")
        fac_merged = fac_total.merge(fac_irer, on="Facility_Alias", how="left").fillna(0)
        fac_merged["Pct"] = (fac_merged["IR_ER"] / fac_merged["Total"] * 100).round(1)
        fac_merged = fac_merged.sort_values("Pct", ascending=True)

        fig_pct = go.Figure(go.Bar(
            x=fac_merged["Pct"], y=fac_merged["Facility_Alias"],
            orientation="h",
            marker=dict(
                color=fac_merged["Pct"],
                colorscale=[[0, C["good"]], [0.5, C["er"]], [1, C["bad"]]],
                showscale=True,
                colorbar=dict(title="% IR+ER", thickness=12, len=0.7, ticksuffix="%"),
            ),
            text=[f"{int(r.IR_ER)} / {int(r.Total)}  ({r.Pct:.1f}%)" for r in fac_merged.itertuples()],
            textposition="outside",
        ))
        fig_pct.update_layout(**PLOTLY_TEMPLATE["layout"], height=280,
                               title="% IR+ER from Total Incidents by Facility",
                               xaxis_title="% Share", yaxis_title="")
        st.plotly_chart(fig_pct, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    # — IR → ER Escalation % per facility —
    with r2c3:
        esc_fac = inc_df.groupby("Facility_Alias").agg(
            IR_Total=("Had_IR", "sum"),
            Escalated=("IR_Escalated", "sum"),
        ).reset_index()
        esc_fac["Escalation_%"] = (
            esc_fac["Escalated"] / esc_fac["IR_Total"].replace(0, pd.NA) * 100
        ).fillna(0).round(1)
        esc_fac = esc_fac.sort_values("Escalation_%", ascending=True)

        fig_esc = go.Figure(go.Bar(
            x=esc_fac["Escalation_%"],
            y=esc_fac["Facility_Alias"],
            orientation="h",
            marker_color=[C["bad"] if p > 20 else C["er"] if p > 0 else C["good"]
                          for p in esc_fac["Escalation_%"]],
            text=[f"{p:.1f}%  ({int(e)}/{int(t)})"
                  for p, e, t in zip(esc_fac["Escalation_%"],
                                     esc_fac["Escalated"],
                                     esc_fac["IR_Total"])],
            textposition="outside",
        ))
        fig_esc.update_layout(
            **PLOTLY_TEMPLATE["layout"], height=280,
            title="% IR Escalated to ER by Facility",
            xaxis_title="% of IRs → ER", yaxis_title="",
            xaxis_range=[0, max(esc_fac["Escalation_%"].max() * 1.3, 10)],
        )
        st.plotly_chart(fig_esc, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    # — Open/Closed + Result Flags summary —
    r3c1, r3c2, r3c3 = st.columns(3)
    with r3c1:
        # Open IR/ER Aging Buckets (replaces Open vs Closed)
        open_irer_ov = inc_df[
            ((inc_df["Type"] == "IR") & (inc_df["IR_Open"])) |
            ((inc_df["Type"] == "ER") & (inc_df["ER_Open"]))
        ].copy()
        if len(open_irer_ov) == 0:
            open_irer_ov = inc_df[inc_df["Type"].isin(["IR","ER"])].copy()
        age_ov = open_irer_ov.groupby(["Age_Bucket","Type"]).size().reset_index(name="Count")
        fig_age_ov = px.bar(
            age_ov, x="Age_Bucket", y="Count", color="Type",
            color_discrete_map={"IR": C["ir"], "ER": C["er"]},
            title="Open IR/ER — Aging Buckets",
            barmode="group",
            text="Count",
            category_orders={"Age_Bucket": ["0-30d","31-60d","61-90d","91-180d","180d+"]},
        )
        fig_age_ov.update_traces(textposition="outside")
        fig_age_ov.update_layout(**PLOTLY_TEMPLATE["layout"], height=260,
                                  xaxis_title="Age", yaxis_title="Count")
        st.plotly_chart(fig_age_ov, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    with r3c2:
        flags = pd.DataFrame({
            "Flag":  ["Voided", "Bill As Is", "Non-Billable"],
            "Count": [voided_count, bill_as_is, non_billable],
        })
        fig_flags = px.bar(flags, x="Flag", y="Count",
                           color="Flag",
                           color_discrete_map={"Voided":C["bad"],"Bill As Is":C["neutral"],"Non-Billable":C["other"]},
                           title="Incident Resolution Outcomes — Voided / Bill As Is / Non-Billable", text="Count")
        fig_flags.update_layout(**PLOTLY_TEMPLATE["layout"], height=260,
                                 xaxis_title="", yaxis_title="Count", showlegend=False)
        st.plotly_chart(fig_flags, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    with r3c3:
        v_by_fac = inc_df[inc_df["Voided"]].groupby("Facility_Alias").size().reset_index(name="Voided")
        b_by_fac = inc_df[inc_df["Bill_As_Is"]].groupby("Facility_Alias").size().reset_index(name="BillAsIs")
        nb_by_fac= inc_df[inc_df["Non_Billable"]].groupby("Facility_Alias").size().reset_index(name="NonBillable")
        flag_fac = v_by_fac.merge(b_by_fac, on="Facility_Alias", how="outer").merge(nb_by_fac, on="Facility_Alias", how="outer").fillna(0)
        fig_flag_fac = go.Figure()
        fig_flag_fac.add_trace(go.Bar(name="Voided",       x=flag_fac["Facility_Alias"], y=flag_fac["Voided"],      marker_color=C["bad"]))
        fig_flag_fac.add_trace(go.Bar(name="Bill As Is",   x=flag_fac["Facility_Alias"], y=flag_fac["BillAsIs"],    marker_color=C["neutral"]))
        fig_flag_fac.add_trace(go.Bar(name="Non-Billable", x=flag_fac["Facility_Alias"], y=flag_fac["NonBillable"], marker_color=C["other"]))
        fig_flag_fac.update_layout(**PLOTLY_TEMPLATE["layout"], height=260,
                                    title="Resolution Outcomes by Facility (Voided / Bill As Is / Non-Billable)", barmode="group",
                                    xaxis_title="", yaxis_title="Count")
        st.plotly_chart(fig_flag_fac, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    # — Issue Category charts — All IR+ER | Open IR+ER only ——————————————————
    st.markdown('<div class="section-header">🏷 Issue Categories — IR & ER Incidents</div>', unsafe_allow_html=True)

    ir_er_cats = inc_cats_df[inc_cats_df["Type"].isin(["IR", "ER"])]

    # Open incident IDs
    open_inc_ids_ov = set(inc_df[
        ((inc_df["Type"] == "IR") & (inc_df["IR_Open"])) |
        ((inc_df["Type"] == "ER") & (inc_df["ER_Open"]))
    ]["Incident"])
    open_cats_ov = inc_cats_df[inc_cats_df["Incident"].isin(open_inc_ids_ov)]

    cat_col1, cat_col2 = st.columns(2)

    with cat_col1:
        cat_counts = ir_er_cats.groupby("Issue_Category").size().reset_index(name="Count")
        cat_counts["Pct"] = (cat_counts["Count"] / cat_counts["Count"].sum() * 100).round(1)
        cat_counts = cat_counts.sort_values("Count", ascending=True)
        fig_icat = px.bar(
            cat_counts, x="Count", y="Issue_Category", orientation="h",
            color="Pct", color_continuous_scale=["#bfdbfe","#1e40af"],
            title="Issue Category Distribution — All IR+ER",
            text=[f"{r.Count}  ({r.Pct:.1f}%)" for r in cat_counts.itertuples()],
        )
        fig_icat.update_traces(textposition="outside")
        fig_icat.update_yaxes(categoryorder="total ascending")
        fig_icat.update_layout(**PLOTLY_TEMPLATE["layout"],
                               height=max(280, len(cat_counts) * 48),
                               xaxis_title="Count", yaxis_title="",
                               coloraxis_colorbar=dict(title="% Share", thickness=12, len=0.6))
        st.plotly_chart(fig_icat, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    with cat_col2:
        if len(open_cats_ov):
            open_cat_counts = open_cats_ov.groupby("Issue_Category").size().reset_index(name="Count")
            open_cat_counts["Pct"] = (open_cat_counts["Count"] / open_cat_counts["Count"].sum() * 100).round(1)
            open_cat_counts = open_cat_counts.sort_values("Count", ascending=True)
            fig_icat_open = px.bar(
                open_cat_counts, x="Count", y="Issue_Category", orientation="h",
                color="Pct", color_continuous_scale=["#fca5a5","#b91c1c"],
                title="Issue Category Distribution — Open IR+ER Only",
                text=[f"{r.Count}  ({r.Pct:.1f}%)" for r in open_cat_counts.itertuples()],
            )
            fig_icat_open.update_traces(textposition="outside")
            fig_icat_open.update_yaxes(categoryorder="total ascending")
            fig_icat_open.update_layout(**PLOTLY_TEMPLATE["layout"],
                                        height=max(280, len(open_cat_counts) * 48),
                                        xaxis_title="Count", yaxis_title="",
                                        coloraxis_colorbar=dict(title="% Share", thickness=12, len=0.6))
            st.plotly_chart(fig_icat_open, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})
        else:
            st.info("No open IR or ER incidents in current filter.")

    # ── Incident Detail Table ────────────────────────────────────────────────
    st.markdown('<div class="section-header">📋 Incident Detail</div>', unsafe_allow_html=True)

    detail_cols = ["Incident","Facility_Alias","Facility","Service_Date","Type",
                   "IR_Category","ER_Category","IR_Type","ER_Type",
                   "Status_Label","Total_Charge","Age_Days","Age_Bucket",
                   "Voided","Bill_As_Is","Non_Billable","Provider_Name"]
    detail_df = inc_df[[c for c in detail_cols if c in inc_df.columns]].copy()
    detail_df["Service_Date"] = detail_df["Service_Date"].dt.strftime("%m/%d/%Y")
    detail_df["Status_Label"] = detail_df["Status_Label"].replace("Unknown", "Closed")
    detail_df["Total_Charge"] = detail_df["Total_Charge"].apply(
        lambda v: f"${v:,.0f}" if pd.notna(v) and v != 0 else "—"
    )
    st.dataframe(
        detail_df.rename(columns={
            "Facility_Alias": "Fac", "Service_Date": "DOS", "IR_Category": "IR Category",
            "ER_Category": "ER Category", "IR_Type": "IR Billable", "ER_Type": "ER Billable",
            "Status_Label": "Status", "Total_Charge": "Charge",
            "Age_Days": "Age (Days)", "Age_Bucket": "Age Bucket",
            "Bill_As_Is": "Bill As Is", "Non_Billable": "Non-Billable",
            "Provider_Name": "Provider",
        }),
        use_container_width=True,
        height=300,
    )

# ═══════════════════════════════════════════
with tab2:

    # fac_stats needed by all sections — compute first
    fac_stats = inc_df.groupby("Facility_Alias").agg(
        Total_Incidents=("Incident", "count"),
        IR_Count=("Type", lambda x: (x == "IR").sum()),
        ER_Count=("Type", lambda x: (x == "ER").sum()),
        IR_Open=("IR_Open", "sum"),
        ER_Open=("ER_Open", "sum"),
        Voided=("Voided", "sum"),
        Bill_As_Is=("Bill_As_Is", "sum"),
        Non_Billable=("Non_Billable", "sum"),
    ).reset_index()
    fac_stats["IR+ER"] = fac_stats["IR_Count"] + fac_stats["ER_Count"]
    fac_stats["% IR+ER"] = (fac_stats["IR+ER"] / fac_stats["Total_Incidents"] * 100).round(1)
    fac_stats["IR Open %"] = (fac_stats["IR_Open"] / fac_stats["IR_Count"].replace(0,1) * 100).round(1)
    fac_stats["ER Open %"] = (fac_stats["ER_Open"] / fac_stats["ER_Count"].replace(0,1) * 100).round(1)

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    fc1, fc2 = st.columns(2)

    # ── Worst facilities (highest % IR+ER) ──
    with fc1:
        st.markdown('<div class="section-header">🔴 Worst Facilities — Client Analysis</div>', unsafe_allow_html=True)
        worst = fac_stats.sort_values("% IR+ER", ascending=False).head(6)
        fig_worst = go.Figure(go.Bar(
            x=worst["% IR+ER"], y=worst["Facility_Alias"],
            orientation="h",
            marker=dict(color=worst["% IR+ER"], colorscale=[[0,"#fca5a5"],[1,"#b91c1c"]]),
            text=[f"{int(r['IR+ER'])} / {int(r['Total_Incidents'])}  ({r['% IR+ER']:.1f}%)" for _, r in worst.iterrows()],
            textposition="outside",
        ))
        fig_worst.update_layout(**PLOTLY_TEMPLATE["layout"], height=280,
                                 xaxis_title="% IR+ER", yaxis_title="",
                                 xaxis_range=[0, max(worst["% IR+ER"])*1.4])
        st.plotly_chart(fig_worst, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    # ── Best facilities (lowest % IR+ER) ──
    with fc2:
        st.markdown('<div class="section-header">🟢 Best Facilities — Client Analysis</div>', unsafe_allow_html=True)
        best = fac_stats.sort_values("% IR+ER", ascending=True).head(6)
        fig_best = go.Figure(go.Bar(
            x=best["% IR+ER"], y=best["Facility_Alias"],
            orientation="h",
            marker=dict(color=best["% IR+ER"], colorscale=[[0,"#6ee7b7"],[1,"#059669"]]),
            text=[f"{int(r['IR+ER'])} / {int(r['Total_Incidents'])}  ({r['% IR+ER']:.1f}%)" for _, r in best.iterrows()],
            textposition="outside",
        ))
        fig_best.update_layout(**PLOTLY_TEMPLATE["layout"], height=280,
                                 xaxis_title="% IR+ER", yaxis_title="",
                                 xaxis_range=[0, max(best["% IR+ER"])*1.4])
        st.plotly_chart(fig_best, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    # ── Stacked bar: IR + ER + Total incidents + % line ──────────────────────
    fac_order = fac_stats.sort_values("Total_Incidents", ascending=False)["Facility_Alias"].tolist()

    fig_stack = go.Figure()

    # IR bars
    fig_stack.add_trace(go.Bar(
        x=fac_stats["Facility_Alias"], y=fac_stats["IR_Count"],
        name="IR", marker_color=C["ir"],
        text=fac_stats["IR_Count"].astype(int),
        textposition="inside",
    ))
    # ER bars
    fig_stack.add_trace(go.Bar(
        x=fac_stats["Facility_Alias"], y=fac_stats["ER_Count"],
        name="ER", marker_color=C["er"],
        text=fac_stats["ER_Count"].astype(int),
        textposition="inside",
    ))
    # Total incidents as count label on top (invisible zero-height bar)
    fig_stack.add_trace(go.Bar(
        x=fac_stats["Facility_Alias"],
        y=[0] * len(fac_stats),
        text=fac_stats["Total_Incidents"].astype(int).astype(str),
        textposition="outside",
        marker_color="rgba(0,0,0,0)",
        showlegend=False,
        hoverinfo="skip",
        base=fac_stats["IR+ER"],
        textfont=dict(size=12, color="#0f172a"),
    ))

    fig_stack.update_layout(**PLOTLY_TEMPLATE["layout"],
                             height=340,
                             title="IR & ER Breakdown by Facility",
                             barmode="stack",
                             xaxis_title="Facility",
                             )
    fig_stack.layout.xaxis.update(categoryorder="array", categoryarray=fac_order)
    fig_stack.layout.yaxis.update(title="Count", gridcolor="#f1f5f9")
    fig_stack.layout.legend.update(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    st.plotly_chart(fig_stack, use_container_width=True, config={"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}})

    # ── Monthly trend + DOW trend for IR+ER combined ──────────────────────────
    st.markdown('<div class="section-header">📈 IR & ER Volume Trends by Facility</div>', unsafe_allow_html=True)

    MCFG2 = {"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}}

    irer_fac = inc_df[inc_df["Type"].isin(["IR","ER"])].copy()
    irer_fac["Month"] = irer_fac["Service_Date"].dt.to_period("M").astype(str)

    # DOW vars needed for both rows
    dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    irer_fac["DOW"] = irer_fac["Service_Date"].dt.day_name()
    n_months_fac = max(irer_fac["Service_Date"].dt.to_period("M").nunique(), 1)

    # ── Row 1: IR vs ER DOW (all facilities) | Monthly IR+ER Volume by Facility ──
    ft1, ft2 = st.columns(2)

    with ft1:
        # Overall DOW trend IR vs ER
        dow_type = irer_fac.groupby(["DOW","Type"]).size().reset_index(name="Count")
        dow_type["Avg"] = (dow_type["Count"] / n_months_fac).round(0).astype(int)
        dow_type["DOW"] = pd.Categorical(dow_type["DOW"], categories=dow_order, ordered=True)
        dow_type = dow_type.sort_values("DOW")

        fig_dow_type = px.bar(
            dow_type, x="DOW", y="Avg", color="Type",
            color_discrete_map={"IR": C["ir"], "ER": C["er"]},
            title="IR vs ER Average by Day of Week (All Facilities)",
            barmode="group",
            text=[str(v) for v in dow_type["Avg"]],
        )
        fig_dow_type.update_traces(textposition="outside")
        fig_dow_type.update_layout(**PLOTLY_TEMPLATE["layout"], height=320,
                                    xaxis_title="", yaxis_title="Avg Incidents/Month")
        st.plotly_chart(fig_dow_type, use_container_width=True, config=MCFG2)

    with ft2:
        # Monthly volume per facility — stacked, facility count inside + total on top
        monthly_fac = irer_fac.groupby(["Month","Facility_Alias"]).size().reset_index(name="Count")
        monthly_total = irer_fac.groupby("Month").size().reset_index(name="Total")

        monthly_fac = monthly_fac.merge(monthly_total, on="Month", how="left")
        monthly_fac["Pct"] = (monthly_fac["Count"] / monthly_fac["Total"] * 100).round(1)
        monthly_fac["Label"] = monthly_fac.apply(lambda r: f"{int(r.Count)} ({r.Pct:.0f}%)", axis=1)

        fig_mth_fac = px.bar(
            monthly_fac, x="Month", y="Count", color="Facility_Alias",
            title="Monthly IR+ER Volume by Facility",
            barmode="stack",
            text="Label",
        )
        fig_mth_fac.update_traces(textposition="inside", textfont_size=9)

        fig_mth_fac.add_trace(go.Bar(
            x=monthly_total["Month"],
            y=[0] * len(monthly_total),
            text=monthly_total["Total"].astype(str),
            textposition="outside",
            marker_color="rgba(0,0,0,0)",
            showlegend=False,
            hoverinfo="skip",
            base=monthly_total["Total"],
            textfont=dict(size=12, color="#0f172a"),
        ))

        fig_mth_fac.update_layout(**PLOTLY_TEMPLATE["layout"], height=320,
                                   xaxis_title="", yaxis_title="Count",
                                   xaxis_tickangle=-30, legend_title="Facility",
                                   barmode="stack")
        st.plotly_chart(fig_mth_fac, use_container_width=True, config=MCFG2)

    # ── Row 2: IR+ER Average by DOW per Facility (full width) ────────────────
    dow_fac = irer_fac.groupby(["DOW","Facility_Alias"]).size().reset_index(name="Count")
    dow_fac["Avg"] = (dow_fac["Count"] / n_months_fac).round(0).astype(int)
    dow_fac["DOW"] = pd.Categorical(dow_fac["DOW"], categories=dow_order, ordered=True)
    dow_fac = dow_fac.sort_values("DOW")

    fig_dow_fac = px.bar(
        dow_fac, x="DOW", y="Avg", color="Facility_Alias",
        title="IR+ER Average by Day of Week — per Facility",
        barmode="group",
        text=dow_fac["Avg"].astype(str),
    )
    fig_dow_fac.update_traces(textposition="outside", textfont_size=9)
    fig_dow_fac.update_layout(**PLOTLY_TEMPLATE["layout"], height=320,
                               xaxis_title="", yaxis_title="Avg Incidents/Month",
                               legend_title="Facility")
    st.plotly_chart(fig_dow_fac, use_container_width=True, config=MCFG2)

    # ── DOS IR/ER Review — Facility Level table (at bottom) ──────────────────
    st.markdown('<div class="section-header">DOS IR/ER Review — Facility Level</div>', unsafe_allow_html=True)

    def color_irer_pct(val):
        if not isinstance(val, (int, float)):
            return ""
        if val >= 70:
            return "background-color:#fca5a5;color:#7f1d1d"
        elif val >= 50:
            return "background-color:#fde68a;color:#78350f"
        else:
            return "background-color:#bbf7d0;color:#14532d"

    def color_open_pct(val):
        if not isinstance(val, (int, float)):
            return ""
        if val >= 60:
            return "background-color:#fca5a5;color:#7f1d1d"
        elif val >= 30:
            return "background-color:#fde68a;color:#78350f"
        else:
            return "background-color:#bbf7d0;color:#14532d"

    st.dataframe(
        fac_stats.rename(columns={"Facility_Alias": "Facility"}).style
            .applymap(color_irer_pct,  subset=["% IR+ER"])
            .applymap(color_open_pct,  subset=["IR Open %", "ER Open %"])
            .format({"% IR+ER": "{:.1f}%", "IR Open %": "{:.1f}%", "ER Open %": "{:.1f}%"}),
        use_container_width=True, height=220
    )


# ═══════════════════════════════════════════
# TAB 3 — IR DEEP DIVE
# ═══════════════════════════════════════════
with tab3:
    if ir_count == 0:
        st.info("No IR incidents in selected period/facilities.")
    else:
        st.markdown('<div class="section-header">IR Incident Analysis</div>', unsafe_allow_html=True)

        ia1, ia2, ia3, ia4, ia5 = st.columns(5)
        with ia1:
            st.markdown(kpi("Total IR", f"{ir_count:,}", f"{ir_count/total_incidents*100:.1f}% of incidents", C["ir"]), unsafe_allow_html=True)
        with ia2:
            ir_bill = (ir_df["IR_Type"] == "Billable").sum()
            st.markdown(kpi("Billable IR", f"{ir_bill:,}", f"{ir_bill/ir_count*100:.1f}%", C["good"]), unsafe_allow_html=True)
        with ia3:
            ir_nb = (ir_df["IR_Type"] == "Non-Billable").sum()
            st.markdown(kpi("Non-Billable IR", f"{ir_nb:,}", f"{ir_nb/ir_count*100:.1f}%", C["bad"]), unsafe_allow_html=True)
        with ia4:
            st.markdown(kpi("IR Open", f"{ir_open:,}", f"{ir_open/ir_count*100:.1f}% open" if ir_count else "—", C["bad"]), unsafe_allow_html=True)
        with ia5:
            ir_closed = int((ir_df["Status_Label"].replace("Unknown","Closed") == "Closed").sum())
            st.markdown(kpi("IR Closed", f"{ir_closed:,}", f"{ir_closed/ir_count*100:.1f}% of IRs" if ir_count else "—", C["ir"]), unsafe_allow_html=True)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        MCFG = {"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}}
        ir_cats_filtered = inc_cats_df[inc_cats_df["Type"] == "IR"]

        # ── Row 1: Issue Category (all) + Issue Category (Open only) ──
        ic_r1a, ic_r1b = st.columns(2)
        with ic_r1a:
            ir_cat_dist = ir_cats_filtered.groupby("Issue_Category").size().reset_index(name="Count")
            ir_cat_dist["Pct"] = (ir_cat_dist["Count"] / ir_cat_dist["Count"].sum() * 100).round(1)
            ir_cat_dist = ir_cat_dist.sort_values("Count", ascending=True)
            fig_ir_icat = px.bar(ir_cat_dist, x="Count", y="Issue_Category", orientation="h",
                                  color="Pct", color_continuous_scale=["#bfdbfe","#1e40af"],
                                  title="IR — Issue Category (All)",
                                  text=[f"{r.Count}  ({r.Pct:.1f}%)" for r in ir_cat_dist.itertuples()])
            fig_ir_icat.update_traces(textposition="outside")
            fig_ir_icat.update_yaxes(categoryorder="total ascending")
            fig_ir_icat.update_layout(**PLOTLY_TEMPLATE["layout"],
                                      height=max(260, len(ir_cat_dist)*48),
                                      xaxis_title="Count", yaxis_title="",
                                      coloraxis_colorbar=dict(title="% Share", thickness=12, len=0.6))
            st.plotly_chart(fig_ir_icat, use_container_width=True, config=MCFG)

        with ic_r1b:
            # Issue category for OPEN IRs only
            ir_open_incidents = set(ir_df[ir_df["IR_Open"]]["Incident"])
            ir_cats_open = inc_cats_df[inc_cats_df["Incident"].isin(ir_open_incidents)]
            if len(ir_cats_open):
                ir_cat_open_dist = ir_cats_open.groupby("Issue_Category").size().reset_index(name="Count")
                ir_cat_open_dist["Pct"] = (ir_cat_open_dist["Count"] / ir_cat_open_dist["Count"].sum() * 100).round(1)
                ir_cat_open_dist = ir_cat_open_dist.sort_values("Count", ascending=True)
                fig_ir_icat_open = px.bar(ir_cat_open_dist, x="Count", y="Issue_Category", orientation="h",
                                           color="Pct", color_continuous_scale=["#fca5a5","#b91c1c"],
                                           title="IR — Issue Category (Open Only)",
                                           text=[f"{r.Count}  ({r.Pct:.1f}%)" for r in ir_cat_open_dist.itertuples()])
                fig_ir_icat_open.update_traces(textposition="outside")
                fig_ir_icat_open.update_yaxes(categoryorder="total ascending")
                fig_ir_icat_open.update_layout(**PLOTLY_TEMPLATE["layout"],
                                               height=max(260, len(ir_cat_open_dist)*48),
                                               xaxis_title="Count", yaxis_title="",
                                               coloraxis_colorbar=dict(title="% Share", thickness=12, len=0.6))
                st.plotly_chart(fig_ir_icat_open, use_container_width=True, config=MCFG)
            else:
                st.info("No open IR incidents in current filter.")

        # ── Row 2: Open vs Closed by Facility (full width) ──
        ir_fac_open = ir_df.copy()
        ir_fac_open["Status_Label"] = ir_fac_open["Status_Label"].replace("Unknown", "Closed")
        ir_fac_open = ir_fac_open.groupby(["Facility_Alias","Status_Label"]).size().reset_index(name="Count")
        fig_ir_fac = px.bar(ir_fac_open, x="Facility_Alias", y="Count", color="Status_Label",
                             color_discrete_map={"Open": C["bad"], "Closed": C["ir"]},
                             title="IR Open vs Closed by Facility", barmode="stack", text_auto=True)
        fig_ir_fac.update_layout(**PLOTLY_TEMPLATE["layout"], height=280, xaxis_title="", yaxis_title="Count")
        st.plotly_chart(fig_ir_fac, use_container_width=True, config=MCFG)

        # ── Row 3: Monthly Volume with per-month avg + Day of Week trend ──
        ic_r3a, ic_r3b = st.columns(2)
        with ic_r3a:
            ir_df["Month"]     = ir_df["Service_Date"].dt.to_period("M").astype(str)
            ir_df["MonthName"] = ir_df["Service_Date"].dt.strftime("%b")  # Jan, Feb ...
            ir_monthly_vol = ir_df.groupby("Month").size().reset_index(name="Count")
            total_ir = ir_monthly_vol["Count"].sum()
            ir_monthly_vol["Pct"] = (ir_monthly_vol["Count"] / total_ir * 100).round(1)

            # Per-calendar-month average (avg of all Januaries, all Februaries, ...)
            ir_df["CalMonth"] = ir_df["Service_Date"].dt.month
            ir_cal_avg = ir_df.groupby(["Month","CalMonth"]).size().reset_index(name="Count2")
            ir_cal_avg2 = ir_df.groupby("CalMonth").size().reset_index(name="Total")
            n_years_ir = max(ir_df["Service_Date"].dt.year.nunique(), 1)
            ir_cal_avg2["Avg"] = (ir_cal_avg2["Total"] / n_years_ir).round(1)
            # Map CalMonth avg back to Month string
            month_to_calmonth = ir_df.drop_duplicates("Month").set_index("Month")["CalMonth"].to_dict()
            calmonth_to_avg = ir_cal_avg2.set_index("CalMonth")["Avg"].to_dict()
            ir_monthly_vol["CalMonthAvg"] = ir_monthly_vol["Month"].map(month_to_calmonth).map(calmonth_to_avg)

            fig_ir_avg = go.Figure()
            fig_ir_avg.add_trace(go.Bar(
                x=ir_monthly_vol["Month"],
                y=ir_monthly_vol["Count"],
                marker_color=C["ir"],
                name="Monthly Count",
                text=[f"{r.Count}<br>{r.Pct:.1f}%" for r in ir_monthly_vol.itertuples()],
                textposition="outside",
            ))
            fig_ir_avg.add_trace(go.Scatter(
                x=ir_monthly_vol["Month"],
                y=ir_monthly_vol["CalMonthAvg"],
                mode="lines+markers",
                name="Month Avg",
                line=dict(color=C["bad"], dash="dash", width=2),
                marker=dict(size=6),
            ))
            fig_ir_avg.update_layout(**PLOTLY_TEMPLATE["layout"], height=280,
                                      title="IR Monthly Volume & Per-Month Average",
                                      xaxis_title="", yaxis_title="Count",
                                      xaxis_tickangle=-30)
            st.plotly_chart(fig_ir_avg, use_container_width=True, config=MCFG)

        with ic_r3b:
            dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            ir_df["DOW"] = ir_df["Service_Date"].dt.day_name()
            ir_dow = ir_df.groupby("DOW").size().reset_index(name="Count")
            # Avg per DOW = total / number of weeks
            n_months_ir = max(ir_df["Service_Date"].dt.to_period("M").nunique(), 1)
            ir_dow["Avg"] = (ir_dow["Count"] / n_months_ir).round(0).astype(int)
            ir_dow["DOW"] = pd.Categorical(ir_dow["DOW"], categories=dow_order, ordered=True)
            ir_dow = ir_dow.sort_values("DOW")
            fig_ir_dow = go.Figure()
            fig_ir_dow.add_trace(go.Bar(x=ir_dow["DOW"], y=ir_dow["Avg"],
                                         marker_color=[C["bad"] if v == ir_dow["Avg"].max()
                                                       else C["ir"] for v in ir_dow["Avg"]],
                                         text=[str(v) for v in ir_dow["Avg"]],
                                         textposition="outside", name="Avg/Week"))
            fig_ir_dow.update_layout(**PLOTLY_TEMPLATE["layout"], height=260,
                                      title="IR Average by Day of Week",
                                      xaxis_title="", yaxis_title="Avg Incidents/Month")
            st.plotly_chart(fig_ir_dow, use_container_width=True, config=MCFG)

        # ── Detail table ──
        st.markdown('<div class="section-header">IR Incident Detail</div>', unsafe_allow_html=True)
        ir_display = ir_df[["Incident","Facility_Alias","Facility","Service_Date","IR_Type","IR_Category","Status_Label","Result","Voided","Bill_As_Is","Non_Billable"]].copy()
        ir_display["Service_Date"] = ir_display["Service_Date"].dt.strftime("%m/%d/%Y")
        ir_display["Status_Label"] = ir_display["Status_Label"].replace("Unknown", "Closed")
        st.dataframe(ir_display.rename(columns={
            "Facility_Alias":"Fac","IR_Type":"Billable","IR_Category":"Issue Category","Status_Label":"Status"
        }), use_container_width=True, height=240)


# ═══════════════════════════════════════════
# TAB 4 — ER DEEP DIVE
# ═══════════════════════════════════════════
with tab4:
    if er_count == 0:
        st.info("No ER incidents in selected period/facilities.")
    else:
        st.markdown('<div class="section-header">ER Incident Analysis</div>', unsafe_allow_html=True)

        ea1, ea2, ea3, ea4, ea5 = st.columns(5)
        with ea1:
            st.markdown(kpi("Total ER", f"{er_count:,}", f"{er_count/total_incidents*100:.1f}% of incidents", C["er"]), unsafe_allow_html=True)
        with ea2:
            er_bill = (er_df["ER_Type"] == "Billable").sum()
            st.markdown(kpi("Billable ER", f"{er_bill:,}", f"{er_bill/er_count*100:.1f}%", C["good"]), unsafe_allow_html=True)
        with ea3:
            er_nb = (er_df["ER_Type"] == "Non-Billable").sum()
            st.markdown(kpi("Non-Billable ER", f"{er_nb:,}", f"{er_nb/er_count*100:.1f}%", C["bad"]), unsafe_allow_html=True)
        with ea4:
            st.markdown(kpi("ER Open", f"{er_open:,}", f"{er_open/er_count*100:.1f}% open" if er_count else "—", C["bad"]), unsafe_allow_html=True)
        with ea5:
            er_closed = int((er_df["Status_Label"].replace("Unknown","Closed") == "Closed").sum())
            st.markdown(kpi("ER Closed", f"{er_closed:,}", f"{er_closed/er_count*100:.1f}% of ERs" if er_count else "—", C["er"]), unsafe_allow_html=True)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

        MCFG = {"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}}
        er_cats_filtered = inc_cats_df[inc_cats_df["Type"] == "ER"]

        # ── Row 1: Issue Category (all) + Issue Category (Open only) ──
        ec_r1a, ec_r1b = st.columns(2)
        with ec_r1a:
            er_cat_dist = er_cats_filtered.groupby("Issue_Category").size().reset_index(name="Count")
            er_cat_dist["Pct"] = (er_cat_dist["Count"] / er_cat_dist["Count"].sum() * 100).round(1)
            er_cat_dist = er_cat_dist.sort_values("Count", ascending=True)
            fig_er_icat = px.bar(er_cat_dist, x="Count", y="Issue_Category", orientation="h",
                                  color="Pct", color_continuous_scale=["#fef3c7","#d97706"],
                                  title="ER — Issue Category (All)",
                                  text=[f"{r.Count}  ({r.Pct:.1f}%)" for r in er_cat_dist.itertuples()])
            fig_er_icat.update_traces(textposition="outside")
            fig_er_icat.update_yaxes(categoryorder="total ascending")
            fig_er_icat.update_layout(**PLOTLY_TEMPLATE["layout"],
                                      height=max(260, len(er_cat_dist)*48),
                                      xaxis_title="Count", yaxis_title="",
                                      coloraxis_colorbar=dict(title="% Share", thickness=12, len=0.6))
            st.plotly_chart(fig_er_icat, use_container_width=True, config=MCFG)

        with ec_r1b:
            er_open_incidents = set(er_df[er_df["ER_Open"]]["Incident"])
            er_cats_open = inc_cats_df[inc_cats_df["Incident"].isin(er_open_incidents)]
            if len(er_cats_open):
                er_cat_open_dist = er_cats_open.groupby("Issue_Category").size().reset_index(name="Count")
                er_cat_open_dist["Pct"] = (er_cat_open_dist["Count"] / er_cat_open_dist["Count"].sum() * 100).round(1)
                er_cat_open_dist = er_cat_open_dist.sort_values("Count", ascending=True)
                fig_er_icat_open = px.bar(er_cat_open_dist, x="Count", y="Issue_Category", orientation="h",
                                           color="Pct", color_continuous_scale=["#fca5a5","#b91c1c"],
                                           title="ER — Issue Category (Open Only)",
                                           text=[f"{r.Count}  ({r.Pct:.1f}%)" for r in er_cat_open_dist.itertuples()])
                fig_er_icat_open.update_traces(textposition="outside")
                fig_er_icat_open.update_yaxes(categoryorder="total ascending")
                fig_er_icat_open.update_layout(**PLOTLY_TEMPLATE["layout"],
                                               height=max(260, len(er_cat_open_dist)*48),
                                               xaxis_title="Count", yaxis_title="",
                                               coloraxis_colorbar=dict(title="% Share", thickness=12, len=0.6))
                st.plotly_chart(fig_er_icat_open, use_container_width=True, config=MCFG)
            else:
                st.info("No open ER incidents in current filter.")

        # ── Row 2: Open vs Closed by Facility (full width) ──
        er_fac_open = er_df.copy()
        er_fac_open["Status_Label"] = er_fac_open["Status_Label"].replace("Unknown", "Closed")
        er_fac_open = er_fac_open.groupby(["Facility_Alias","Status_Label"]).size().reset_index(name="Count")
        fig_er_fac = px.bar(er_fac_open, x="Facility_Alias", y="Count", color="Status_Label",
                             color_discrete_map={"Open": C["bad"], "Closed": C["er"]},
                             title="ER Open vs Closed by Facility", barmode="stack", text_auto=True)
        fig_er_fac.update_layout(**PLOTLY_TEMPLATE["layout"], height=280, xaxis_title="", yaxis_title="Count")
        st.plotly_chart(fig_er_fac, use_container_width=True, config=MCFG)

        # ── Row 3: Monthly Volume with per-month avg + Day of Week trend ──
        ec_r3a, ec_r3b = st.columns(2)
        with ec_r3a:
            er_df["Month"]     = er_df["Service_Date"].dt.to_period("M").astype(str)
            er_monthly_vol = er_df.groupby("Month").size().reset_index(name="Count")
            total_er_vol = er_monthly_vol["Count"].sum()
            er_monthly_vol["Pct"] = (er_monthly_vol["Count"] / total_er_vol * 100).round(1)

            er_df["CalMonth"] = er_df["Service_Date"].dt.month
            er_cal_avg2 = er_df.groupby("CalMonth").size().reset_index(name="Total")
            n_years_er = max(er_df["Service_Date"].dt.year.nunique(), 1)
            er_cal_avg2["Avg"] = (er_cal_avg2["Total"] / n_years_er).round(1)
            month_to_calmonth_er = er_df.drop_duplicates("Month").set_index("Month")["CalMonth"].to_dict()
            calmonth_to_avg_er = er_cal_avg2.set_index("CalMonth")["Avg"].to_dict()
            er_monthly_vol["CalMonthAvg"] = er_monthly_vol["Month"].map(month_to_calmonth_er).map(calmonth_to_avg_er)

            fig_er_avg = go.Figure()
            fig_er_avg.add_trace(go.Bar(
                x=er_monthly_vol["Month"],
                y=er_monthly_vol["Count"],
                marker_color=C["er"],
                name="Monthly Count",
                text=[f"{r.Count}<br>{r.Pct:.1f}%" for r in er_monthly_vol.itertuples()],
                textposition="outside",
            ))
            fig_er_avg.add_trace(go.Scatter(
                x=er_monthly_vol["Month"],
                y=er_monthly_vol["CalMonthAvg"],
                mode="lines+markers",
                name="Month Avg",
                line=dict(color=C["bad"], dash="dash", width=2),
                marker=dict(size=6),
            ))
            fig_er_avg.update_layout(**PLOTLY_TEMPLATE["layout"], height=280,
                                      title="ER Monthly Volume & Per-Month Average",
                                      xaxis_title="", yaxis_title="Count",
                                      xaxis_tickangle=-30)
            st.plotly_chart(fig_er_avg, use_container_width=True, config=MCFG)

        with ec_r3b:
            dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
            er_df["DOW"] = er_df["Service_Date"].dt.day_name()
            er_dow = er_df.groupby("DOW").size().reset_index(name="Count")
            n_months_er = max(er_df["Service_Date"].dt.to_period("M").nunique(), 1)
            er_dow["Avg"] = (er_dow["Count"] / n_months_er).round(0).astype(int)
            er_dow["DOW"] = pd.Categorical(er_dow["DOW"], categories=dow_order, ordered=True)
            er_dow = er_dow.sort_values("DOW")
            fig_er_dow = go.Figure()
            fig_er_dow.add_trace(go.Bar(x=er_dow["DOW"], y=er_dow["Avg"],
                                         marker_color=[C["bad"] if v == er_dow["Avg"].max()
                                                       else C["er"] for v in er_dow["Avg"]],
                                         text=[str(v) for v in er_dow["Avg"]],
                                         textposition="outside", name="Avg/Week"))
            fig_er_dow.update_layout(**PLOTLY_TEMPLATE["layout"], height=260,
                                      title="ER Average by Day of Week",
                                      xaxis_title="", yaxis_title="Avg Incidents/Month")
            st.plotly_chart(fig_er_dow, use_container_width=True, config=MCFG)

        # ── Detail table ──
        st.markdown('<div class="section-header">ER Incident Detail</div>', unsafe_allow_html=True)
        er_display = er_df[["Incident","Facility_Alias","Facility","Service_Date","ER_Type","ER_Category","Status_Label","Result","Voided","Bill_As_Is","Non_Billable"]].copy()
        er_display["Service_Date"] = er_display["Service_Date"].dt.strftime("%m/%d/%Y")
        er_display["Status_Label"] = er_display["Status_Label"].replace("Unknown", "Closed")
        st.dataframe(er_display.rename(columns={
            "Facility_Alias":"Fac","ER_Type":"Billable","ER_Category":"Issue Category","Status_Label":"Status"
        }), use_container_width=True, height=240)


# ═══════════════════════════════════════════
# TAB 5 — ANALYTICS & ALERTS
# ═══════════════════════════════════════════
with tab5:

    MCFG5 = {"displayModeBar": "hover", "modeBarButtonsToRemove": ["select2d","lasso2d","autoScale2d","hoverClosestCartesian","hoverCompareCartesian","toggleSpikelines"], "toImageButtonOptions": {"format": "png", "filename": "chart"}}

    # ── 1. TREND ALERTS — 14d vs prior 14d ──────────────────────────────────
    st.markdown('<div class="section-header">🚨 Trend Alerts — Last 14 Days vs Prior 14 Days</div>', unsafe_allow_html=True)

    ref_end   = inc_df["Service_Date"].max()
    cur_start = ref_end - timedelta(days=14)
    prv_start = cur_start - timedelta(days=14)

    def period_irer_rate(df_sub, start, end):
        mask = (df_sub["Service_Date"] >= start) & (df_sub["Service_Date"] < end)
        sub = df_sub[mask]
        if len(sub) == 0:
            return pd.Series(dtype=float)
        return sub.groupby("Facility_Alias").apply(
            lambda x: round((x["Type"].isin(["IR","ER"]).sum() / len(x)) * 100, 1)
        )

    cur_rates = period_irer_rate(inc_df, cur_start, ref_end)
    prv_rates = period_irer_rate(inc_df_all, prv_start, cur_start)

    alert_df = pd.DataFrame({"Current_14d": cur_rates, "Prior_14d": prv_rates}).reset_index()
    alert_df.columns = ["Facility", "Current_14d_%", "Prior_14d_%"]
    alert_df = alert_df.dropna()
    alert_df["Change"] = (alert_df["Current_14d_%"] - alert_df["Prior_14d_%"]).round(1)
    alert_df["Trend"] = alert_df["Change"].apply(
        lambda c: "🔴 Worsening" if c > 5 else ("🟢 Improving" if c < -5 else "🟡 Stable")
    )
    alert_df = alert_df.sort_values("Change", ascending=False)

    al1, al2 = st.columns([1.4, 1])
    with al1:
        fig_alert = go.Figure()
        fig_alert.add_trace(go.Bar(name="Prior 14d", x=alert_df["Facility"], y=alert_df["Prior_14d_%"],
                                    marker_color="#cbd5e1", text=[f"{v:.1f}%" for v in alert_df["Prior_14d_%"]],
                                    textposition="outside"))
        fig_alert.add_trace(go.Bar(name="Current 14d", x=alert_df["Facility"], y=alert_df["Current_14d_%"],
                                    marker_color=[C["bad"] if c > 5 else C["good"] if c < -5 else C["neutral"]
                                                  for c in alert_df["Change"]],
                                    text=[f"{v:.1f}%" for v in alert_df["Current_14d_%"]],
                                    textposition="outside"))
        fig_alert.update_layout(**PLOTLY_TEMPLATE["layout"], height=300, barmode="group",
                                 title="IR+ER Rate: Prior 14d vs Current 14d",
                                 xaxis_title="", yaxis_title="% IR+ER")
        st.plotly_chart(fig_alert, use_container_width=True, config=MCFG5)

    with al2:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        for _, row in alert_df.iterrows():
            color  = "#fef2f2" if "Worsening" in row["Trend"] else ("#f0fdf4" if "Improving" in row["Trend"] else "#fefce8")
            border = C["bad"] if "Worsening" in row["Trend"] else (C["good"] if "Improving" in row["Trend"] else C["er"])
            st.markdown(f"""
            <div style="background:{color};border-left:4px solid {border};border-radius:8px;
                        padding:10px 14px;margin-bottom:8px;">
                <b style="font-size:13px">{row['Facility']}</b>
                <span style="float:right;font-size:12px">{row['Trend']}</span><br>
                <span style="font-size:12px;color:#64748b">
                    {row['Prior_14d_%']:.1f}% → {row['Current_14d_%']:.1f}%
                    &nbsp;|&nbsp; Δ {row['Change']:+.1f}pp
                </span>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── 2. DOW STD DEV ALERTS — facilities with high day-of-week variance ────
    st.markdown('<div class="section-header">📅 Day-of-Week Volatility Alerts — Facilities with Std Dev > 2</div>', unsafe_allow_html=True)

    dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    irer_all = inc_df[inc_df["Type"].isin(["IR","ER"])].copy()
    irer_all["DOW"] = irer_all["Service_Date"].dt.day_name()

    # Per facility: count incidents per DOW, compute std dev across the 7 days
    dow_fac_counts = irer_all.groupby(["Facility_Alias","DOW"]).size().reset_index(name="Count")
    # Fill missing DOW with 0 so std dev is accurate
    from itertools import product as _product
    all_facs = irer_all["Facility_Alias"].unique()
    full_idx = pd.DataFrame(list(_product(all_facs, dow_order)), columns=["Facility_Alias","DOW"])
    dow_fac_counts = full_idx.merge(dow_fac_counts, on=["Facility_Alias","DOW"], how="left").fillna(0)
    dow_fac_counts["Count"] = dow_fac_counts["Count"].astype(int)

    dow_std = dow_fac_counts.groupby("Facility_Alias")["Count"].std().round(2).reset_index()
    dow_std.columns = ["Facility", "DOW_StdDev"]
    dow_std["Flagged"] = dow_std["DOW_StdDev"] > 2
    dow_std = dow_std.sort_values("DOW_StdDev", ascending=False)

    dv1, dv2 = st.columns([1.4, 1])
    with dv1:
        fig_dow_std = go.Figure(go.Bar(
            x=dow_std["Facility"],
            y=dow_std["DOW_StdDev"],
            marker_color=[C["bad"] if f else C["good"] for f in dow_std["Flagged"]],
            text=[f"{v:.1f}" for v in dow_std["DOW_StdDev"]],
            textposition="outside",
        ))
        fig_dow_std.add_hline(y=2, line_dash="dash", line_color=C["bad"],
                               annotation_text="Threshold: 2",
                               annotation_position="top right")
        fig_dow_std.update_layout(**PLOTLY_TEMPLATE["layout"], height=300,
                                   title="IR+ER Day-of-Week Std Dev by Facility",
                                   xaxis_title="", yaxis_title="Std Dev")
        st.plotly_chart(fig_dow_std, use_container_width=True, config=MCFG5)

    with dv2:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        flagged_facs = dow_std[dow_std["Flagged"]]
        if len(flagged_facs) == 0:
            st.success("✅ No facilities exceed the DOW std dev threshold of 2.")
        else:
            for _, row in flagged_facs.iterrows():
                # Get the peak DOW for this facility
                fac_dow = dow_fac_counts[dow_fac_counts["Facility_Alias"] == row["Facility"]]
                peak_day = fac_dow.loc[fac_dow["Count"].idxmax(), "DOW"]
                peak_cnt = fac_dow["Count"].max()
                st.markdown(f"""
                <div style="background:#fef2f2;border-left:4px solid {C['bad']};border-radius:8px;
                            padding:10px 14px;margin-bottom:8px;">
                    <b style="font-size:13px">{row['Facility']}</b>
                    <span style="float:right;font-size:12px">🔴 High Volatility</span><br>
                    <span style="font-size:12px;color:#64748b">
                        Std Dev: <b>{row['DOW_StdDev']:.1f}</b>
                        &nbsp;|&nbsp; Peak: <b>{peak_day}</b> ({int(peak_cnt)} incidents)
                    </span>
                </div>""", unsafe_allow_html=True)

        # Show all facilities below threshold as stable
        stable_facs = dow_std[~dow_std["Flagged"]]
        for _, row in stable_facs.iterrows():
            st.markdown(f"""
            <div style="background:#f0fdf4;border-left:4px solid {C['good']};border-radius:8px;
                        padding:8px 14px;margin-bottom:6px;">
                <b style="font-size:13px">{row['Facility']}</b>
                <span style="float:right;font-size:12px">🟢 Stable</span><br>
                <span style="font-size:12px;color:#64748b">Std Dev: {row['DOW_StdDev']:.1f}</span>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── 3. AGING ANALYSIS — Open IR and ER only ──────────────────────────────
    st.markdown('<div class="section-header">⏱ Aging Analysis — Open IR & ER (Days Since Service Date)</div>', unsafe_allow_html=True)

    # Filter to Open IR and ER only
    open_irer = inc_df[
        ((inc_df["Type"] == "IR") & (inc_df["IR_Open"])) |
        ((inc_df["Type"] == "ER") & (inc_df["ER_Open"]))
    ].copy()

    if len(open_irer) == 0:
        st.info("No open IR or ER incidents in the current filter. Showing all IR/ER for aging reference.")
        open_irer = inc_df[inc_df["Type"].isin(["IR","ER"])].copy()

    ag1, ag2, ag3 = st.columns(3)

    with ag1:
        age_type = open_irer.groupby(["Age_Bucket","Type"]).size().reset_index(name="Count")
        fig_age = px.bar(age_type, x="Age_Bucket", y="Count", color="Type",
                          color_discrete_map={"IR": C["ir"], "ER": C["er"]},
                          title="Open IR/ER — Aging Buckets", barmode="group",
                          category_orders={"Age_Bucket": ["0-30d","31-60d","61-90d","91-180d","180d+"]})
        fig_age.update_layout(**PLOTLY_TEMPLATE["layout"], height=280, xaxis_title="Age", yaxis_title="Count")
        st.plotly_chart(fig_age, use_container_width=True, config=MCFG5)

    with ag2:
        avg_age = open_irer.groupby("Facility_Alias")["Age_Days"].mean().round(1).reset_index()
        avg_age.columns = ["Facility", "Avg_Age_Days"]
        avg_age = avg_age.sort_values("Avg_Age_Days", ascending=True)
        fig_avg_age = go.Figure(go.Bar(
            x=avg_age["Avg_Age_Days"], y=avg_age["Facility"],
            orientation="h",
            marker_color=[C["bad"] if v > 120 else C["er"] if v > 60 else C["good"] for v in avg_age["Avg_Age_Days"]],
            text=[f"{v:.0f}d" for v in avg_age["Avg_Age_Days"]],
            textposition="outside",
        ))
        fig_avg_age.update_layout(**PLOTLY_TEMPLATE["layout"], height=280,
                                   title="Avg Age of Open IR/ER by Facility",
                                   xaxis_title="Days", yaxis_title="")
        st.plotly_chart(fig_avg_age, use_container_width=True, config=MCFG5)

    with ag3:
        old_inc = open_irer[open_irer["Age_Days"] > 180]
        old_fac = old_inc.groupby("Facility_Alias").size().reset_index(name="Count")
        fig_old = px.bar(old_fac, x="Facility_Alias", y="Count",
                          color_discrete_sequence=[C["bad"]],
                          title="Open IR/ER > 180 Days Old",
                          text="Count")
        fig_old.update_layout(**PLOTLY_TEMPLATE["layout"], height=280, xaxis_title="", yaxis_title="Count")
        st.plotly_chart(fig_old, use_container_width=True, config=MCFG5)

    # ── 4. CHARGE IMPACT — Open IR and ER only ───────────────────────────────
    st.markdown('<div class="section-header">💰 Charge Impact — Open IR & ER $ At Risk</div>', unsafe_allow_html=True)

    open_irer_chg = open_irer.copy()

    ch1, ch2, ch3 = st.columns(3)

    with ch1:
        chg_fac = open_irer_chg.groupby("Facility_Alias")["Total_Charge"].sum().reset_index()
        chg_fac.columns = ["Facility", "Total_Charge"]
        chg_fac = chg_fac.sort_values("Total_Charge", ascending=True)
        fig_chg = go.Figure(go.Bar(
            x=chg_fac["Total_Charge"], y=chg_fac["Facility"],
            orientation="h",
            marker_color=C["ir"],
            text=[f"${v:,.0f}" for v in chg_fac["Total_Charge"]],
            textposition="outside",
        ))
        fig_chg.update_layout(**PLOTLY_TEMPLATE["layout"], height=280,
                               title="Open IR/ER — Charge at Risk by Facility",
                               xaxis_title="Total Charge ($)", yaxis_title="")
        st.plotly_chart(fig_chg, use_container_width=True, config=MCFG5)

    with ch2:
        chg_type = open_irer_chg.groupby("Type")["Total_Charge"].sum().reset_index()
        fig_chg_type = px.pie(chg_type, values="Total_Charge", names="Type",
                               hole=0.55, title="Open Charge Split: IR vs ER",
                               color="Type",
                               color_discrete_map={"IR": C["ir"], "ER": C["er"]})
        fig_chg_type.update_traces(textinfo="percent+label+value",
                                    texttemplate="%{label}<br>%{percent:.1%}<br>$%{value:,.0f}")
        fig_chg_type.update_layout(**PLOTLY_TEMPLATE["layout"], height=280)
        st.plotly_chart(fig_chg_type, use_container_width=True, config=MCFG5)

    with ch3:
        open_inc_ids = set(open_irer_chg["Incident"])
        open_cats = inc_cats_df[inc_cats_df["Incident"].isin(open_inc_ids)]
        open_cats_chg = open_cats.merge(
            open_irer_chg[["Incident","Total_Charge"]].drop_duplicates(), on="Incident", how="left"
        )
        chg_cat = open_cats_chg.groupby("Issue_Category")["Total_Charge"].sum().reset_index()
        chg_cat = chg_cat.sort_values("Total_Charge", ascending=False).head(8)
        fig_chg_cat = px.bar(chg_cat, x="Total_Charge", y="Issue_Category", orientation="h",
                              color="Total_Charge",
                              color_continuous_scale=["#bfdbfe","#1e40af"],
                              title="Open IR/ER — Charge by Issue Category",
                              text=[f"${v:,.0f}" for v in chg_cat["Total_Charge"]])
        fig_chg_cat.update_layout(**PLOTLY_TEMPLATE["layout"], height=280,
                                   coloraxis_showscale=False, xaxis_title="$", yaxis_title="")
        st.plotly_chart(fig_chg_cat, use_container_width=True, config=MCFG5)

    # ── 5. DATA EXPORT ──────────────────────────────────────────────────────
    st.markdown('<div class="section-header">📥 Export Filtered Data</div>', unsafe_allow_html=True)

    exp1, exp2, exp3 = st.columns(3)

    def to_csv(df_export):
        return df_export.to_csv(index=False).encode("utf-8")

    with exp1:
        export_cols = ["Incident","Facility_Alias","Facility","Service_Date","Type",
                       "IR_Category","ER_Category","IR_Type","ER_Type",
                       "Status_Label","Total_Charge","Age_Days","Age_Bucket",
                       "Result","Voided","Bill_As_Is","Non_Billable","Provider_Name"]
        export_df = inc_df[[c for c in export_cols if c in inc_df.columns]].copy()
        export_df["Service_Date"] = export_df["Service_Date"].dt.strftime("%m/%d/%Y")
        st.download_button(label="⬇ Download Incident Summary (CSV)", data=to_csv(export_df),
                           file_name=f"IRER_Incidents_{period.replace(' ','_')}.csv",
                           mime="text/csv", use_container_width=True)

    with exp2:
        st.download_button(label="⬇ Download IR Detail (CSV)",
                           data=to_csv(ir_df[[c for c in export_cols if c in ir_df.columns]]),
                           file_name=f"IR_Detail_{period.replace(' ','_')}.csv",
                           mime="text/csv", use_container_width=True)

    with exp3:
        st.download_button(label="⬇ Download ER Detail (CSV)",
                           data=to_csv(er_df[[c for c in export_cols if c in er_df.columns]]),
                           file_name=f"ER_Detail_{period.replace(' ','_')}.csv",
                           mime="text/csv", use_container_width=True)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    st.dataframe(
        alert_df.rename(columns={
            "Facility":"Facility","Prior_14d_%":"Prior 14d %",
            "Current_14d_%":"Current 14d %","Change":"Δ pp","Trend":"Trend"
        }),
        use_container_width=True, height=220
    )