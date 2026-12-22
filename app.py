"""
IFMIS & Budgetary Control - Lake Region Economic Bloc (LREB) Counties
Streamlit dashboard built on IFMIS_LREB_Quarterly_Data.xlsx (official data) and
IFMIS_Survey_Data.xlsx (staff survey)

Run locally:   streamlit run app.py
"""
import io
import pathlib
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="IFMIS & Budgetary Control - LREB Counties",
    page_icon="📊",
    layout="wide",
)

DATA_FILE = pathlib.Path(__file__).parent / "IFMIS_LREB_Quarterly_Data.xlsx"
MASTER_SHEET = "3.1 Master"
RELIABILITY_SHEET = "3.3 Reliability"

RENAME = {
    "Financial Year": "FY",
    "Period (Annual/Q1/H1/9M)": "Period",
    "Original Approved Budget (KSh m)": "Budget",
    "Revised Budget (KSh m)": "RevisedBudget",
    "Actual Expenditure (KSh m)": "Actual",
    "Budget Execution Rate (%)": "Execution",
    "Budget Revisions (No.)": "Revisions",
    "Recurrent Absorption (%)": "Recurrent",
    "Development Absorption (%)": "Development",
    "Exchequer Releases (KSh m)": "Exchequer",
    "Pending Bills (KSh m)": "PendingBills",
    "OAG Audit Opinion": "AuditOpinion",
}
NUMERIC = ["Budget", "RevisedBudget", "Actual", "Execution", "Revisions",
           "Recurrent", "Development", "Exchequer", "PendingBills"]
OPINION_ORDER = ["Unqualified", "Qualified", "Adverse", "Disclaimer"]
OPINION_COLOURS = {"Unqualified": "#2e7d32", "Qualified": "#f9a825",
                   "Adverse": "#e65100", "Disclaimer": "#b71c1c"}

# ---- Survey workbook (IFMIS_Survey_Data.xlsx) -------------------
SURVEY_FILE = pathlib.Path(__file__).parent / "IFMIS_Survey_Data.xlsx"
SURVEY_SHEET = "Survey_Responses"
CODEBOOK_SHEET = "Codebook"

SURVEY_RENAME = {
    "Resp_ID": "RespID", "Role": "Role",
    "Modules_used (0-5)": "Modules", "Share_through_IFMIS (1-4)": "Share",
    "Ctrl_Q1 (1-5)": "CtrlQ1", "Ctrl_Q2 (1-5)": "CtrlQ2", "Ctrl_Q3 (1-5)": "CtrlQ3",
    "Pay_outside (1-4)": "PayOutside", "Days_to_pay (1-4)": "DaysToPay",
    "Outage_freq (1-4)": "OutageFreq", "Outage_effect (1-5)": "OutageEffect",
    "Data_status": "DataStatus",
}
# Allowed range of each coded answer. Anything outside is ignored (and counted).
SURVEY_RANGES = {"Modules": (0, 5), "Share": (1, 4), "CtrlQ1": (1, 5), "CtrlQ2": (1, 5),
                 "CtrlQ3": (1, 5), "PayOutside": (1, 4), "DaysToPay": (1, 4),
                 "OutageFreq": (1, 4), "OutageEffect": (1, 5)}
QUESTION_COLS = list(SURVEY_RANGES)

# County-level survey measures (averages of respondents' answers)
SCORE_VARS = {
    "UseScore": "IFMIS use score (0-100)",
    "ControlScore": "Perceived budget control (1-5)",
    "PayOutside": "Payments outside IFMIS (1-4)",
    "DaysToPay": "Days to pay (1-4)",
    "OutageFreq": "Outage frequency (1-4)",
    "OutageEffect": "Outage delay (1-5)",
}
# Official outcomes the survey measures are compared with
OUTCOME_VARS = {"Execution": "Budget execution (%)",
                "Development": "Development absorption (%)",
                "PendingBillsPct": "Pending bills (% of budget)"}

AGREE = {1: "1 Strongly disagree", 2: "2 Disagree", 3: "3 Neutral", 4: "4 Agree",
         5: "5 Strongly agree"}
ANSWER_LABELS = {
    "Modules": ("IFMIS modules used", {i: str(i) for i in range(6)}),
    "Share": ("Share of transactions processed through IFMIS",
              {1: "Under 25%", 2: "25-50%", 3: "50-75%", 4: "Over 75%"}),
    "CtrlQ1": ("IFMIS helps track spending against the approved budget", AGREE),
    "CtrlQ2": ("IFMIS helps prevent overspending", AGREE),
    "CtrlQ3": ("IFMIS improves quality and timeliness of budget reports", AGREE),
    "PayOutside": ("Share of payments made outside IFMIS",
                   {1: "Under 5%", 2: "5-15%", 3: "15-30%", 4: "Over 30%"}),
    "DaysToPay": ("Days from payment requisition to payment",
                  {1: "1-7 days", 2: "8-14 days", 3: "15-30 days", 4: "Over 30 days"}),
    "OutageFreq": ("How often IFMIS is unavailable",
                   {1: "Rarely/never", 2: "Monthly", 3: "Weekly", 4: "Daily"}),
    "OutageEffect": ("How much outages delay work",
                     {1: "1 Not at all", 2: "2", 3: "3", 4: "4", 5: "5 Severely"}),
}

# (id, objective, hypothesis text, survey measure, outcome, expected sign)
HYPOTHESES = [
    ("H1a", "Objective 1", "Higher IFMIS use score -> higher budget execution",
     "UseScore", "Execution", +1),
    ("H1b", "Objective 1", "Higher perceived control -> higher development absorption",
     "ControlScore", "Development", +1),
    ("H2a", "Objective 2", "More payments outside IFMIS -> higher pending bills",
     "PayOutside", "PendingBillsPct", +1),
    ("H2b", "Objective 2", "Longer payment time -> higher pending bills",
     "DaysToPay", "PendingBillsPct", +1),
    ("H3a", "Objective 3", "More frequent outages -> lower budget execution",
     "OutageFreq", "Execution", -1),
    ("H3b", "Objective 3", "More frequent outages -> higher pending bills",
     "OutageFreq", "PendingBillsPct", +1),
]
# Approximate two-sided 5% critical values of Spearman's rho (same table as the
# workbook's Tests sheet). n = number of counties with both values.
CRITICAL_RHO = {5: 1.0, 6: 0.886, 7: 0.786, 8: 0.738, 9: 0.683,
                10: 0.648, 11: 0.623, 12: 0.591, 13: 0.566, 14: 0.545}
MIN_COUNTIES_TO_TEST = 8

# ---- Findings tab: evidence rules ------------------------------------------
# Verdicts compare each county's portal (official) data with cut-offs the user can
# change on the tab. Defaults are working assumptions, not official standards.
DEFAULT_CUTOFFS = {"exec": 80, "dev": 60, "rev": 1.5, "pb": 10, "avail": 95, "chal": 50}
# Audit-issue wording that points to the payment process
PAYMENT_PATTERN = r"payment|outside ifmis|voided|internet banking|cheque|pending bills"
GAP_COLUMNS = {  # master-sheet columns that would measure Objectives 2 and 3 directly
    "Payment Compliance (%)": "Objective 2: payment compliance",
    "IFMIS Downtime (Hrs)": "Objective 3: IFMIS downtime",
    "IFMIS Outages (No.)": "Objective 3: number of outages",
    "System Availability (%)": "Objective 3: system availability",
}
VERDICT_COLOURS = {"✅ Supported": "#2e7d32", "🟡 Mixed": "#f9a825",
                   "❌ Not supported": "#b71c1c", "➖ No data": "#9e9e9e"}


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading workbook...")
def load_data(file_bytes: bytes):
    buf = io.BytesIO(file_bytes)
    master = pd.read_excel(buf, sheet_name=MASTER_SHEET)
    buf.seek(0)
    rel = pd.read_excel(buf, sheet_name=RELIABILITY_SHEET)

    m = master.rename(columns=RENAME)
    m = m[m["Period"] == "Annual"].copy()
    for c in NUMERIC:
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m["AuditOpinion"] = m["AuditOpinion"].where(
        m["AuditOpinion"].isin(OPINION_ORDER), np.nan
    )
    m["PendingBillsPct"] = m["PendingBills"] / m["Budget"] * 100
    m["ExchequerPct"] = m["Exchequer"] / m["RevisedBudget"] * 100

    r = rel.rename(columns={
        "County / System Coverage": "County",
        "Financial Year": "FY",
        "Doc_Mention of IFMIS Challenge (Y/N)": "Mention",
        "Issue Type": "IssueType",
        "Documented Effect on Budget Processing": "Effect",
    })
    r["IFMISFlag"] = (
        r["Mention"].astype(str).str.upper().str[0]
        .map({"Y": "Issue documented", "N": "No issue documented"})
        .fillna("Not assessed")
    )
    m = m.merge(r[["County", "FY", "IFMISFlag", "IssueType", "Effect"]],
                on=["County", "FY"], how="left")
    m["IFMISFlag"] = m["IFMISFlag"].fillna("Not assessed")
    return m, r


def get_file_bytes():
    if DATA_FILE.exists():
        return DATA_FILE.read_bytes()
    st.sidebar.warning("Workbook not found next to app.py. Upload it below.")
    up = st.sidebar.file_uploader("Upload IFMIS_LREB_Quarterly_Data.xlsx", type="xlsx")
    return up.getvalue() if up else None


@st.cache_data(show_spinner="Loading survey workbook...")
def load_survey(file_bytes: bytes):
    """Read Survey_Responses (+ Codebook). Scores are recalculated here, so the
    app does not depend on Excel having saved the formula results."""
    raw = pd.read_excel(io.BytesIO(file_bytes), sheet_name=SURVEY_SHEET, header=None)
    hits = raw.index[raw.iloc[:, 0].astype(str).str.strip() == "Resp_ID"]
    if len(hits) == 0:
        raise ValueError("No 'Resp_ID' header row found in the Survey_Responses sheet.")
    h = hits[0]
    s = raw.iloc[h + 1:].copy()
    s.columns = [str(c).strip() for c in raw.iloc[h]]
    s = s.rename(columns=SURVEY_RENAME)

    s = s[s["County"].notna() & (s["County"].astype(str).str.strip() != "")].copy()
    s["County"] = s["County"].astype(str).str.strip()
    for col in ["RespID", "Role", "DataStatus"]:
        if col not in s:
            s[col] = ""
        s[col] = s[col].fillna("").astype(str).str.strip()

    out_of_range = 0
    for col, (lo, hi) in SURVEY_RANGES.items():
        if col not in s:
            s[col] = np.nan
        s[col] = pd.to_numeric(s[col], errors="coerce")
        bad = s[col].notna() & ~s[col].between(lo, hi)
        out_of_range += int(bad.sum())
        s.loc[bad, col] = np.nan

    # Use score: average of modules/5 and (share-1)/3, scaled 0-100 (both needed)
    use = ((s["Modules"] / 5 + (s["Share"] - 1) / 3) / 2 * 100).round(1)
    s["UseScore"] = use.where(s["Modules"].notna() & s["Share"].notna())
    # Control score: mean of the three agreement items (at least 2 answered)
    ctrl = s[["CtrlQ1", "CtrlQ2", "CtrlQ3"]]
    s["ControlScore"] = ctrl.mean(axis=1).where(ctrl.notna().sum(axis=1) >= 2).round(2)

    try:
        codebook = pd.read_excel(io.BytesIO(file_bytes), sheet_name=CODEBOOK_SHEET)
    except Exception:
        codebook = None
    return s.reset_index(drop=True), codebook, out_of_range


def rank_test(pairs, x, y, expected):
    """Spearman test across counties, same decision rules as the workbook's
    Tests sheet. Returns (n, rho, critical, p, result)."""
    d = pairs[[x, y]].dropna()
    n = len(d)
    rho = p = np.nan
    if n >= 3 and d[x].nunique() > 1 and d[y].nunique() > 1:
        from scipy.stats import spearmanr
        rho, p = spearmanr(d[x], d[y])
    crit = CRITICAL_RHO.get(n, np.nan)
    if n < MIN_COUNTIES_TO_TEST:
        result = "Too few counties: describe only"
    elif np.isnan(rho):
        result = "Cannot compute"
    else:
        significant = abs(rho) >= crit if not np.isnan(crit) else p < 0.05
        if not significant:
            result = "Not supported (no evidence of link)"
        elif rho * expected > 0:
            result = "Supported"
        else:
            result = "Significant, but opposite direction"
    return n, rho, crit, p, result


def spearman(df, a, b):
    d = df[[a, b]].dropna()
    if len(d) < 8:
        return None
    from scipy.stats import spearmanr
    rho, p = spearmanr(d[a], d[b])
    return rho, p, len(d)


def add_fit(fig, df, x, y):
    d = df[[x, y]].dropna()
    if len(d) < 3:
        return fig
    k, b = np.polyfit(d[x], d[y], 1)
    xs = np.linspace(d[x].min(), d[x].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=k * xs + b, mode="lines",
                             name="Trend line", line=dict(color="black", dash="dash")))
    return fig


def corr_note(df, a, b, label_a, label_b):
    res = spearman(df, a, b)
    if res is None:
        st.caption("Too few data points for a correlation.")
        return
    rho, p, n = res
    strength = "weak" if abs(rho) < 0.3 else "moderate" if abs(rho) < 0.6 else "strong"
    sig = "statistically significant" if p < 0.05 else "not statistically significant"
    st.caption(
        f"Spearman correlation between {label_a} and {label_b}: "
        f"ρ = {rho:.2f} ({strength}, {sig}, p = {p:.3f}, n = {n}). "
        "This shows association, not cause."
    )


# --------------------------------------------------------------------------
# Load + filters
# --------------------------------------------------------------------------
st.title("IFMIS and Budgetary Control in LREB Counties")
st.caption("Secondary data: Controller of Budget, Office of the Auditor-General and county reports. "
           "All amounts in KSh millions.")

file_bytes = get_file_bytes()
if file_bytes is None:
    st.stop()

data, rel_raw = load_data(file_bytes)

all_counties = sorted(data["County"].unique())
all_years = sorted(data["FY"].unique())

st.sidebar.header("Filters")
counties = st.sidebar.multiselect("Counties", all_counties, default=all_counties)
y0, y1 = st.sidebar.select_slider("Financial years", options=all_years,
                                  value=(all_years[1], all_years[-1]))
st.sidebar.caption("2014/15 only has pending bills, so it starts from 2015/16 by default.")

st.sidebar.header("Survey data")
survey_up = st.sidebar.file_uploader("Replace survey workbook (optional)", type="xlsx",
                                     key="survey_upload")
if survey_up is not None:
    survey_bytes = survey_up.getvalue()
elif SURVEY_FILE.exists():
    survey_bytes = SURVEY_FILE.read_bytes()
else:
    survey_bytes = None

survey = survey_codebook = None
survey_issues = 0
if survey_bytes is not None:
    try:
        survey, survey_codebook, survey_issues = load_survey(survey_bytes)
    except Exception as e:  # keep the rest of the dashboard working
        st.sidebar.error(f"Could not read the survey workbook: {e}")
is_sample = survey is not None and (survey["DataStatus"].str.upper() == "SAMPLE").any()
if is_sample:
    st.sidebar.warning("Survey answers are SAMPLE (dummy) data.")

df = data[(data["County"].isin(counties)) & (data["FY"] >= y0) & (data["FY"] <= y1)]
if df.empty:
    st.warning("No data for this selection.")
    st.stop()

tab_over, tab_find, tab1, tab2, tab3, tab_survey, tab_dq, tab_data = st.tabs([
    "Overview",
    "Findings: do the objectives hold?",
    "Obj 1: IFMIS & budget",
    "Obj 2: IFMIS & payments",
    "Obj 3: IFMIS & reliability",
    "Survey (sample data)" if is_sample else "Survey",
    "Data coverage",
    "Data table",
])

# --------------------------------------------------------------------------
# Overview
# --------------------------------------------------------------------------
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg budget execution", f"{df['Execution'].mean():.1f}%")
    c2.metric("Avg recurrent absorption", f"{df['Recurrent'].mean():.1f}%")
    c3.metric("Avg development absorption", f"{df['Development'].mean():.1f}%")
    last = df[df["FY"] == y1]
    c4.metric(f"Pending bills {y1}", f"KSh {last['PendingBills'].sum() / 1000:,.1f}bn")

    yearly = df.groupby("FY")[["Execution", "Recurrent", "Development"]].mean().reset_index()
    fig = px.line(yearly.melt("FY", var_name="Measure", value_name="Percent"),
                  x="FY", y="Percent", color="Measure", markers=True,
                  title="Average absorption rates by year")
    fig.update_layout(yaxis_title="%", xaxis_title="Financial year")
    st.plotly_chart(fig, width="stretch")
    st.info(
        "Reading guide: recurrent spending is steady (about 89-94%), development spending is the "
        "weak spot. These data show budget control outcomes. They do not measure IFMIS use directly, "
        "so findings describe association only."
    )

# --------------------------------------------------------------------------
# Objective 1
# --------------------------------------------------------------------------
with tab1:
    st.subheader("Objective 1: IFMIS supporting budget")
    left, right = st.columns(2)

    with left:
        by_c = (df.groupby("County")[["Execution", "Development"]].mean()
                .sort_values("Development").reset_index())
        fig = px.bar(by_c.melt("County", var_name="Measure", value_name="Percent"),
                     x="Percent", y="County", color="Measure", barmode="group",
                     orientation="h", title="Average execution & development absorption by county")
        st.plotly_chart(fig, width="stretch")

    with right:
        ao = df.dropna(subset=["AuditOpinion"])
        if ao.empty:
            st.caption("No audit opinions in this selection.")
        else:
            cnt = ao.groupby(["FY", "AuditOpinion"]).size().reset_index(name="Counties")
            fig = px.bar(cnt, x="FY", y="Counties", color="AuditOpinion",
                         category_orders={"AuditOpinion": OPINION_ORDER},
                         color_discrete_map=OPINION_COLOURS,
                         title="OAG audit opinions by year")
            st.plotly_chart(fig, width="stretch")

    heat = df.pivot_table(index="County", columns="FY", values="Development")
    if not heat.empty:
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="RdYlGn",
                        labels=dict(color="Dev. absorption %"),
                        title="Development absorption (%) by county and year")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Cash releases and spending**")
    sc = df.dropna(subset=["ExchequerPct", "Development"])
    if len(sc) >= 3:
        fig = px.scatter(sc, x="ExchequerPct", y="Development", color="County",
                         hover_data=["FY"],
                         labels={"ExchequerPct": "Exchequer releases as % of revised budget",
                                 "Development": "Development absorption (%)"})
        add_fit(fig, sc, "ExchequerPct", "Development")
        st.plotly_chart(fig, width="stretch")
        corr_note(sc, "ExchequerPct", "Development", "exchequer releases", "development absorption")
        st.caption("Exchequer data is only available for some county-years. Cash release timing is a "
                   "competing explanation for weak development spending.")

# --------------------------------------------------------------------------
# Objective 2
# --------------------------------------------------------------------------
with tab2:
    st.subheader("Objective 2: IFMIS supporting payment")
    st.caption("Pending bills are the only payment measure available for every county and year. "
               "Payment-level fields (payments within allocation, compliance) are empty.")

    left, right = st.columns(2)
    with left:
        pb_year = (data[(data["County"].isin(counties)) & (data["FY"] <= y1) & (data["FY"] >= all_years[0])]
                   .groupby("FY")["PendingBills"].sum().reset_index())
        pb_year["KSh bn"] = pb_year["PendingBills"] / 1000
        fig = px.bar(pb_year, x="FY", y="KSh bn", title="Total pending bills by year (KSh bn)")
        st.plotly_chart(fig, width="stretch")
        st.caption("Totals depend on which counties have data each year.")

    with right:
        pbr = df.groupby("FY")["PendingBillsPct"].mean().reset_index()
        fig = px.line(pbr, x="FY", y="PendingBillsPct", markers=True,
                      title="Average pending bills as % of approved budget")
        fig.update_layout(yaxis_title="%")
        st.plotly_chart(fig, width="stretch")

    by_c = df.groupby("County")["PendingBillsPct"].mean().sort_values().reset_index()
    fig = px.bar(by_c, x="PendingBillsPct", y="County", orientation="h",
                 title="Average pending bills as % of approved budget, by county")
    fig.update_layout(xaxis_title="%")
    st.plotly_chart(fig, width="stretch")

    st.markdown("**Do higher pending bills go with weaker spending?**")
    choice = st.radio("Compare pending bills with:", ["Development", "Execution"], horizontal=True)
    sc = df.dropna(subset=["PendingBillsPct", choice])
    if len(sc) >= 3:
        fig = px.scatter(sc, x="PendingBillsPct", y=choice, color="County", hover_data=["FY"],
                         labels={"PendingBillsPct": "Pending bills (% of budget)",
                                 choice: f"{choice} (%)"})
        add_fit(fig, sc, "PendingBillsPct", choice)
        st.plotly_chart(fig, width="stretch")
        corr_note(sc, "PendingBillsPct", choice, "pending bills ratio", choice.lower())

# --------------------------------------------------------------------------
# Objective 3
# --------------------------------------------------------------------------
with tab3:
    st.subheader("Objective 3: IFMIS and system reliability")
    st.warning(
        "Downtime, outages and availability are not published for counties, so they cannot be "
        "charted. This tab uses IFMIS issues documented in Auditor-General reports, which exist for "
        "only some years."
    )
    assessed = df[df["IFMISFlag"] != "Not assessed"]
    if assessed.empty:
        st.caption("No county-years with IFMIS audit assessment in this selection "
                   "(try widening the year range).")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("County-years assessed", len(assessed))
        c2.metric("With IFMIS issue", int((assessed["IFMISFlag"] == "Issue documented").sum()))
        c3.metric("No issue documented", int((assessed["IFMISFlag"] == "No issue documented").sum()))

        left, right = st.columns(2)
        with left:
            cnt = assessed.groupby(["County", "IFMISFlag"]).size().reset_index(name="Years")
            fig = px.bar(cnt, x="Years", y="County", color="IFMISFlag", orientation="h",
                         title="IFMIS issues documented, by county",
                         color_discrete_map={"Issue documented": "#e65100",
                                             "No issue documented": "#9e9e9e"})
            st.plotly_chart(fig, width="stretch")
        with right:
            cnt = assessed.groupby(["FY", "IFMISFlag"]).size().reset_index(name="Counties")
            fig = px.bar(cnt, x="FY", y="Counties", color="IFMISFlag",
                         title="IFMIS issues documented, by year",
                         color_discrete_map={"Issue documented": "#e65100",
                                             "No issue documented": "#9e9e9e"})
            st.plotly_chart(fig, width="stretch")

        st.markdown("**Do counties with documented IFMIS issues perform differently?**")
        comp = (assessed.groupby("IFMISFlag")[["Execution", "Recurrent", "Development", "PendingBillsPct"]]
                .mean().round(1).rename(columns={"PendingBillsPct": "Pending bills % budget"}))
        st.dataframe(comp, width="stretch")
        st.caption("In the full dataset these averages are very close and the correlations are near "
                   "zero, so no link is visible. Absence of a mention is not proof of no problem: "
                   "auditors may simply not have reported on IFMIS.")

        issues = assessed[assessed["IFMISFlag"] == "Issue documented"][["County", "FY", "IssueType"]]
        with st.expander("Documented IFMIS issues (text from audit reports)"):
            st.dataframe(issues.sort_values(["FY", "County"]), width="stretch", hide_index=True)

# --------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------
def verdict(passes):
    """passes: list of True / False / None (None = no data for that indicator)."""
    have = [p for p in passes if p is not None]
    if not have:
        return "➖ No data"
    if all(have):
        return "✅ Supported"
    if not any(have):
        return "❌ Not supported"
    return "🟡 Mixed"


def check(value, ok):
    return None if pd.isna(value) else bool(ok(value))


def met(passes):
    have = [p for p in passes if p is not None]
    return f"{sum(have)} of {len(have)}" if have else "none"


def render_findings():
    st.subheader("Does IFMIS support the three objectives? Evidence from the portals")
    st.caption("Source: Controller of Budget, Auditor-General and county reports in the data "
               "workbook. Each county is scored on indicators the portals actually report. "
               "'Supported' means the county's outcomes are consistent with IFMIS support. It "
               "is not proof that IFMIS caused them.")

    w0, w1 = st.select_slider("Period to assess", options=all_years,
                              value=(all_years[max(len(all_years) - 3, 0)], all_years[-1]),
                              key="find_window")
    with st.expander("Cut-offs used for the verdicts (change them if your supervisor sets others)"):
        a, b, c = st.columns(3)
        cut_exec = a.number_input("Budget execution at least (%)", 0, 100, DEFAULT_CUTOFFS["exec"])
        cut_dev = b.number_input("Development absorption at least (%)", 0, 100, DEFAULT_CUTOFFS["dev"])
        cut_rev = c.number_input("Budget revisions per year at most", 0.0, 10.0,
                                 float(DEFAULT_CUTOFFS["rev"]), step=0.5)
        d_, e, f = st.columns(3)
        cut_pb = d_.number_input("Pending bills at most (% of budget)", 0, 100, DEFAULT_CUTOFFS["pb"])
        cut_av = e.number_input("System availability at least (%)", 0, 100, DEFAULT_CUTOFFS["avail"])
        cut_ch = f.number_input("Years with a documented IFMIS issue at most (%)", 0, 100,
                                DEFAULT_CUTOFFS["chal"])
        st.caption("These defaults are working assumptions, not official standards.")

    w = data[(data["County"].isin(counties)) & (data["FY"] >= w0) & (data["FY"] <= w1)].copy()
    avail_col = "System Availability (%)"
    w["Avail"] = pd.to_numeric(w[avail_col], errors="coerce") if avail_col in w else np.nan
    assessed = w[w["IFMISFlag"] != "Not assessed"]
    pay_issue = assessed[assessed["IssueType"].astype(str).str.contains(
        PAYMENT_PATTERN, case=False, regex=True)]

    ev = (w.groupby("County")
            .agg(Execution=("Execution", "mean"), Development=("Development", "mean"),
                 Revisions=("Revisions", "mean"), PendingBillsPct=("PendingBillsPct", "mean"),
                 Avail=("Avail", "mean")))
    ev["Assessed"] = assessed.groupby("County").size()
    ev["WithIssue"] = assessed[assessed["IFMISFlag"] == "Issue documented"].groupby("County").size()
    ev["PayIssue"] = pay_issue.groupby("County").size()
    ev = ev.reindex(counties)
    ev[["Assessed", "WithIssue", "PayIssue"]] = ev[["Assessed", "WithIssue", "PayIssue"]].fillna(0).astype(int)
    ev["IssueShare"] = np.where(ev["Assessed"] > 0, ev["WithIssue"] / ev["Assessed"].replace(0, np.nan) * 100, np.nan)

    rows1, rows2, rows3 = [], [], []
    for cty, r in ev.iterrows():
        p1 = [check(r.Execution, lambda v: v >= cut_exec), check(r.Development, lambda v: v >= cut_dev),
              check(r.Revisions, lambda v: v <= cut_rev)]
        rows1.append({"County": cty, "Budget execution (%)": r.Execution,
                      "Development absorption (%)": r.Development,
                      "Budget revisions per year": r.Revisions,
                      "Indicators met": met(p1), "Verdict": verdict(p1)})
        p2 = [check(r.PendingBillsPct, lambda v: v <= cut_pb),
              None if r.Assessed == 0 else r.PayIssue == 0]
        rows2.append({"County": cty, "Pending bills (% of budget)": r.PendingBillsPct,
                      "Years assessed in audit reports": r.Assessed,
                      "Years with a payment-related IFMIS issue": r.PayIssue if r.Assessed else None,
                      "Indicators met": met(p2), "Verdict": verdict(p2)})
        p3 = [check(r.Avail, lambda v: v >= cut_av)]
        v3 = verdict(p3)
        rows3.append({"County": cty, "System availability (%)": r.Avail,
                      "Years assessed in audit reports": r.Assessed,
                      "Years with a documented IFMIS issue": r.WithIssue if r.Assessed else None,
                      "Share of assessed years with an issue (%)": r.IssueShare,
                      "Verdict": v3})
    t1, t2, t3 = pd.DataFrame(rows1), pd.DataFrame(rows2), pd.DataFrame(rows3)

    # ---- headline across the bloc ----
    st.markdown("#### The short answer")
    summary = []
    for name, t in [("1. Budget preparation", t1), ("2. Payment process", t2), ("3. System reliability", t3)]:
        vc = t["Verdict"].value_counts()
        for v in VERDICT_COLOURS:
            summary.append({"Objective": name, "Verdict": v, "Counties": int(vc.get(v, 0))})
    summ = pd.DataFrame(summary)
    fig = px.bar(summ, y="Objective", x="Counties", color="Verdict", orientation="h",
                 color_discrete_map=VERDICT_COLOURS, category_orders={"Verdict": list(VERDICT_COLOURS)},
                 title=f"Counties by verdict, {w0} to {w1}")
    fig.update_layout(yaxis=dict(autorange="reversed"), height=280, xaxis_title="Number of counties")
    st.plotly_chart(fig, width="stretch")

    n = len(counties)
    def count(t, v): return int((t["Verdict"] == v).sum())
    st.markdown(
        f"- **Objective 1, budget preparation:** outcomes are consistent with IFMIS support in "
        f"**{count(t1, '✅ Supported')} of {n}** counties, mixed in {count(t1, '🟡 Mixed')}, and "
        f"not supported in {count(t1, '❌ Not supported')}.\n"
        f"- **Objective 2, payment process:** consistent with support in "
        f"**{count(t2, '✅ Supported')} of {n}**, mixed in {count(t2, '🟡 Mixed')}, not supported in "
        f"{count(t2, '❌ Not supported')}. Many audit reports describe payments made outside "
        f"IFMIS or voided in IFMIS, which counts against support.\n"
        f"- **Objective 3, system reliability:** "
        + ("the portals report **no downtime, outage or availability figures**, so reliability "
           "cannot be judged directly. The table below shows only how often audit reports "
           "documented IFMIS problems." if t3["Verdict"].eq("➖ No data").all()
           else f"consistent with support in **{count(t3, '✅ Supported')} of {n}** counties."))

    # ---- per objective tables ----
    def show(t, fmt):
        st.dataframe(t.style.format(fmt, na_rep="not reported")
                      .map(lambda v: f"color: {VERDICT_COLOURS.get(v, 'inherit')}; font-weight: 600",
                           subset=["Verdict"]),
                     width="stretch", hide_index=True)

    st.markdown("#### Objective 1: IFMIS-supported budget preparation")
    st.caption(f"Met when budget execution is at least {cut_exec}%, development absorption at least "
               f"{cut_dev}% and budget revisions at most {cut_rev:g} a year (period averages).")
    show(t1, {"Budget execution (%)": "{:.1f}", "Development absorption (%)": "{:.1f}",
              "Budget revisions per year": "{:.1f}"})

    st.markdown("#### Objective 2: IFMIS-supported payment process")
    st.caption(f"Met when pending bills are at most {cut_pb}% of the budget and no audit report in "
               "the period describes a payment-related IFMIS issue (payments outside IFMIS, "
               "voided transactions, internet-banking payments and similar). The payment "
               "issue flag reads the audit text by keyword, so treat it as a guide.")
    show(t2, {"Pending bills (% of budget)": "{:.1f}", "Years assessed in audit reports": "{:.0f}",
              "Years with a payment-related IFMIS issue": "{:.0f}"})

    st.markdown("#### Objective 3: IFMIS system reliability")
    st.caption(f"Judged only on measured availability (at least {cut_av}%). Where availability is "
               "not reported the verdict stays 'No data'. The audit-report columns are context: "
               "those issues are mostly data mismatches and voided transactions, not outages.")
    show(t3, {"System availability (%)": "{:.1f}", "Years assessed in audit reports": "{:.0f}",
              "Years with a documented IFMIS issue": "{:.0f}",
              "Share of assessed years with an issue (%)": "{:.0f}"})

    # ---- what the portals do not yet contain ----
    st.markdown("#### What the portals cannot tell us yet")
    gaps = []
    for col, label in GAP_COLUMNS.items():
        got = int(pd.to_numeric(data[col], errors="coerce").notna().sum()) if col in data else 0
        gaps.append({"Measure": label, "Rows with data": got, "Rows in workbook": len(data),
                     "Status": "Filled" if got else "Empty: needs Treasury or county ICT data"})
    st.dataframe(pd.DataFrame(gaps), width="stretch", hide_index=True)
    st.info("To answer Objectives 2 and 3 directly, fill these columns in the data workbook "
            "(Treasury, county ICT and CBK/IFMIS reports) or use the Survey tab, whose "
            "outage and payment questions measure them from staff. This tab updates "
            "automatically as the columns fill.")

    with st.expander("Audit-report text behind the IFMIS issue counts"):
        txt = assessed[assessed["IFMISFlag"] == "Issue documented"][["County", "FY", "IssueType"]]
        st.dataframe(txt.sort_values(["County", "FY"]).rename(columns={"IssueType": "Issue documented"}),
                     width="stretch", hide_index=True)


with tab_find:
    render_findings()


# --------------------------------------------------------------------------
# Survey
# --------------------------------------------------------------------------
def render_survey():
    st.subheader("Survey: what finance staff say about IFMIS")
    if survey is None:
        st.info("Survey workbook not found. Put IFMIS_Survey_Data.xlsx next to "
                "app.py, or upload it in the sidebar under 'Survey data'.")
        return
    if survey.empty:
        st.info("No survey responses entered yet. Type them into the Survey_Responses sheet of "
                "IFMIS_Survey_Data.xlsx (or upload a filled copy in the sidebar) and this tab "
                "fills in automatically.")
        return
    tag = " [SAMPLE DATA]" if is_sample else ""
    if is_sample:
        st.error("**SAMPLE DATA.** Every survey answer on this tab is dummy data made up to "
                 "show the layout. Do not report any result from it. Replace the rows in the "
                 "Survey_Responses sheet with real answers (and drop the 'SAMPLE' label in "
                 "Data_status) and this warning disappears.")
    if survey_issues:
        st.warning(f"{survey_issues} answer(s) were outside the allowed range and were ignored.")

    sv = survey[survey["County"].isin(counties)]
    if sv.empty:
        st.warning("No survey responses for the selected counties.")
        return

    # ---- official outcomes matched to the survey ----
    default_start = all_years[max(len(all_years) - 3, 0)]
    w0, w1 = st.select_slider("Official outcomes period compared with the survey",
                              options=all_years, value=(default_start, all_years[-1]),
                              key="survey_window")
    st.caption("Survey answers are one snapshot, so each county's outcomes are averaged over "
               "this period. The default (last three years) matches the Outcomes sheet in the "
               "survey workbook.")
    outcomes = (data[(data["FY"] >= w0) & (data["FY"] <= w1)]
                .groupby("County")[list(OUTCOME_VARS)].mean().reset_index())
    agg = (sv.groupby("County")
             .agg(Respondents=("RespID", "size"), **{v: (v, "mean") for v in SCORE_VARS})
             .reset_index())
    cs = (pd.DataFrame({"County": counties}).merge(agg, on="County", how="left")
            .merge(outcomes, on="County", how="left"))
    cs["Respondents"] = cs["Respondents"].fillna(0).astype(int)

    answered = sv[QUESTION_COLS].notna().to_numpy().mean() * 100
    c1, c2, c3 = st.columns(3)
    c1.metric("Respondents", f"{len(sv)}")
    c2.metric("Counties with respondents", f"{sv['County'].nunique()} of {len(counties)}")
    c3.metric("Questions answered", f"{answered:.0f}%")

    # ---- county table ----
    st.markdown("#### County scores and official outcomes")
    show = cs.rename(columns={**SCORE_VARS, **OUTCOME_VARS}).round(2)
    st.dataframe(show, width="stretch", hide_index=True)
    st.caption("Blank = no usable survey answers for that county. Nothing is filled in by guessing.")

    # ---- hypothesis tests ----
    st.markdown("#### Hypothesis tests (Spearman rank correlation across counties)")
    rows = []
    for hid, obj, text, xv, yv, sign in HYPOTHESES:
        n, rho, crit, p, result = rank_test(cs, xv, yv, sign)
        rows.append({"ID": hid, "Objective": obj, "Hypothesis": text,
                     "Expected": "positive (+)" if sign > 0 else "negative (-)",
                     "Counties (n)": n,
                     "Spearman rho": None if np.isnan(rho) else round(rho, 2),
                     "5% critical value": None if np.isnan(crit) else crit,
                     "p-value": None if np.isnan(p) else round(p, 3),
                     "Result": result})
    tests = pd.DataFrame(rows)
    st.dataframe(tests, width="stretch", hide_index=True)
    st.caption(
        f"Supported = correlation in the expected direction and at least the 5% critical value "
        f"for that number of counties. With fewer than {MIN_COUNTIES_TO_TEST} counties the "
        f"pattern is described, not tested. Results show association only, not cause, and "
        f"'Not supported' does not prove IFMIS has no effect (small sample, staff-reported "
        f"answers). The p-value is shown for reference; the Result column follows the "
        f"critical-value rule used in the Excel Tests sheet.")

    # ---- scatter for one hypothesis ----
    st.markdown("#### See the relationship")
    labels = {f"{h[0]}: {h[2]}": h for h in HYPOTHESES}
    hid, obj, text, xv, yv, sign = labels[st.selectbox("Hypothesis", list(labels), key="survey_h")]
    d = cs.dropna(subset=[xv, yv])
    if len(d) < 3:
        st.info("Fewer than 3 counties have both values, so there is nothing to plot yet.")
    else:
        fig = px.scatter(d, x=xv, y=yv, text="County",
                         labels={xv: SCORE_VARS[xv], yv: OUTCOME_VARS[yv]},
                         title=f"{hid}: {SCORE_VARS[xv]} vs {OUTCOME_VARS[yv]}{tag}")
        fig.update_traces(textposition="top center", marker=dict(size=10))
        if d[xv].nunique() > 1:
            add_fit(fig, d, xv, yv)
        st.plotly_chart(fig, width="stretch")

    # ---- answer distribution ----
    st.markdown("#### How respondents answered")
    q = st.selectbox("Question", QUESTION_COLS, key="survey_q",
                     format_func=lambda c: ANSWER_LABELS[c][0])
    qlabel, opts = ANSWER_LABELS[q]
    counts = sv[q].value_counts().reindex(list(opts), fill_value=0)
    dist = pd.DataFrame({"Answer": [opts[k] for k in counts.index],
                         "Respondents": counts.values})
    fig = px.bar(dist, x="Answer", y="Respondents", title=f"{qlabel}{tag}")
    fig.update_xaxes(categoryorder="array", categoryarray=list(dist["Answer"]))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"{int(sv[q].notna().sum())} of {len(sv)} respondents answered. "
               "Blank = did not know or did not answer.")

    with st.expander("Codebook (question wording and codes)"):
        if survey_codebook is not None:
            st.dataframe(survey_codebook, width="stretch", hide_index=True)
        else:
            st.write("No Codebook sheet found in the survey workbook.")
    with st.expander("Response-level data"):
        cols = ["RespID", "County", "Role"] + QUESTION_COLS + ["UseScore", "ControlScore", "DataStatus"]
        st.dataframe(sv[cols], width="stretch", hide_index=True)
        st.download_button("Download responses (CSV)", sv[cols].to_csv(index=False).encode(),
                           "ifmis_survey_responses.csv", "text/csv")


with tab_survey:
    render_survey()

# --------------------------------------------------------------------------
# Data coverage
# --------------------------------------------------------------------------
with tab_dq:
    st.subheader("How complete is the data?")
    fields = {"Execution": "Budget execution", "Development": "Development absorption",
              "Recurrent": "Recurrent absorption", "Exchequer": "Exchequer releases",
              "PendingBills": "Pending bills", "AuditOpinion": "Audit opinion",
              "Revisions": "Budget revisions"}
    cov = pd.DataFrame({
        "Field": list(fields.values()),
        "Filled": [int(df[k].notna().sum()) for k in fields],
        "Out of": len(df),
    })
    cov["Coverage %"] = (cov["Filled"] / cov["Out of"] * 100).round(0)
    st.dataframe(cov, width="stretch", hide_index=True)

    over = df[(df["Recurrent"] > 100) | (df["Development"] > 100) | (df["Execution"] > 100)]
    st.markdown("**Absorption above 100% (check against source reports)**")
    if over.empty:
        st.caption("None in this selection.")
    else:
        st.dataframe(over[["County", "FY", "Execution", "Recurrent", "Development"]].round(1),
                     width="stretch", hide_index=True)
    st.caption("Not in the workbook: payment compliance, IFMIS downtime, outages, availability.")

# --------------------------------------------------------------------------
# Data table
# --------------------------------------------------------------------------
with tab_data:
    cols = ["County", "FY", "Budget", "RevisedBudget", "Actual", "Execution", "Recurrent",
            "Development", "Exchequer", "PendingBills", "PendingBillsPct", "AuditOpinion", "IFMISFlag"]
    show = df[cols].round(1)
    st.dataframe(show, width="stretch", hide_index=True)
    st.download_button("Download filtered data (CSV)", show.to_csv(index=False).encode("utf-8"),
                       file_name="ifmis_lreb_filtered.csv", mime="text/csv")
