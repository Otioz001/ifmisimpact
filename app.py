"""
IFMIS & Budgetary Control - Lake Region Economic Bloc (LREB) Counties
Streamlit dashboard built on IFMIS_LREB_Quarterly_Data.xlsx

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

df = data[(data["County"].isin(counties)) & (data["FY"] >= y0) & (data["FY"] <= y1)]
if df.empty:
    st.warning("No data for this selection.")
    st.stop()

tab_over, tab1, tab2, tab3, tab_dq, tab_data = st.tabs([
    "Overview",
    "Obj 1: IFMIS & budget",
    "Obj 2: IFMIS & payments",
    "Obj 3: IFMIS & reliability",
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
