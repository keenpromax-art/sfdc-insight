"""Rural GEL loan application analyser.  Run:  streamlit run app.py"""
import hashlib
import io
import re

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Rural GEL Analyser", layout="wide")

PLACEHOLDERS = {"", "-", "NA", "N/A", "nan", "NaN", "NaT", "None"}
REJECTED = ["Hard Reject", "Rejected", "Final Reject", "FCU Reject"]
# Person-level or free-text columns: never listed value by value
SENSITIVE = [
    "application id", "customer name", "referral name", "lead id", "lan no.", "cif number",
    "employer name", "customer company name", "urn no", "ekyc id(aadhar last4 digit)",
    "kyc no(voter id dl pan card details)", "finnone applicant id", "co-applicant name",
    "co-applicant cif number", "crm lead id", "ckyc id", "co applicant ckyc id", "dsa name",
    "uw completed by", "deviation approver", "reject / cancel comment", "hold comments",
    "hold reason", "qc checklist remarks(for nftr)", "credit ftr nftr comments",
    "dkftr remarks", "dknftr remarks",
]
TAT_PAIRS = [
    ("Sourcing to DDE entry", "First Entry QDE", "First Entry DDE"),
    ("DDE entry to DDE complete", "First Entry DDE", "DDE Comp On"),
    ("DDE complete to verification complete", "DDE Comp On", "Verification Completed On"),
    ("Underwriting entry to approval", "First Entry UND", "Last UND Approved"),
    ("Approval to post-sanction complete", "Last UND Approved", "PostSanction Completed On"),
    ("Post-sanction to disbursal", "PostSanction Completed On", "Disbursed Date"),
    ("Sourcing to disbursal (end to end)", "First Entry QDE", "Disbursed Date"),
    ("Sourcing to first reject/cancel", "First Entry QDE", "First REJ CAN Timestamp"),
]


def key(name):
    return " ".join(str(name).split()).lower()


def read_file(data, name, sheet=None):
    """Parse once per browser session. Nothing is put in the app-wide cache."""
    cache = st.session_state.setdefault("parsed", {})
    k = (hashlib.sha256(data).hexdigest(), sheet)
    if k not in cache:
        while len(cache) >= 2:  # keep only the base file and the mapping
            cache.pop(next(iter(cache)))
        with st.spinner("Reading file..."):
            cache[k] = parse_file(data, name, sheet)
    return cache[k]


def parse_file(data, name, sheet=None):
    if name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    else:
        df = pd.read_excel(io.BytesIO(data), sheet_name=sheet or 0, dtype=str, keep_default_na=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df.fillna("")


def sheet_names(data):
    return pd.ExcelFile(io.BytesIO(data)).sheet_names


class Data:
    """Column access that tolerates header spacing/case differences and missing columns."""

    def __init__(self, df):
        self.df = df
        self.map = {key(c): c for c in df.columns}

    def has(self, col):
        return key(col) in self.map

    def text(self, col):
        if not self.has(col):
            return pd.Series(np.nan, index=self.df.index, dtype=object)
        s = self.df[self.map[key(col)]].astype(str).str.strip()
        return s.mask(s.isin(PLACEHOLDERS))

    def num(self, col):
        s = self.text(col).str.replace(",", "", regex=False).str.rstrip("%")
        return pd.to_numeric(s, errors="coerce")

    def date(self, col):
        return pd.to_datetime(self.text(col), errors="coerce", format="mixed")


def pct(a, b):
    return 0.0 if not b else round(100 * a / b, 1)


def inr(x):
    if pd.isna(x):
        return "-"
    if abs(x) >= 1e7:
        return f"₹{x / 1e7:,.2f} Cr"
    if abs(x) >= 1e5:
        return f"₹{x / 1e5:,.2f} L"
    return f"₹{x:,.0f}"


def counts(s, label, top=None, blank="(not filled)"):
    t = s.fillna(blank).value_counts().rename_axis(label).reset_index(name="Applications")
    t["Share %"] = (100 * t["Applications"] / max(len(s), 1)).round(1)
    return t.head(top) if top else t


def show(table, title, exports, chart=True, height=None):
    st.subheader(title)
    if table.empty:
        st.info("No data for this view.")
        return
    exports[title] = table
    if chart and table.shape[1] >= 2:
        t = table.head(20)
        fig = px.bar(t, x=t.columns[1], y=t.columns[0].strip(), orientation="h", text_auto=True)
        fig.update_layout(yaxis=dict(autorange="reversed", type="category"),
                          height=height or max(260, 30 * len(t) + 100), margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, key=f"bar-{title}")
    st.dataframe(table, hide_index=True)


def histogram(s, title, nbins=40):
    s = s.dropna()
    if len(s):
        fig = px.histogram(x=s, nbins=nbins, title=title)
        fig.update_layout(xaxis_title="", yaxis_title="Applications", margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, key=f"hist-{title}")


def performance(base, by, label):
    """Volume, conversion and value for any grouping."""
    t = base.assign(_g=base[by].fillna("(not filled)")).groupby("_g").agg(
        Applications=("status", "size"),
        Disbursed=("disbursed", "sum"),
        Rejected=("rejected", "sum"),
        In_progress=("in_progress", "sum"),
        Applied_amt=("applied", "sum"),
        Disbursed_amt=("disb_amt_counted", "sum"),
        Avg_ticket=("disb_amt_counted", lambda x: x[x > 0].mean()),
    ).reset_index().rename(columns={"_g": label})
    t["Disbursal %"] = (100 * t["Disbursed"] / t["Applications"]).round(1)
    t["Rejection %"] = (100 * t["Rejected"] / t["Applications"]).round(1)
    t["Applied_amt"] = (t["Applied_amt"] / 1e7).round(2)
    t["Disbursed_amt"] = (t["Disbursed_amt"] / 1e7).round(2)
    t["Avg_ticket"] = (t["Avg_ticket"] / 1e5).round(2)
    t = t.rename(columns={"In_progress": "In progress", "Applied_amt": "Applied ₹ Cr",
                          "Disbursed_amt": "Disbursed ₹ Cr", "Avg_ticket": "Avg ticket ₹ L"})
    return t.sort_values("Applications", ascending=False)


def score_band(s):
    band = pd.cut(s, [-np.inf, 0, 299, 649, 699, 749, np.inf],
                  labels=["-1 / no history", "1-299", "300-649", "650-699", "700-749", "750+"])
    return band.astype(object)


def mask_ids(s):
    return s.str.replace(r"\b[A-Z]{5}\d{4}[A-Z]\b|\b[A-Z]{3}\d{7}\b|\d{6,}", "***", regex=True)


# ---------------- Inputs ----------------
st.title("Rural GEL Loan Application Analyser")
st.sidebar.header("1. Upload")
base_file = st.sidebar.file_uploader("Base data file", type=["xlsx", "xlsm", "xls", "csv"])
map_file = st.sidebar.file_uploader("Branch mapping (optional)", type=["xlsx", "xlsm", "xls", "csv"])
if not base_file:
    st.session_state.pop("parsed", None)
    st.info("Upload the base data file in the sidebar. Adding the branch mapping gives zone and territory views.")
    st.stop()

raw = base_file.getvalue()
sheet = None
if not base_file.name.lower().endswith(".csv"):
    names = sheet_names(raw)
    if len(names) > 1:
        sheet = st.sidebar.selectbox("Data sheet", names)
d = Data(read_file(raw, base_file.name, sheet))
missing_core = [c for c in ["Status", "Branch Code", "Applied Loan Amount"] if not d.has(c)]
if missing_core:
    st.error(f"This does not look like the base file. Missing columns: {', '.join(missing_core)}")
    st.stop()

rule = st.sidebar.radio("Count a loan as disbursed when", ["Status is 'Disbursed'", "Disbursed Date is filled"])

base = pd.DataFrame(index=d.df.index)
base["status"] = d.text("Status")
base["disbursed"] = base["status"].eq("Disbursed") if rule.startswith("Status") else d.date("Disbursed Date").notna()
base["rejected"] = base["status"].isin(REJECTED)
base["in_progress"] = base["status"].eq("In Progress")
base["applied"] = d.num("Applied Loan Amount")
base["disb_amt_counted"] = d.num("Disbursed Amount").where(base["disbursed"], 0).fillna(0)
for col, name in [("Business State", "state"), ("Branch City", "branch"), ("Scheme", "scheme"),
                  ("Program Type", "program"), ("Existing / New Customer", "eb_nb"),
                  ("Customer Segment", "segment"), ("RO Code", "ro"), ("Source", "source")]:
    base[name] = d.text(col)
base["code"] = d.text("Branch Code").str.replace(r"\.0$", "", regex=True).str.zfill(4)

unmapped = pd.DataFrame()
base["zone"] = base["territory"] = np.nan
if map_file:
    m = Data(read_file(map_file.getvalue(), map_file.name))
    if all(m.has(c) for c in ["OU Code", "Territory", "Zone"]):
        lk = pd.DataFrame({
            "code": m.text("OU Code").str.replace(r"\.0$", "", regex=True).str.zfill(4),
            "zone": m.text("Zone"),
            # merge spelling variants such as HariHara / Harihara
            "territory": m.text("Territory").str.title(),
        }).drop_duplicates("code").set_index("code")
        base["zone"] = base["code"].map(lk["zone"])
        base["territory"] = base["code"].map(lk["territory"])
        unmapped = base.loc[base["zone"].isna()].groupby(["code", base["branch"].fillna("")]).size()
        unmapped = unmapped.rename("Applications").reset_index()
        base[["zone", "territory"]] = base[["zone", "territory"]].fillna("Unmapped")
    else:
        st.sidebar.error("Mapping needs the columns OU Code, Territory and Zone.")

st.sidebar.header("2. Filter")
mask = pd.Series(True, index=base.index)
for col, label in [("state", "State"), ("zone", "Zone"), ("territory", "Territory"), ("branch", "Branch"),
                   ("scheme", "Scheme"), ("eb_nb", "Existing / New"), ("segment", "Segment"), ("status", "Status")]:
    options = sorted(base.loc[mask, col].dropna().unique())
    if options:
        chosen = st.sidebar.multiselect(label, options)
        if chosen:
            mask &= base[col].isin(chosen)
sourced = d.date("First Entry QDE")
if sourced.notna().any():
    lo, hi = sourced.min().date(), sourced.max().date()
    period = st.sidebar.date_input("Sourcing date (QDE)", (lo, hi), min_value=lo, max_value=hi)
    if len(period) == 2 and tuple(period) != (lo, hi):
        mask &= sourced.dt.date.between(*period)

base = base[mask]
d = Data(d.df[mask])
sourced = sourced[mask]
n = len(base)
if n == 0:
    st.warning("No applications match these filters.")
    st.stop()

exports = {}
tabs = st.tabs(["Overview", "Funnel", "Geography", "Products & customers", "Amounts", "Rejections & holds",
                "Risk & fraud", "Turnaround time", "Quality & RO", "Data checks", "Column explorer"])

# ---------------- Overview ----------------
with tabs[0]:
    disb = int(base["disbursed"].sum())
    c = st.columns(5)
    c[0].metric("Applications", f"{n:,}")
    c[1].metric("Disbursed", f"{disb:,}", f"{pct(disb, n)}% of applications", delta_color="off")
    c[2].metric("Rejected", f"{int(base['rejected'].sum()):,}", f"{pct(base['rejected'].sum(), n)}%", delta_color="off")
    c[3].metric("In progress", f"{int(base['in_progress'].sum()):,}", f"{pct(base['in_progress'].sum(), n)}%", delta_color="off")
    c[4].metric("Disbursed value", inr(base["disb_amt_counted"].sum()))
    c = st.columns(5)
    c[0].metric("Applied value", inr(base["applied"].sum()))
    c[1].metric("Avg applied ticket", inr(base["applied"].mean()))
    c[2].metric("Avg disbursed ticket", inr(base.loc[base["disb_amt_counted"] > 0, "disb_amt_counted"].mean()))
    c[3].metric("Branches", base["code"].nunique())
    c[4].metric("Relationship officers", base["ro"].nunique())
    if sourced.notna().any():
        daily = pd.DataFrame({
            "Sourced": sourced.dt.date.value_counts(),
            "Disbursed": d.date("Disbursed Date").dt.date.value_counts(),
        }).sort_index().fillna(0)
        st.subheader("Daily sourcing and disbursals")
        st.plotly_chart(px.line(daily, markers=True, labels={"index": "Date", "value": "Applications", "variable": ""}), key="daily")
        exports["Daily trend"] = daily.rename_axis("Date").reset_index()
    a, b = st.columns(2)
    with a:
        show(counts(base["status"], "Status"), "Status", exports)
    with b:
        show(counts(d.text("Current Workstep"), "Workstep"), "Current workstep", exports)
    show(counts(d.text("SubStage"), "SubStage"), "Sub-stage", exports)

# ---------------- Funnel ----------------
with tabs[1]:
    stages = [("Sourced (QDE)", "First Entry QDE"), ("Reached DDE", "First Entry DDE"),
              ("DDE completed", "DDE Comp On"), ("Verification completed", "Verification Completed On"),
              ("Underwriting approved", "Last UND Approved"), ("Post-sanction completed", "PostSanction Completed On"),
              ("Disbursed (date filled)", "Disbursed Date")]
    f = pd.DataFrame([(s, int(d.date(col).notna().sum())) for s, col in stages if d.has(col)],
                     columns=["Stage", "Applications"])
    if len(f):
        f["% of sourced"] = (100 * f["Applications"] / n).round(1)
        f["% of previous stage"] = (100 * f["Applications"] / f["Applications"].shift().replace(0, np.nan)).round(1)
        exports["Funnel"] = f
        st.plotly_chart(px.funnel(f, x="Applications", y="Stage"), key="funnel")
        st.dataframe(f, hide_index=True)
        st.caption("A stage counts when its timestamp is filled. Recent applications may not have had time to move on.")
    st.subheader("Status by current workstep")
    x = pd.crosstab(d.text("Current Workstep").fillna("(blank)"), base["status"].fillna("(blank)"), margins=True)
    st.dataframe(x)
    exports["Status by workstep"] = x.reset_index()

# ---------------- Geography ----------------
with tabs[2]:
    levels = [("state", "State"), ("zone", "Zone"), ("territory", "Territory"), ("branch", "Branch")]
    for col, label in levels:
        if base[col].notna().any():
            t = performance(base, col, label)
            exports[f"{label} performance"] = t
            st.subheader(f"{label} performance")
            st.dataframe(t, hide_index=True)
    if not map_file:
        st.info("Upload the branch mapping to see zone and territory views.")
    if len(unmapped):
        st.warning(f"{len(unmapped)} branch codes are not in the mapping.")
        st.dataframe(unmapped, hide_index=True)

# ---------------- Products & customers ----------------
with tabs[3]:
    for col, label in [("scheme", "Scheme"), ("program", "Program type"), ("eb_nb", "Existing / New"),
                       ("segment", "Customer segment"), ("source", "Source")]:
        t = performance(base, col, label)
        exports[f"By {label}".replace("/", "-")] = t
        st.subheader(f"By {label.lower()}")
        st.dataframe(t, hide_index=True)
    a, b = st.columns(2)
    cols = ["Program Variant", "Loan Purpose", "Industry Description", "Sub Industry", "KYC Type (EKYC/PKYC)",
            "KYC Source", "Co-Applicant Segment", "Co-Applicant KYC Type (EKYC/PKYC)", "ETC NTC Tag",
            "Disability Declaration", "DAF Flag", "Applicant Type", "NRI", "PEP"]
    for i, col in enumerate([c for c in cols if d.has(c)]):
        with a if i % 2 == 0 else b:
            show(counts(d.text(col), col, top=20), col, exports)

# ---------------- Amounts ----------------
with tabs[4]:
    amount_cols = ["Applied Loan Amount", "Eligibility Loan Amount", "Sanction Loan Amount", "Booking Loan Amount",
                   "Disbursed Amount", "EMI Amount", "Gross Income", "Net Salary", "Interest Rate",
                   "DBR Percentage", "Final Tenure"]
    rows = []
    for col in [c for c in amount_cols if d.has(c)]:
        s = d.num(col)
        if col in ("Interest Rate", "EMI Amount"):
            s = s.mask(s == 0)  # zero means not yet filled
        v = s.dropna()
        rows.append({"Measure": col, "Filled": len(v), "Filled %": pct(len(v), n), "Total": v.sum(),
                     "Mean": v.mean(), "Median": v.median(), "Min": v.min(), "Max": v.max(),
                     "Negative values": int((v < 0).sum())})
    t = pd.DataFrame(rows).round(1)
    if col_count := len(t):
        t.loc[t["Measure"].isin(["Interest Rate", "DBR Percentage", "Final Tenure"]), "Total"] = np.nan
        exports["Amount summary"] = t
        st.dataframe(t, hide_index=True)
    st.caption("Zero interest rate and zero EMI are treated as not filled.")
    a, b = st.columns(2)
    with a:
        histogram(base["applied"], "Applied amount")
        histogram(d.num("Sanction Loan Amount"), "Sanctioned amount")
        histogram(d.num("DBR Percentage"), "DBR %")
        histogram(d.num("Interest Rate").mask(lambda s: s == 0), "Interest rate %")
    with b:
        histogram(d.num("Disbursed Amount"), "Disbursed amount")
        histogram(d.num("EMI Amount").mask(lambda s: s == 0), "EMI")
        histogram(d.num("Gross Income"), "Gross income")
        histogram(d.num("Net Salary"), "Net salary")
    both = d.num("Sanction Loan Amount").notna() & base["applied"].notna()
    if both.any():
        cut = d.num("Sanction Loan Amount")[both] - base["applied"][both]
        st.subheader("Sanctioned versus applied")
        c = st.columns(4)
        c[0].metric("Cases with both", f"{int(both.sum()):,}")
        c[1].metric("Sanctioned lower", f"{int((cut < 0).sum()):,}")
        c[2].metric("Sanctioned equal", f"{int((cut == 0).sum()):,}")
        c[3].metric("Sanctioned / applied", f"{pct(d.num('Sanction Loan Amount')[both].sum(), base['applied'][both].sum())}%")
    show(counts(d.text("REASON FOR DOWNSIZING"), "Reason"), "Reason for downsizing", exports)

# ---------------- Rejections & holds ----------------
with tabs[5]:
    rej = base["rejected"] | base["status"].eq("Not Serviceable")
    st.metric("Rejected or not serviceable", f"{int(rej.sum()):,}")
    a, b = st.columns(2)
    with a:
        show(counts(d.text("Reject / Cancel Code")[rej], "Code", top=25), "Reject / cancel codes", exports)
    with b:
        holds = d.text("Hold Reason").dropna().str.split("||", regex=False).explode().str.strip()
        holds = mask_ids(holds[holds.ne("") & holds.str.lower().ne("ok")])
        t = holds.value_counts().head(25).rename_axis("Reason").reset_index(name="Mentions")
        show(t, "Top hold reasons", exports, chart=False)
    show(counts(d.text("Deviation").dropna(), "Deviation", top=25), "Deviations (cases with a deviation)", exports, chart=False)
    show(counts(d.text("Deviation Priority").dropna(), "Priority", top=15), "Deviation priority", exports)
    if rej.any():
        st.subheader("Reject code by zone or state")
        geo = base["zone"] if base["zone"].notna().any() else base["state"]
        x = pd.crosstab(d.text("Reject / Cancel Code")[rej].fillna("(blank)"), geo[rej].fillna("(blank)"))
        st.dataframe(x.loc[x.sum(axis=1).sort_values(ascending=False).index].head(25))
        exports["Reject code by area"] = x.reset_index()

# ---------------- Risk & fraud ----------------
with tabs[6]:
    base_r = base.assign(
        risk=d.text("Risk Status"),
        band=score_band(d.num("Applicant Bureau Score")),
        coband=score_band(pd.to_numeric(d.text("Co Applicant Bureau Score").str.split("||", regex=False).str[0], errors="coerce")),
        crm=score_band(d.num("CRM Cibil Score")),
    )
    for col, label in [("risk", "Risk status"), ("band", "Applicant bureau score"),
                       ("coband", "Co-applicant bureau score"), ("crm", "CRM CIBIL score")]:
        t = performance(base_r, col, label)
        exports[label] = t
        st.subheader(label)
        st.dataframe(t, hide_index=True)
    a, b = st.columns(2)
    cols = ["Bureau Type", "Hunter Status", "FCU Bre Status", "FCU Sampling Status", "Fraud BRE status",
            "Face Match", "Liveness Status", "Final Risk Categorisation", "Credit STP"]
    for i, col in enumerate([c for c in cols if d.has(c)]):
        with a if i % 2 == 0 else b:
            show(counts(d.text(col), col), col, exports)
    with a:
        histogram(d.num("Face Match%"), "Face match %")
    with b:
        histogram(d.num("Liveness %"), "Liveness %")

# ---------------- TAT ----------------
with tabs[7]:
    rows, hours = [], {}
    for label, start, end in TAT_PAIRS:
        h = (d.date(end) - d.date(start)).dt.total_seconds() / 3600
        if end == "Disbursed Date":  # may carry no time of day, so compare calendar days
            h = (d.date(end).dt.normalize() - d.date(start).dt.normalize()).dt.total_seconds() / 3600
        bad = int((h < 0).sum())
        h = h.where(h >= 0)
        if h.notna().any():
            hours[label] = h
            rows.append({"Step": label, "Cases": int(h.count()), "Median hours": h.median(),
                         "Average hours": h.mean(), "90th percentile hours": h.quantile(.9),
                         "Excluded (end before start)": bad})
    if rows:
        t = pd.DataFrame(rows).round(1)
        exports["TAT summary"] = t
        st.dataframe(t, hide_index=True)
        st.caption("Calendar time, including nights and holidays. Only cases with both timestamps are counted.")
        step = st.selectbox("Break down a step", list(hours))
        geo_col = "territory" if base["territory"].notna().any() else "state"
        g = base.assign(h=hours[step]).dropna(subset=["h"]).groupby(geo_col)["h"].agg(["count", "median", "mean"])
        st.dataframe(g.round(1).sort_values("median", ascending=False))
        histogram(hours[step], f"{step} (hours)")
    else:
        st.info("No usable timestamp pairs.")
    as_of = pd.concat([sourced, d.date("Last Activity Timestamp")]).max()
    if pd.notna(as_of):
        age = (as_of - sourced[base["in_progress"]]).dt.days
        band = pd.cut(age, [-1, 2, 7, 14, 30, np.inf], labels=["0-2 days", "3-7", "8-14", "15-30", "30+"])
        t = band.value_counts(sort=False).rename_axis("Age").reset_index(name="Applications")
        t["Age"] = t["Age"].astype(str)
        show(t, "Ageing of in-progress applications", exports)

# ---------------- Quality & RO ----------------
with tabs[8]:
    a, b = st.columns(2)
    cols = ["FTR Status", "Credit FTR NFTR", "Operations FTR NFTR", "PHYDKIT Flag"]
    for i, col in enumerate([c for c in cols if d.has(c)]):
        with a if i % 2 == 0 else b:
            show(counts(d.text(col), col), col, exports)
    st.caption("Operations FTR may be filled by default for files that never reached operations. Confirm before quoting it.")
    rev = int(d.date("First Stage Reversed from DISBDTL To PDOC").notna().sum())
    st.metric("Cases reversed from disbursal details to PDOC", f"{rev:,}")
    st.subheader("Relationship officer scorecard")
    t = performance(base, "ro", "RO Code")
    minimum = st.slider("Minimum applications", 1, 50, 5)
    t = t[t["Applications"] >= minimum]
    exports["RO scorecard"] = t
    st.dataframe(t, hide_index=True)

# ---------------- Data checks ----------------
with tabs[9]:
    st.subheader("Cross-field checks")
    status_disb = d.text("Status").eq("Disbursed")
    checks = [("Status is Disbursed", int(status_disb.sum()))]
    for col in ["Disbursed Date", "Disbursed Amount", "LAN No."]:
        filled = d.text(col).notna()
        checks += [(f"{col} filled", int(filled.sum())),
                   (f"{col} filled but status not Disbursed", int((filled & ~status_disb).sum()))]
    checks.append(("Duplicate Application IDs", int(d.text("Application ID").dropna().duplicated().sum())))
    checks.append(("Sanctioned above applied", int((d.num("Sanction Loan Amount") > base["applied"]).sum())))
    checks.append(("Negative eligibility amount", int((d.num("Eligibility Loan Amount") < 0).sum())))
    t = pd.DataFrame(checks, columns=["Check", "Cases"])
    exports["Data checks"] = t
    st.dataframe(t, hide_index=True)
    st.subheader("Completeness of every column")
    rows = []
    for col in d.df.columns:
        s = d.text(col)
        rows.append({"Column": col, "Filled": int(s.count()), "Filled %": pct(s.count(), n), "Unique values": s.nunique()})
    t = pd.DataFrame(rows)
    t["Note"] = np.select([t["Filled"] == 0, t["Unique values"] == 1], ["Empty", "Single value"], "")
    exports["Column completeness"] = t
    st.dataframe(t, hide_index=True)

# ---------------- Column explorer ----------------
with tabs[10]:
    col = st.selectbox("Pick any column", list(d.df.columns))
    s = d.text(col)
    st.write(f"Filled: {s.count():,} of {n:,} ({pct(s.count(), n)}%). Unique values: {s.nunique():,}.")
    if key(col) in SENSITIVE:
        st.info("Person-level or free-text column, so individual values are not shown.")
    elif s.count():
        numbers = d.num(col)
        is_code = any(w in key(col) for w in ["code", " id"])
        if not is_code and numbers.count() > .9 * s.count() and s.nunique() > 15:
            st.dataframe(numbers.describe().round(2))
            histogram(numbers, col)
        else:
            st.dataframe(counts(s, "Value", top=100), hide_index=True)
        if st.checkbox("Compare disbursal and rejection by this column") and s.nunique() <= 200:
            st.dataframe(performance(base.assign(x=s), "x", "Value"), hide_index=True)

# ---------------- Export ----------------
buffer = io.BytesIO()
with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
    used = set()
    for title, table in exports.items():
        name = re.sub(r"[\[\]:*?/\\]", "-", title)[:31]
        while name.lower() in used:
            name = name[:28] + f"~{len(used)}"
        used.add(name.lower())
        table.to_excel(writer, sheet_name=name, index=False)
st.sidebar.header("3. Download")
st.sidebar.download_button("Summary tables (Excel)", buffer.getvalue(), "rural_gel_analysis.xlsx")
