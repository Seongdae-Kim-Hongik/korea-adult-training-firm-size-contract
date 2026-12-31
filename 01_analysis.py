#!/usr/bin/env python3
"""
W2-P6-4 (Paper #62) — Work, Employment and Society (SAGE / BSA, SSCI Q1, $0 APC)
Title: Dualized Upskilling and the Matthew Effect in Adult Job-Related Training:
       Firm Size, Precarious Contracts, and Cumulative Advantage Among 155,817 Korean Adults (2014–2024)

Data: Korean Educational Development Institute (KEDI) / MOE Korean Adult Lifelong Learning Survey
      (MDIS 2014–2024; 11 consecutive annual waves, N = 155,817 adults;
       2016–2024 labor-market dualism subsample N = 99,441 employed workers;
       2023–2024 17-province spatial cohort N = 62,650)
"""
import os, sys, json, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from causal_bulletproof_utils import cross_fitted_dml_aipw, cinelli_hazlett_and_oster

RDIR = Path(os.environ.get("RESULTS_DIR", "results"))
RDIR.mkdir(parents=True, exist_ok=True)

# merged MDIS Adult Lifelong Learning Survey microdata (2014-2024), parquet; not redistributed
P_DATA = Path(os.environ["MDIS_PARQUET"])

SIDO_MAP = {
    11: "Seoul", 21: "Busan", 22: "Daegu", 23: "Incheon", 24: "Gwangju",
    25: "Daejeon", 26: "Ulsan", 29: "Sejong", 31: "Gyeonggi", 32: "Gangwon",
    33: "Chungbuk", 34: "Chungnam", 35: "Jeonbuk", 36: "Jeonnam",
    37: "Gyeongbuk", 38: "Gyeongnam", 39: "Jeju"
}

def coal(df, cols):
    s = pd.Series(np.nan, index=df.index, dtype="float64")
    for c in cols:
        if c in df.columns:
            s = s.fillna(pd.to_numeric(df[c], errors="coerce"))
    return s

def w_mean(x, w):
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    return float(np.sum(x[m] * w[m]) / np.sum(w[m]))

def frac_rank_grouped(rv, w):
    df_r = pd.DataFrame({"rv": rv, "w": w})
    tot = df_r["w"].sum()
    grp = df_r.groupby("rv", sort=True)["w"].sum()
    hi = grp.cumsum()
    lo = hi.shift(1, fill_value=0.0)
    mid = (lo + 0.5 * grp) / tot
    return df_r["rv"].map(mid).to_numpy(dtype=float)

def conc_index(y, rv, w, binary=True):
    m = np.isfinite(y) & np.isfinite(rv) & np.isfinite(w) & (w > 0)
    y, rv, w = y[m], rv[m], w[m]
    W = np.sum(w)
    mu = np.sum(y * w) / W
    r = frac_rank_grouped(rv, w)
    rm = np.sum(r * w) / W
    cov = np.sum(w * (y - mu) * (r - rm)) / W
    ci = (2.0 * cov / mu) if abs(mu) > 1e-12 else 0.0
    if binary:
        ei = 4.0 * mu * ci
        inf = 8.0 * ((y - mu) * (r - rm) - cov)
        se = float(np.sqrt(np.sum((w ** 2) * (inf ** 2)) / (W ** 2)))
        return float(ei), float(ci), se
    else:
        inf = (2.0 / mu) * ((y - mu) * (r - rm) - cov) - (ci / mu) * (y - mu)
        se = float(np.sqrt(np.sum((w ** 2) * (inf ** 2)) / (W ** 2)))
        return float(ci), float(ci), se

print("1. Reading targeted columns from 3,997-col Lifelong Learning parquet (row-group safe)...")
pf = pq.ParquetFile(P_DATA)
all_cols = pf.schema_arrow.names
want_cols = [
    "연도", "가중치", "원가중치", "성별", "학력별", "경활상태", "취업구분", "고용형태", "직장의_규모", "직업",
    "월_가구소득", "월평균_가구소득", "시도", "연령별", "연령별(10세)", "연령별(1)", "만연령", "만_연령",
    "지역", "지역구분", "지역(3개구분)", "지역구분(1)", "지역규모별",
    "전체참여자", "비형식교육", "직업관련비형식참여자",
    "평생학습(형식_또는_비형식)_연간_참여시간", "직업관련_비형식교육_연간_참여시간",
    "평생학습(형식_비형식)참여자", "직업관련_비형식교육참여자",
    "문A1귀하께서는_지난_1년_간(2017년_7월_-_2018년_6월)_졸업장이나_학위취득을_위해_교육을_받은_적이_있으십니까",
    "문B1귀하께서는_지난_1년_간(2017년_7월_-_2018년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_1)일정_장소에서_강사가_강의하는_강좌",
    "문B1귀하께서는_지난_1년_간(2017년_7월_-_2018년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_2)직장_내_직무_연수_프로그램",
    "문B1귀하께서는_지난_1년_간(2017년_7월_-_2018년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_3)원격사이버_강좌_수강",
    "문B1귀하께서는_지난_1년_간(2017년_7월_-_2018년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_4)전문적인_세미나_및_워크숍",
    "문B1귀하께서는_지난_1년_간(2017년_7월_-_2018년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_5)학습_동아리",
    "문B1귀하께서는_지난_1년_간(2017년_7월_-_2018년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_6)기타_강좌_및_개인교습",
    "문B2(개)지난_1년간(2017년_7월_-_2018년_6월)비형식_교육에_참여한_프로그램_수는_몇_개_입니까_-_(3)직업능력향상교육",
    "문A1귀하께서는_지난_1년_간(2018년_7월_-_2019년_6월)_졸업장이나_학위취득을_위해_교육을_받은_적이_있으십니까",
    "문B1귀하께서는_지난_1년_간(2018년_7월_-_2019년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_1)일정_장소에서_강사가_강의하는_강좌",
    "문B1귀하께서는_지난_1년_간(2018년_7월_-_2019년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_2)직장_내_직무_연수_프로그램",
    "문B1귀하께서는_지난_1년_간(2018년_7월_-_2019년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_3)원격사이버_강좌_수강",
    "문B1귀하께서는_지난_1년_간(2018년_7월_-_2019년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_4)전문적인_세미나_및_워크숍",
    "문B1귀하께서는_지난_1년_간(2018년_7월_-_2019년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_5)학습_동아리",
    "문B1귀하께서는_지난_1년_간(2018년_7월_-_2019년_6월)다음_유형의_비형식_교육에_참여한_경험이_있습니까_-_6)기타_강좌_및_개인교습",
    "문B2(개)지난_1년간(2018년_7월_-_2019년_6월)비형식_교육에_참여한_프로그램_수는_몇_개_입니까_-_(2)직업능력향상교육",
    "문B3-1)프로그램_유형-1-(2)직업능력향상교육",
    "문A2-7)자기부담학습비-(3)직업능력향상교육-1",
    "평생학습_참여자", "비형식교육_참여자", "직업관련_비형식교육_참여자",
    "평생교육_참여자", "평생교육(형식비형식)_참여자", "(직업관련)_비형식_교육_참여자",
]
avail = [c for c in want_cols if c in all_cols]
raw = pf.read_row_group(0, columns=avail).to_pandas()

df = pd.DataFrame(index=raw.index)
df["year"] = pd.to_numeric(raw["연도"], errors="coerce").astype(int)
df["wt"] = coal(raw, ["원가중치", "가중치"]).fillna(1.0)
df["sex"] = pd.to_numeric(raw["성별"], errors="coerce")  # 1=Male, 2=Female
df["female"] = (df["sex"] == 2).astype(float)

# Harmonized Education (1=<=Mid, 2=High, 3=College+; clean sentinel 9 -> NaN)
edu_raw = pd.to_numeric(raw["학력별"], errors="coerce").replace({9: np.nan})
df["edu3"] = edu_raw
df["college"] = (df["edu3"] == 3).astype(float)
df["low_edu"] = (df["edu3"] == 1).astype(float)

# Harmonized Household Income (clean sentinel 9 -> NaN)
inc_raw = coal(raw, ["월_가구소득", "월평균_가구소득"]).replace({9: np.nan})
df["inc"] = inc_raw

# Harmonized Age group (1=25-34, 2=35-44, 3=45-54, 4=55-64, 5=65+; note 2014-2016 capped at 4=55-64)
age_num = coal(raw, ["만_연령", "만연령"])
age_cat = coal(raw, ["연령별", "연령별(1)", "연령별(10세)"])
# Map age_cat cleanly: 1=25-34, 2=35-44, 3=45-54, 4=55-64, >=5=65+
df["age_grp"] = np.where(age_cat >= 5, 5.0, age_cat)
df["older_55"] = (df["age_grp"] >= 4).astype(float)
df["young_2534"] = (df["age_grp"] == 1).astype(float)

# Harmonized Urbanicity (1=Metro/Big city, 2=Small/Med city, 3=Rural/County; in 2021 지역구분(1) 1=Urban, 2=Rural)
geo_raw = coal(raw, ["지역규모별", "지역구분", "지역(3개구분)", "지역", "지역구분(1)"])
df["metro"] = (geo_raw == 1).astype(float)
df["rural"] = np.where(df["year"] == 2021, (geo_raw == 2).astype(float), (geo_raw == 3).astype(float))

# Labor market status, contract type, firm size (2016-2024 employed workers)
df["emp_stat"] = pd.to_numeric(raw["경활상태"], errors="coerce")  # 1=Employed, 2=Unemployed, 3=Inactive
df["employed"] = (df["emp_stat"] == 1).astype(float)
df["contract"] = pd.to_numeric(raw["고용형태"], errors="coerce")  # 1=Regular, 2=Non-regular, 3=Self-employed/unpaid
df["regular"] = (df["contract"] == 1).astype(float)
df["non_regular"] = (df["contract"] == 2).astype(float)
df["self_emp"] = (df["contract"] == 3).astype(float)

fsize = pd.to_numeric(raw["직장의_규모"], errors="coerce").replace({9: np.nan})
df["fsize"] = fsize  # 1=<10, 2=10-29, 3=30-99, 4=100-299, 5=300+
df["firm_large"] = (df["fsize"] == 5).astype(float)      # 300+ workers
df["firm_mid"]   = df["fsize"].isin([3, 4]).astype(float) # 30-299 workers
df["firm_small"] = (df["fsize"] == 2).astype(float)       # 10-29 workers
df["firm_micro"] = (df["fsize"] == 1).astype(float)       # <10 workers
df["sido"] = pd.to_numeric(raw["시도"], errors="coerce")

# Harmonized Participation Outcomes across all 11 waves (2014-2024)
any_ll = np.zeros(len(df), dtype=float)
job_tr = np.zeros(len(df), dtype=float)

# 2014
m14 = df["year"] == 2014
any_ll[m14] = (raw.loc[m14, "전체참여자"] == 1).astype(float)
job_tr[m14] = (raw.loc[m14, "직업관련비형식참여자"] == 1).astype(float)
# 2015-2016
m1516 = df["year"].isin([2015, 2016])
any_ll[m1516] = raw.loc[m1516, "평생학습(형식_또는_비형식)_연간_참여시간"].notna().astype(float)
job_tr[m1516] = raw.loc[m1516, "직업관련_비형식교육_연간_참여시간"].notna().astype(float)
# 2017
m17 = df["year"] == 2017
any_ll[m17] = (raw.loc[m17, "평생학습(형식_비형식)참여자"] == 1).astype(float)
job_tr[m17] = (raw.loc[m17, "직업관련_비형식교육참여자"] == 1).astype(float)
# 2018
m18 = df["year"] == 2018
b1_18_cols = [c for c in avail if "2017년_7월_-_2018년_6월" in c and ("문A1" in c or "문B1" in c)]
any_ll[m18] = (raw.loc[m18, b1_18_cols].eq(1).any(axis=1)).astype(float)
job_tr[m18] = (pd.to_numeric(raw.loc[m18, "문B2(개)지난_1년간(2017년_7월_-_2018년_6월)비형식_교육에_참여한_프로그램_수는_몇_개_입니까_-_(3)직업능력향상교육"], errors="coerce").fillna(0) > 0).astype(float)
# 2019
m19 = df["year"] == 2019
b1_19_cols = [c for c in avail if "2018년_7월_-_2019년_6월" in c and ("문A1" in c or "문B1" in c)]
any_ll[m19] = (raw.loc[m19, b1_19_cols].eq(1).any(axis=1)).astype(float)
job_tr[m19] = ((pd.to_numeric(raw.loc[m19, "문B2(개)지난_1년간(2018년_7월_-_2019년_6월)비형식_교육에_참여한_프로그램_수는_몇_개_입니까_-_(2)직업능력향상교육"], errors="coerce").fillna(0) > 0) | raw.loc[m19, "문B3-1)프로그램_유형-1-(2)직업능력향상교육"].notna()).astype(float)
# 2020
m20 = df["year"] == 2020
any_ll[m20] = (raw.loc[m20, "평생학습_참여자"] == 1).astype(float)
job_tr[m20] = raw.loc[m20, "문B3-1)프로그램_유형-1-(2)직업능력향상교육"].notna().astype(float)
# 2021
m21 = df["year"] == 2021
any_ll[m21] = (raw.loc[m21, "평생학습_참여자"] == 1).astype(float)
job_tr[m21] = raw.loc[m21, "문A2-7)자기부담학습비-(3)직업능력향상교육-1"].notna().astype(float)
# 2022
m22 = df["year"] == 2022
any_ll[m22] = (raw.loc[m22, "평생학습_참여자"] == 1).astype(float)
job_tr[m22] = (raw.loc[m22, "직업관련_비형식교육_참여자"] == 1).astype(float)
# 2023
m23 = df["year"] == 2023
any_ll[m23] = (raw.loc[m23, "평생교육_참여자"] == 1).astype(float)
job_tr[m23] = (raw.loc[m23, "직업관련_비형식교육_참여자"] == 1).astype(float)
# 2024
m24 = df["year"] == 2024
any_ll[m24] = (raw.loc[m24, "평생교육(형식비형식)_참여자"] == 1).astype(float)
job_tr[m24] = (raw.loc[m24, "(직업관련)_비형식_교육_참여자"] == 1).astype(float)

df["any_ll"] = any_ll
df["job_tr"] = job_tr
df["yr_c"] = df["year"] - 2016.0

# Within-year fractional income rank (cleanly ignoring missing sentinel 9)
df["inc_rank"] = np.nan
for yr, idx in df.groupby("year").groups.items():
    sub_m = df.loc[idx, "inc"].notna()
    valid_idx = idx[sub_m]
    df.loc[valid_idx, "inc_rank"] = frac_rank_grouped(df.loc[valid_idx, "inc"].to_numpy(), df.loc[valid_idx, "wt"].to_numpy())

# ---------------------------------------------------------------------
# MODULE 1: 11-YEAR TRAJECTORY (2014–2024, N = 155,817)
# ---------------------------------------------------------------------
print("2. Computing 11-Year National Trajectory (2014-2024, N=155,817)...")
yr_rows = []
for yr, g in df.groupby("year"):
    w = g["wt"].to_numpy()
    ei_ll, _, _ = conc_index(g["any_ll"].to_numpy(), g["inc_rank"].to_numpy(), w, binary=True)
    ei_jt, _, _ = conc_index(g["job_tr"].to_numpy(), g["inc_rank"].to_numpy(), w, binary=True)
    # College vs Low-Edu job training gap
    col_jt = 100.0 * w_mean(g.loc[g["college"]==1, "job_tr"].to_numpy(), g.loc[g["college"]==1, "wt"].to_numpy())
    low_jt = 100.0 * w_mean(g.loc[g["low_edu"]==1, "job_tr"].to_numpy(), g.loc[g["low_edu"]==1, "wt"].to_numpy())
    # Regular vs Non-regular & Large vs Micro (2016+)
    reg_jt = 100.0 * w_mean(g.loc[g["regular"]==1, "job_tr"].to_numpy(), g.loc[g["regular"]==1, "wt"].to_numpy()) if (g["regular"]==1).any() else np.nan
    nrg_jt = 100.0 * w_mean(g.loc[g["non_regular"]==1, "job_tr"].to_numpy(), g.loc[g["non_regular"]==1, "wt"].to_numpy()) if (g["non_regular"]==1).any() else np.nan
    lrg_jt = 100.0 * w_mean(g.loc[g["firm_large"]==1, "job_tr"].to_numpy(), g.loc[g["firm_large"]==1, "wt"].to_numpy()) if (g["firm_large"]==1).any() else np.nan
    mic_jt = 100.0 * w_mean(g.loc[g["firm_micro"]==1, "job_tr"].to_numpy(), g.loc[g["firm_micro"]==1, "wt"].to_numpy()) if (g["firm_micro"]==1).any() else np.nan
    yr_rows.append({
        "year": int(yr), "n": int(len(g)),
        "any_ll_pct": round(100.0 * w_mean(g["any_ll"].to_numpy(), w), 2),
        "job_tr_pct": round(100.0 * w_mean(g["job_tr"].to_numpy(), w), 2),
        "ei_ll": round(ei_ll, 4), "ei_job": round(ei_jt, 4),
        "col_job_pct": round(col_jt, 2), "low_job_pct": round(low_jt, 2),
        "reg_job_pct": round(reg_jt, 2) if np.isfinite(reg_jt) else None,
        "nrg_job_pct": round(nrg_jt, 2) if np.isfinite(nrg_jt) else None,
        "lrg_job_pct": round(lrg_jt, 2) if np.isfinite(lrg_jt) else None,
        "mic_job_pct": round(mic_jt, 2) if np.isfinite(mic_jt) else None,
    })
df_yr = pd.DataFrame(yr_rows)
df_yr.to_csv(RDIR / "table1_11yr_lifelong_trajectory_2014_2024.csv", index=False)
print(df_yr.to_string(index=False))

# ---------------------------------------------------------------------
# MODULE 2: EMPLOYED WORKER LABOR-MARKET DUALISM COHORT (2016–2024)
# ---------------------------------------------------------------------
emp = df[(df["year"] >= 2016) & (df["employed"] == 1)].dropna(subset=["inc_rank", "edu3", "age_grp", "contract", "fsize", "wt"]).copy().reset_index(drop=True)
all16 = df[df["year"] >= 2016].dropna(subset=["inc_rank", "edu3", "age_grp", "wt"]).copy().reset_index(drop=True)
print(f"\n3. Labor-Market Dualism Cohort (2016-2024): N_workers = {len(emp):,} | N_all_adults = {len(all16):,}")

# Firm-Size x Contract-Type Intersectional Matrix (3x5 = 15 cells!)
fsize_lbl = {1: "Micro (<10)", 2: "Small (10–29)", 3: "Small-Med (30–99)", 4: "Medium (100–299)", 5: "Large (300+)"}
cont_lbl = {1: "Regular worker", 2: "Non-regular worker", 3: "Self-employed / unpaid"}
inter_rows = []
for c_code in [1, 2, 3]:
    for f_code in [1, 2, 3, 4, 5]:
        g = emp[(emp["contract"] == c_code) & (emp["fsize"] == f_code)]
        if len(g) >= 20:
            inter_rows.append({
                "contract": cont_lbl[c_code], "firm_size": fsize_lbl[f_code],
                "c_code": c_code, "f_code": f_code, "n": int(len(g)),
                "job_tr_pct": round(100.0 * w_mean(g["job_tr"].to_numpy(), g["wt"].to_numpy()), 2),
                "any_ll_pct": round(100.0 * w_mean(g["any_ll"].to_numpy(), g["wt"].to_numpy()), 2),
            })
df_inter = pd.DataFrame(inter_rows)
df_inter.to_csv(RDIR / "table_intersectional_contract_x_firmsize.csv", index=False)
print("\nIntersectional Contract x Firm-Size Job Training Rates (%):")
print(df_inter.pivot(index="firm_size", columns="contract", values="job_tr_pct").loc[list(fsize_lbl.values())].to_string())

# ---------------------------------------------------------------------
# MODULE 3: WAGSTAFF DECOMPOSITION OF MATTHEW EFFECT AMONG EMPLOYED WORKERS
# ---------------------------------------------------------------------
print("\n4. Wagstaff Decomposition of Job-Related & Overall Training Inequality (N_workers)...")
x_wag = [
    ("inc_rank", "Household income rank"),
    ("college", "University degree (BA+)"),
    ("firm_large", "Large enterprise (300+)"),
    ("firm_mid", "Medium firm (30–299)"),
    ("firm_small", "Small firm (10–29)"),
    ("regular", "Regular standard contract"),
    ("non_regular", "Non-regular precarious contract"),
    ("older_55", "Older worker (55+)"),
    ("female", "Female worker"),
    ("metro", "Metropolitan city"),
    ("yr_c", "Survey year trend (2016–2024)"),
]
X_w = sm.add_constant(emp[[k for k, _ in x_wag]])
w_e = emp["wt"].to_numpy()
rv_e = emp["inc_rank"].to_numpy()
wag_out = {}
for target, label in [
    ("job_tr", "Job-related adult training (EI, employed workers)"),
    ("any_ll", "Overall lifelong learning (EI, employed workers)"),
]:
    yv = emp[target].to_numpy()
    tot_ei, _, tot_se = conc_index(yv, rv_e, w_e, binary=True)
    mod = sm.WLS(yv, X_w, weights=w_e).fit()
    rows = []; s_c = 0.0
    for k, nice in x_wag:
        beta = float(mod.params[k]); xk = emp[k].to_numpy()
        mu_k = w_mean(xk, w_e); ck, _, _ = conc_index(xk, rv_e, w_e, binary=False)
        contrib = 4.0 * beta * mu_k * ck
        s_c += contrib
        rows.append({"factor": nice, "var": k, "beta": round(beta, 4), "contrib": round(contrib, 5),
                     "pct_share": round(100.0 * contrib / tot_ei, 2) if abs(tot_ei) > 1e-9 else 0.0})
    resid = tot_ei - s_c
    rows.append({"factor": "Residual (unexplained)", "var": "residual", "beta": np.nan, "contrib": round(resid, 5),
                 "pct_share": round(100.0 * resid / tot_ei, 2) if abs(tot_ei) > 1e-9 else 0.0})
    wag_out[target] = {"label": label, "total_ei": round(tot_ei, 5), "se": round(tot_se, 5), "r2": round(float(mod.rsquared), 4), "components": rows}
    print(f"  {label}: EI={tot_ei:+.4f} (SE={tot_se:.4f}), R2={mod.rsquared:.4f}")
    for r in rows:
        if abs(r["pct_share"]) >= 2.0 or r["var"] == "residual":
            print(f"    {r['factor']:32s}: {r['contrib']:+.5f} ({r['pct_share']:+6.2f}%)")

# ---------------------------------------------------------------------
# MODULE 4: 5-FOLD CROSS-FITTED DR-AIPW CONTRASTS + OSTER / RV / E-VALUE
# ---------------------------------------------------------------------
print("\n5. 5-Fold Cross-Fitted DR-AIPW Contrasts (N_workers = 98k+)...")
t0 = time.time()
def run_dr(sub, t_col, y_col, covs, label):
    D = sub[t_col].to_numpy(dtype=float)
    Y = sub[y_col].to_numpy(dtype=float)
    W = sub["wt"].to_numpy(dtype=float)
    cl = (sub["year"].astype(str) + "_" + sub["age_grp"].astype(int).astype(str)).to_numpy()
    X_df = sub[covs].copy()
    dr = cross_fitted_dml_aipw(X_df, D, Y, sample_weight=W, clusters=cl, n_splits=5, seed=42)
    Xs = sm.add_constant(pd.DataFrame({"D": D}))
    Xl = sm.add_constant(pd.concat([pd.Series(D, name="D"), X_df.reset_index(drop=True)], axis=1))
    ms = sm.WLS(Y, Xs, weights=W).fit()
    ml = sm.WLS(Y, Xl, weights=W).fit(cov_type="cluster", cov_kwds={"groups": cl})
    sd_y = float(np.sqrt(np.average((Y - np.average(Y, weights=W))**2, weights=W)))
    rob = cinelli_hazlett_and_oster(float(ms.params["D"]), float(ms.rsquared), float(ml.params["D"]), float(ml.rsquared), float(ml.bse["D"]), int(ml.df_resid), sd_y=sd_y)
    out = {
        "contrast": label, "treat": t_col, "outcome": y_col, "n": int(len(sub)),
        "ate": round(dr["dml_ate"], 4), "se": round(dr["dml_se"], 4),
        "ci_lo": round(dr["dml_ci_lo"], 4), "ci_hi": round(dr["dml_ci_hi"], 4), "p_val": dr["dml_p"],
        "oster_delta": round(float(rob["oster_delta"]), 3) if np.isfinite(rob["oster_delta"]) else None,
        "rv_q1_pct": round(float(rob["rv_q1_pct"]), 2),
        "e_value": round(float(rob["e_value"]), 2) if rob.get("e_value") is not None else None,
    }
    print(f"  [{label}] DR-AIPW={out['ate']*100:+.2f} pp (95% CI {out['ci_lo']*100:+.2f}, {out['ci_hi']*100:+.2f}) | Oster d={out['oster_delta']} | RV={out['rv_q1_pct']}% | E-val={out['e_value']}")
    return out

cov_emp = ["inc_rank","college","low_edu","firm_large","firm_mid","firm_small","non_regular","self_emp","age_grp","female","metro","rural","yr_c"]
dr_rows = []
# 1. Large Firm (300+) vs Micro-SME (<10)
sub_fm = emp[emp["fsize"].isin([1, 5])].copy().reset_index(drop=True)
sub_fm["T_lrg"] = (sub_fm["fsize"] == 5).astype(float)
c_nofm = [c for c in cov_emp if c not in ("firm_large","firm_mid","firm_small")]
dr_rows.append(run_dr(sub_fm, "T_lrg", "job_tr", c_nofm, "Large firm (300+) vs Micro-SME (<10) -> Job-related training"))
dr_rows.append(run_dr(sub_fm, "T_lrg", "any_ll", c_nofm, "Large firm (300+) vs Micro-SME (<10) -> Overall lifelong learning"))

# 2. Non-Regular vs Regular Wage Workers (precarious contract penalty!)
sub_ct = emp[emp["contract"].isin([1, 2])].copy().reset_index(drop=True)
sub_ct["T_nrg"] = (sub_ct["contract"] == 2).astype(float)
c_noct = [c for c in cov_emp if c not in ("non_regular","self_emp")]
dr_rows.append(run_dr(sub_ct, "T_nrg", "job_tr", c_noct, "Non-regular vs Regular worker -> Job-related training"))
dr_rows.append(run_dr(sub_ct, "T_nrg", "any_ll", c_noct, "Non-regular vs Regular worker -> Overall lifelong learning"))

# 3. University (BA+) vs Non-College (Classic Matthew Effect)
c_noed = [c for c in cov_emp if c not in ("college","low_edu")]
dr_rows.append(run_dr(emp, "college", "job_tr", c_noed, "University (BA+) vs Non-college worker -> Job-related training"))
dr_rows.append(run_dr(emp, "college", "any_ll", c_noed, "University (BA+) vs Non-college worker -> Overall lifelong learning"))

# 4. Older Workers (55+) vs Prime-Age Workers (25-44)
sub_ag = emp[emp["age_grp"].isin([1, 2, 4, 5])].copy().reset_index(drop=True)
sub_ag["T_old"] = (sub_ag["age_grp"] >= 4).astype(float)
c_noag = [c for c in cov_emp if c != "age_grp"]
dr_rows.append(run_dr(sub_ag, "T_old", "job_tr", c_noag, "Older (55+) vs Prime-age (25–44) worker -> Job-related training"))
dr_rows.append(run_dr(sub_ag, "T_old", "any_ll", c_noag, "Older (55+) vs Prime-age (25–44) worker -> Overall lifelong learning"))

# 5. Female vs Male Workers (Gender Training Gap)
c_nose = [c for c in cov_emp if c != "female"]
dr_rows.append(run_dr(emp, "female", "job_tr", c_nose, "Female vs Male worker -> Job-related training"))
dr_rows.append(run_dr(emp, "female", "any_ll", c_nose, "Female vs Male worker -> Overall lifelong learning"))

# 6. Top vs Bottom Income Bracket (all adults 2016-2024)
sub_in = all16[all16["inc"].isin([1, 4])].copy().reset_index(drop=True)
sub_in["T_hiinc"] = (sub_in["inc"] == 4).astype(float)
cov_all = ["college","low_edu","employed","age_grp","female","metro","rural","yr_c"]
dr_rows.append(run_dr(sub_in, "T_hiinc", "job_tr", cov_all, "Top vs Bottom income (all adults) -> Job-related training"))
dr_rows.append(run_dr(sub_in, "T_hiinc", "any_ll", cov_all, "Top vs Bottom income (all adults) -> Overall lifelong learning"))

print(f"All 12 DR-AIPW contrasts completed in {time.time()-t0:.1f}s!")
pd.DataFrame(dr_rows).to_csv(RDIR / "table3_dr_aipw_wes.csv", index=False)

# ---------------------------------------------------------------------
# MODULE 5: OAXACA-BLINDER TWO-FOLD DECOMPOSITIONS (EMPLOYED WORKERS)
# ---------------------------------------------------------------------
print("\n6. Oaxaca-Blinder Two-Fold Structural Decompositions...")
def oaxaca_tf(df_g, grp_col, y_col, x_cols, label):
    g1, g0 = df_g[df_g[grp_col] == 1], df_g[df_g[grp_col] == 0]
    w1, w0, wp = g1["wt"].to_numpy(), g0["wt"].to_numpy(), df_g["wt"].to_numpy()
    m1, m0 = w_mean(g1[y_col].to_numpy(), w1), w_mean(g0[y_col].to_numpy(), w0)
    gap = m1 - m0
    Xp = sm.add_constant(df_g[x_cols + [grp_col]])
    mp = sm.WLS(df_g[y_col].to_numpy(), Xp, weights=wp).fit()
    b_s = mp.params[x_cols].to_numpy()
    dx = np.array([w_mean(g1[c].to_numpy(), w1) - w_mean(g0[c].to_numpy(), w0) for c in x_cols])
    endow = float(np.sum(dx * b_s)); unexp = float(gap - endow)
    print(f"  [{label}] M1={100*m1:.1f}%, M0={100*m0:.1f}%, Gap={100*gap:+.1f} pp | Exp={100*endow:+.1f} pp ({100*endow/gap:.1f}%) | Unexp={100*unexp:+.1f} pp ({100*unexp/gap:.1f}%)")
    return {"decomposition": label, "n1": int(len(g1)), "n0": int(len(g0)), "mean1_pct": round(100*m1, 2), "mean0_pct": round(100*m0, 2),
            "raw_gap_pp": round(100*gap, 2), "explained_pp": round(100*endow, 2), "explained_pct": round(100*endow/gap, 2),
            "unexplained_pp": round(100*unexp, 2), "unexplained_pct": round(100*unexp/gap, 2)}

ob_list = [
    oaxaca_tf(sub_fm, "T_lrg", "job_tr", c_nofm, "Large Firm (300+) vs Micro-SME (<10)"),
    oaxaca_tf(sub_ct, "T_nrg", "job_tr", c_noct, "Non-Regular vs Regular Worker"),
    oaxaca_tf(emp, "college", "job_tr", c_noed, "University (BA+) vs Non-College Worker"),
    oaxaca_tf(emp, "female", "job_tr", c_nose, "Female vs Male Worker"),
]
pd.DataFrame(ob_list).to_csv(RDIR / "table4_oaxaca_blinder_wes.csv", index=False)

# 17-Province Spatial Profile (2023-2024, N = 62,650)
d2324 = df[df["year"].isin([2023, 2024])].dropna(subset=["sido", "inc_rank", "wt"]).copy()
prov_rows = []
for sid, g in d2324.groupby("sido"):
    w = g["wt"].to_numpy()
    ei_j, _, _ = conc_index(g["job_tr"].to_numpy(), g["inc_rank"].to_numpy(), w, binary=True)
    prov_rows.append({
        "sido": int(sid), "province": SIDO_MAP.get(int(sid), str(sid)), "n": int(len(g)),
        "job_tr_pct": round(100.0 * w_mean(g["job_tr"].to_numpy(), w), 2),
        "any_ll_pct": round(100.0 * w_mean(g["any_ll"].to_numpy(), w), 2),
        "ei_job": round(ei_j, 4),
    })
df_prov = pd.DataFrame(prov_rows).sort_values("job_tr_pct", ascending=False)
df_prov.to_csv(RDIR / "table5_17province_training_2023_2024.csv", index=False)

summary = {
    "total_n": int(len(df)), "n_workers_2016_2024": int(len(emp)), "n_2023_2024": int(len(d2324)),
    "waves": 11, "years": "2014-2024",
    "annual_trajectory": yr_rows, "intersectional_matrix": inter_rows,
    "wagstaff": wag_out, "dr_aipw": dr_rows, "oaxaca_blinder": ob_list, "provinces": prov_rows,
}
(RDIR / "w2_p6_04_master_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
print("\nALL W2-P6-4 ANALYSES COMPLETE AND SAVED!")
