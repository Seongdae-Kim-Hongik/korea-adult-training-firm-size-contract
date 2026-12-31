#!/usr/bin/env python3
"""
Generate 4 publication-grade 300-DPI PNG Figures for W2-P6-4 (Work, Employment and Society)
Zero-overlap layout discipline enforced per Playbook 52.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RDIR = Path("results")
FDIR = Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
FDIR.mkdir(parents=True, exist_ok=True)

res = json.loads((RDIR / "w2_p6_04_master_results.json").read_text(encoding="utf-8"))
df_yr = pd.DataFrame(res["annual_trajectory"])
df_in = pd.DataFrame(res["intersectional_matrix"])
df_dr = pd.DataFrame(res["dr_aipw"])
df_ob = pd.DataFrame(res["oaxaca_blinder"])
df_pr = pd.DataFrame(res["provinces"]).sort_values("job_tr_pct", ascending=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.4, "axes.titlesize": 10.4,
    "axes.titleweight": "bold", "axes.labelsize": 9.3, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.22,
    "grid.linestyle": "--", "figure.facecolor": "white", "axes.facecolor": "white",
})
NAVY, TEAL, CRIMSON, AMBER, SLATE, PURPLE = "#1B365D", "#007A87", "#B22222", "#D97706", "#475569", "#6D28D9"

# =========================================================================
# FIGURE 1: 11-Year Trajectory (2014-2024, N=155,817)
# Panel A: Firm-Size & Contract-Type Job-Training Chasm (2016-2024)
# Panel B: Overall vs Job-Related Training & Matthew Effect Erreygers CI
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)
d16 = df_yr[df_yr["year"] >= 2016]
y16 = d16["year"].to_numpy()

ax1.axvspan(2019.6, 2021.4, color="#DBEAFE", alpha=0.45, zorder=0)
ax1.plot(y16, d16["lrg_job_pct"], color=NAVY, lw=2.4, marker="o", ms=5.0, label="Large enterprise (300+ workers)")
ax1.plot(y16, d16["reg_job_pct"], color=TEAL, lw=2.2, marker="s", ms=4.8, label="Regular workers (all firms)")
ax1.plot(y16, d16["mic_job_pct"], color=AMBER, lw=2.1, ls="--", marker="^", ms=4.8, label="Micro firms (<10 workers)")
ax1.plot(y16, d16["nrg_job_pct"], color=CRIMSON, lw=2.2, ls="-.", marker="D", ms=4.6, label="Non-regular workers")
ax1.fill_between(y16, d16["mic_job_pct"], d16["lrg_job_pct"], color=NAVY, alpha=0.07)

ax1.text(2020.5, 65.5, "COVID-19\n(2020–21)", ha="center", va="top", fontsize=7.9, color="#1D4ED8", fontweight="bold")
ax1.annotate(f"{d16['lrg_job_pct'].iloc[-1]:.1f}%", xy=(2024, d16["lrg_job_pct"].iloc[-1]), xytext=(2024.18, d16["lrg_job_pct"].iloc[-1]), fontsize=8.1, fontweight="bold", color=NAVY, va="center")
ax1.annotate(f"{d16['reg_job_pct'].iloc[-1]:.1f}%", xy=(2024, d16["reg_job_pct"].iloc[-1]), xytext=(2024.18, d16["reg_job_pct"].iloc[-1]), fontsize=8.1, fontweight="bold", color=TEAL, va="center")
ax1.annotate(f"{d16['nrg_job_pct'].iloc[-1]:.1f}%", xy=(2024, d16["nrg_job_pct"].iloc[-1]), xytext=(2024.18, d16["nrg_job_pct"].iloc[-1]+1.2), fontsize=8.1, fontweight="bold", color=CRIMSON, va="center")

ax1.set_title("A. Job-Related Training by Firm Size and Contract (2016–2024)", pad=10, loc="left")
ax1.set_xlabel("Survey Year")
ax1.set_ylabel("Job-Related Training Participation (%)")
ax1.set_xlim(2015.6, 2025.2)
ax1.set_ylim(4, 68)
ax1.set_xticks(y16)
ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.8)

# Panel B: 11-Year National Rates & Pro-Rich Concentration (EI)
yrs = df_yr["year"].to_numpy()
ax2.axvspan(2019.6, 2021.4, color="#DBEAFE", alpha=0.45, zorder=0)
l1, = ax2.plot(yrs, df_yr["any_ll_pct"], color=NAVY, lw=2.3, marker="o", ms=4.8, label="Overall lifelong learning, % (left)")
l2, = ax2.plot(yrs, df_yr["job_tr_pct"], color=TEAL, lw=2.3, marker="s", ms=4.6, label="Job-related training, % (left)")
ax2.set_ylabel("Annual Participation Rate (%)", color=NAVY)
ax2.set_ylim(8, 52)
ax2.set_xlim(2013.6, 2024.6)
ax2.set_xticks(range(2014, 2025, 2))
ax2.set_xlabel("Survey Year")
ax2.set_title("B. Participation and Income-Related Concentration (2014–2024)", pad=10, loc="left")

ax2b = ax2.twinx()
ax2b.spines["top"].set_visible(False)
ax2b.spines["right"].set_color(CRIMSON)
ax2b.grid(False)
l3, = ax2b.plot(yrs, df_yr["ei_ll"], color=CRIMSON, lw=2.1, ls="--", marker="^", ms=4.5, label="Lifelong learning EI (right)")
l4, = ax2b.plot(yrs, df_yr["ei_job"], color=AMBER, lw=2.0, ls="-.", marker="D", ms=4.3, label="Job-related training EI (right)")
ax2b.set_ylabel("Erreygers Concentration Index (EI)", color=CRIMSON)
ax2b.tick_params(axis="y", colors=CRIMSON)
ax2b.set_ylim(0.0, 0.24)
ax2.legend([l1, l2, l3, l4], [l.get_label() for l in [l1, l2, l3, l4]], loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.6)

fig.tight_layout(rect=[0, 0, 1, 1])
fig.savefig(FDIR / "Fig1_11yr_Dualized_Upskilling_Trajectory.png", dpi=300)
plt.close(fig)

# =========================================================================
# FIGURE 2: Intersectional Double Penalty (Firm Size x Contract) + 17-Province Hierarchy
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.15, 1.0]})

f_order = ["Micro (<10)", "Small (10–29)", "Small-Med (30–99)", "Medium (100–299)", "Large (300+)"]
piv = df_in.pivot(index="firm_size", columns="contract", values="job_tr_pct").loc[f_order]
xf = np.arange(len(f_order))
w = 0.26
b_reg = ax1.bar(xf - w, piv["Regular worker"], width=w, color=NAVY, label="Regular worker")
b_slf = ax1.bar(xf,     piv["Self-employed / unpaid"], width=w, color=TEAL, label="Self-employed / unpaid")
b_nrg = ax1.bar(xf + w, piv["Non-regular worker"], width=w, color=CRIMSON, label="Non-regular worker")

for idx_b, (bars, col) in enumerate([(b_reg, NAVY), (b_slf, TEAL), (b_nrg, CRIMSON)]):
    for j_b, bar in enumerate(bars):
        v = bar.get_height()
        dx = -0.04 if (j_b == 1 and idx_b == 1) else (0.05 if (j_b == 1 and idx_b == 2) else 0.0)
        ax1.text(bar.get_x() + bar.get_width()/2 + dx, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)

ax1.annotate("47.9% vs. 9.4%\n(ratio 5.12)", xy=(4 - w, 48.0), xytext=(2.45, 52.0),
             arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1), fontsize=8.2, fontweight="bold", color=NAVY, ha="center",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#93C5FD"))

ax1.set_xticks(xf)
ax1.set_xticklabels(["Micro\n(<10)", "Small\n(10–29)", "Small-Med\n(30–99)", "Medium\n(100–299)", "Large\n(300+)"], fontsize=8.5)
ax1.set_ylim(0, 59)
ax1.set_ylabel("Job-Related Training Participation (%)")
ax1.set_title("A. Firm Size and Employment Contract (N = 99,434)", pad=10, loc="left")
ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.0)

# Panel B: 17-Province Job-Related Training Hierarchy (2023-2024, N = 62,650)
yp = np.arange(len(df_pr))
cols_p = [TEAL for p in df_pr["province"]]
ax2.barh(yp, df_pr["job_tr_pct"], height=0.64, color=cols_p, alpha=0.88)
for i, (_, r) in enumerate(df_pr.iterrows()):
    ax2.text(r["job_tr_pct"] + 0.4, i, f"{r['job_tr_pct']:.1f}%", va="center", ha="left", fontsize=7.6, fontweight="bold", color=cols_p[i])
ax2.set_yticks(yp)
ax2.set_yticklabels(df_pr["province"], fontsize=8.3)
ax2.set_xlim(0, 29.5)
ax2.set_xlabel("Job-Related Training Participation, % (2023–2024)")
ax2.set_title("B. Participation in 17 Provinces (2023–2024, N = 62,650)", pad=10, loc="left")

fig.tight_layout(rect=[0, 0, 1, 1])
fig.savefig(FDIR / "Fig2_Intersectional_DoublePenalty_and_Provinces.png", dpi=300)
plt.close(fig)

# =========================================================================
# FIGURE 3: 5-Fold Cross-Fitted DR-AIPW Contrasts (Job Training vs Overall Lifelong Learning)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

pairs = [
    ("Large firm (300+)\nvs. Micro firm (<10)", "Large firm (300+) vs Micro-SME (<10)"),
    ("University (BA+)\nvs. Non-college", "University (BA+) vs Non-college worker"),
    ("Top vs. Bottom\nincome (all adults)", "Top vs Bottom income (all adults)"),
    ("Female vs.\nMale worker", "Female vs Male worker"),
    ("Older (55+) vs.\nPrime-age (25–44)", "Older (55+) vs Prime-age (25–44) worker"),
    ("Non-regular vs.\nRegular worker", "Non-regular vs Regular worker"),
]
dr_m = {r["contrast"]: r for r in res["dr_aipw"]}
y_c = np.arange(len(pairs))
off = 0.16

ax1.axvline(0, color="#334155", lw=0.9, ls="--")
for i, (lbl, pfx) in enumerate(pairs):
    rj = dr_m[f"{pfx} -> Job-related training"]
    rl = dr_m[f"{pfx} -> Overall lifelong learning"]
    # Job training (NAVY)
    aj, loj, hij = rj["ate"]*100, rj["ci_lo"]*100, rj["ci_hi"]*100
    ax1.errorbar(aj, i - off, xerr=[[aj-loj], [hij-aj]], fmt="o", color=NAVY, ecolor=NAVY, elinewidth=2.0, capsize=3.5, ms=5.8, label="Job-related training" if i==0 else None)
    # Overall LL (TEAL)
    al, lol, hil = rl["ate"]*100, rl["ci_lo"]*100, rl["ci_hi"]*100
    ax1.errorbar(al, i + off, xerr=[[al-lol], [hil-al]], fmt="s", color=TEAL, ecolor=TEAL, elinewidth=2.0, capsize=3.5, ms=5.6, label="Overall lifelong learning" if i==0 else None)
    # Non-overlapping labels cleanly to right of upper CI cap (or left if negative)
    ax1.text(hij + 0.7, i - off, f"{0.0 if abs(aj)<0.05 else aj:+.1f} pp", va="center", ha="left", fontsize=7.6, fontweight="bold", color=NAVY)
    ax1.text(hil + 0.7, i + off, f"{al:+.1f} pp", va="center", ha="left", fontsize=7.6, fontweight="bold", color=TEAL)

ax1.set_yticks(y_c)
ax1.set_yticklabels([p[0] for p in pairs], fontsize=8.4)
ax1.invert_yaxis()
ax1.set_xlim(-13.5, 36.5)
ax1.set_xlabel("5-Fold Cross-Fitted DR-AIPW Estimate (Percentage Points)")
ax1.set_title("A. Adjusted Contrasts (DR-AIPW)", pad=10, loc="left")
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=8.0)

# Panel B: Oaxaca-Blinder Structural Decompositions (Job-Related Training)
ob_lbls = [
    f"Large Firm (300+)\nvs. Micro firm (<10)\n(Gap = {df_ob.iloc[0]['raw_gap_pp']:+.1f} pp)",
    f"Non-Regular vs.\nRegular Worker\n(Gap = {df_ob.iloc[1]['raw_gap_pp']:+.1f} pp)",
    f"University (BA+) vs.\nNon-College Worker\n(Gap = {df_ob.iloc[2]['raw_gap_pp']:+.1f} pp)",
    f"Female vs.\nMale Worker\n(Gap = {df_ob.iloc[3]['raw_gap_pp']:+.1f} pp)",
]
yo = np.arange(len(df_ob))
ep = df_ob["explained_pct"].to_numpy()
up = df_ob["unexplained_pct"].to_numpy()
ax2.barh(yo, ep, height=0.52, color=TEAL, label="Explained by observed characteristics (%)")
ax2.barh(yo, up, left=ep, height=0.52, color=CRIMSON, label="Unexplained (%)")
for i, (e, u) in enumerate(zip(ep, up)):
    ax2.text(e/2, i, f"{e:.1f}%", va="center", ha="center", color="white", fontsize=8.4, fontweight="bold")
    ax2.text(e + u/2, i, f"{u:.1f}%", va="center", ha="center", color="white", fontsize=8.4, fontweight="bold")
ax2.set_yticks(yo)
ax2.set_yticklabels(ob_lbls, fontsize=8.2)
ax2.set_ylim(4.15, -0.55)
ax2.set_xlim(0, 105)
ax2.set_xlabel("Share of Raw Job-Training Disparity (%)")
ax2.set_title("B. Oaxaca–Blinder Decompositions", pad=10, loc="left")
ax2.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", fontsize=7.9)

fig.tight_layout(rect=[0, 0, 1, 1])
fig.savefig(FDIR / "Fig3_DR_AIPW_and_Oaxaca_Blinder_Upskilling.png", dpi=300)
plt.close(fig)

# =========================================================================
# FIGURE 4: Wagstaff Decomposition of Pro-Rich Inequality + Robustness Bounds (E-value vs RV)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=300)

wj = {r["var"]: r["pct_share"] for r in res["wagstaff"]["job_tr"]["components"]}
wl = {r["var"]: r["pct_share"] for r in res["wagstaff"]["any_ll"]["components"]}
cats = [
    ("Firm size\n(300+ & 30–299)", "firm_net"),
    ("University degree\n(BA+)", "college"),
    ("Employment contract\n(Regular/Non-reg.)", "cont_net"),
    ("Household\nincome rank", "inc_rank"),
    ("Age, gender &\nmetro residence", "dem_net"),
]
def gw(d, k):
    if k == "firm_net": return d.get("firm_large",0) + d.get("firm_mid",0) + d.get("firm_small",0)
    if k == "cont_net": return d.get("regular",0) + d.get("non_regular",0)
    if k == "dem_net":  return d.get("older_55",0) + d.get("female",0) + d.get("metro",0) + d.get("yr_c",0)
    return d.get(k, 0)

yi = np.arange(len(cats))
bh = 0.34
vj = [gw(wj, k) for _, k in cats]
vl = [gw(wl, k) for _, k in cats]
ax1.axvline(0, color="#334155", lw=0.9)
b1 = ax1.barh(yi - bh/2, vj, height=bh, color=NAVY, label=f"Job-related training EI ({res['wagstaff']['job_tr']['total_ei']:+.3f})")
b2 = ax1.barh(yi + bh/2, vl, height=bh, color=TEAL, label=f"Overall lifelong learning EI ({res['wagstaff']['any_ll']['total_ei']:+.3f})")
for bars, col in [(b1, NAVY), (b2, TEAL)]:
    for bar in bars:
        v = bar.get_width()
        ha = "left" if v >= 0 else "right"
        off_x = 1.4 if v >= 0 else -1.4
        ax1.text(v + off_x, bar.get_y() + bar.get_height()/2, f"{v:+.1f}%", va="center", ha=ha, fontsize=7.9, fontweight="bold", color=col)
ax1.set_yticks(yi)
ax1.set_yticklabels([c[0] for c in cats], fontsize=8.5)
ax1.set_ylim(5.2, -0.55)
ax1.set_xlim(-38, 116)
ax1.set_xlabel("Explained Share of Income-Related Concentration (%)")
ax1.set_title("A. Wagstaff Decomposition", pad=10, loc="left")
ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.9)

# Panel B: Robustness Landscape (Cinelli-Hazlett RV % vs VanderWeele-Ding E-value)
rob_items = [
    ("Large firm → Job train", dr_m["Large firm (300+) vs Micro-SME (<10) -> Job-related training"], NAVY, (-40, 11), False),
    ("Large firm → Overall LL", dr_m["Large firm (300+) vs Micro-SME (<10) -> Overall lifelong learning"], NAVY, (-58, -18), False),
    ("BA+ → Overall LL", dr_m["University (BA+) vs Non-college worker -> Overall lifelong learning"], TEAL, (8, 5), False),
    ("Female → Overall LL", dr_m["Female vs Male worker -> Overall lifelong learning"], PURPLE, (16, -24), True),
    ("Non-reg → Job train", dr_m["Non-regular vs Regular worker -> Job-related training"], CRIMSON, (14, 18), True),
    ("BA+ → Job train", dr_m["University (BA+) vs Non-college worker -> Job-related training"], TEAL, (-72, 22), True),
    ("Income → Job train (null)", dr_m["Top vs Bottom income (all adults) -> Job-related training"], SLATE, (8, -5), False),
]
for lbl, r, col, xyoff, arr in rob_items:
    ax2.scatter(r["rv_q1_pct"], r["e_value"], color=col, s=75, zorder=3, edgecolors="white", lw=0.8)
    kw = dict(arrowprops=dict(arrowstyle="->", color=col, lw=0.9)) if arr else {}
    ax2.annotate(lbl, xy=(r["rv_q1_pct"], r["e_value"]), xytext=xyoff, textcoords="offset points",
                 fontsize=7.8, fontweight="bold", color=col, **kw)
ax2.axhline(1.5, color="#94A3B8", lw=0.9, ls=":")
ax2.axvline(2.5, color="#94A3B8", lw=0.9, ls=":")
ax2.set_xlim(0, 12.6)
ax2.set_ylim(1.0, 3.85)
ax2.set_xlabel("Cinelli–Hazlett Partial-R² Robustness Value, RV (%)")
ax2.set_ylabel("VanderWeele–Ding E-value (Standardized Scale)")
ax2.set_title("B. Sensitivity to Unobserved Confounding", pad=10, loc="left")

fig.tight_layout(rect=[0, 0, 1, 1])
fig.savefig(FDIR / "Fig4_Wagstaff_and_Robustness_Landscape.png", dpi=300)
plt.close(fig)
print("ALL 4 W2-P6-4 FIGURES GENERATED SUCCESSFULLY!")
