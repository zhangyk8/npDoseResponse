#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: December 8, 2026

Description: Synthesize the outputs of the Monte Carlo coverage study
(Coverage_Study.py) into a table of empirical coverage rates (with Monte Carlo
standard errors) and average widths, and the rows of Table 1 in the paper in LaTeX
(Syn_Results/Coverage_Table.tex). Missing replicates are skipped and reported.
"""

import numpy as np
import pandas as pd
import pickle
from Check_Missing_Jobs import ArrayString

#=======================================================================================#

R = 500
rows = []
for model in ["band_quad", "band_sine", "single_sine"]:
    for n in [500, 1000, 2000]:
        res_lst = []
        missing = []
        for r in range(1, R+1):
            try:
                with open('./Results_New/Coverage_'+model+'_n'+str(n)+'_'+str(r)+'.dat', "rb") as file:
                    res_lst.append(pickle.load(file))
            except FileNotFoundError:
                missing.append(r)
        if len(res_lst) == 0:
            continue
        if len(missing) > 0:
            print(model+", n="+str(n)+": "+str(len(missing))+" missing replicates: "+ArrayString(missing))
        for bw in ["rot", "under"]:
            res = [rr[bw] for rr in res_lst]
            R_eff = len(res)
            cov_m_u = np.mean([rr["cover_m_unif"] for rr in res])
            cov_th_u = np.mean([rr["cover_theta_unif"] for rr in res])
            rows.append({"model": model, "n": n, "bandwidth": bw, "replicates": R_eff,
                         "m_uniform_cov": cov_m_u,
                         "m_uniform_cov_se": np.sqrt(cov_m_u*(1-cov_m_u)/R_eff),
                         "theta_uniform_cov": cov_th_u,
                         "theta_uniform_cov_se": np.sqrt(cov_th_u*(1-cov_th_u)/R_eff),
                         # Pointwise coverage averaged over the evaluation points
                         "m_pointwise_cov": np.mean([rr["cover_m_pt"] for rr in res]),
                         "theta_pointwise_cov": np.mean([rr["cover_theta_pt"] for rr in res]),
                         # Smallest pointwise coverage over the evaluation points
                         "m_pointwise_cov_min": np.min(np.mean([rr["cover_m_pt"] for rr in res], axis=0)),
                         "theta_pointwise_cov_min": np.min(np.mean([rr["cover_theta_pt"] for rr in res], axis=0)),
                         "m_uniform_width": np.mean([rr["width_m_unif"] for rr in res]),
                         "theta_uniform_width": np.mean([rr["width_theta_unif"] for rr in res]),
                         "m_pointwise_width": np.mean([rr["width_m_pt"] for rr in res]),
                         "theta_pointwise_width": np.mean([rr["width_theta_pt"] for rr in res]),
                         "h": np.mean([rr["h"] for rr in res]), "h_bar": np.mean([rr["h_bar"] for rr in res])})

tab = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(tab.round(3).to_string(index=False))
tab.to_csv('./Syn_Results/Coverage_Summary.csv', index=False)

# Rows of Table 1 in the paper (uniform coverage and average widths of the uniform bands)
names = {"band_quad": "Band-quadratic", "band_sine": "Band-sine", "single_sine": "Single-sine"}
lines = []
for model in names:
    for n in [500, 1000, 2000]:
        rr = tab[(tab.model == model) & (tab.n == n)].set_index("bandwidth")
        if not {"rot", "under"} <= set(rr.index):
            continue
        cells = []
        for bw in ["rot", "under"]:
            r = rr.loc[bw]
            cells += ["%.3f" % r.m_uniform_cov, "%.3f" % r.theta_uniform_cov,
                      "%.2f" % r.m_uniform_width, "%.2f" % r.theta_uniform_width]
        lines.append("\t\t" + (names[model] if n == 500 else "") + " & " + str(n) + " & " + " & ".join(cells) + " \\\\")
    lines.append("\t\t\\hline")
max_se = max(tab.m_uniform_cov_se.max(), tab.theta_uniform_cov_se.max())
with open('./Syn_Results/Coverage_Table.tex', "w") as file:
    file.write("%% Largest Monte Carlo standard error of the coverage rates: %.3f\n" % max_se)
    file.write("\n".join(lines) + "\n")
print("\nLaTeX rows of Table 1 written to ./Syn_Results/Coverage_Table.tex (largest MC standard error: %.3f)" % max_se)
