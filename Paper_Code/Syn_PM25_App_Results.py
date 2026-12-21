#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: November 28, 2026

Description: Synthesize the bootstrap outputs of the PM2.5 CMR application
(PM25_App_TS.py, PM25_App_Tonly.py, and PM25_App_Full.py). Missing bootstrap
outputs are skipped and reported. If the output of task 1 is missing, the
corresponding setting is skipped, and its existing file in Syn_Results is left
unchanged. (The "T only" analysis does not use the integral estimator, so it
does not need to be rerun.)
"""

import pickle
from Check_Missing_Jobs import ArrayString, CollectOutputs

#=======================================================================================#

B = 1000
# Regress Y on T and spatial locations ("TS") or all covariates ("Full")
for setting in ["TS", "Full"]:
    out = CollectOutputs('./Results_New/PM25_App_'+setting+'_Bootstrap_{}_new_bw.dat', B, n_first=4)
    if out is None:
        print("ERROR: "+setting+": the output of task 1 is missing; skipped.")
        continue
    (theta_est, m_est, Y_RA, Y_RA_deriv), \
    (theta_est_boot_arr, m_est_boot_arr, Y_RA_boot_arr, Y_RA_deriv_boot_arr), missing = out
    if len(missing) > 0:
        print(setting+": "+str(len(missing))+" missing tasks: "+ArrayString(missing))
    with open('./Syn_Results/PM25_App_'+setting+'_new_bw.dat', "wb") as file:
        pickle.dump([theta_est, m_est, Y_RA, Y_RA_deriv,
                     theta_est_boot_arr, m_est_boot_arr, Y_RA_deriv_boot_arr, Y_RA_boot_arr], file)

# Regress Y on T only (every output also contains the estimates on the original data)
out = CollectOutputs('./Results_New/PM25_App_Tonly_Bootstrap_{}_new_bw.dat', B, n_first=2, first_in_all=True)
if out is None:
    print("Tonly: outputs not found; the existing file in Syn_Results is kept.")
else:
    (theta_est2, m_est2), (theta_est_boot_arr2, m_est_boot_arr2), missing = out
    if len(missing) > 0:
        print("Tonly: "+str(len(missing))+" missing tasks: "+ArrayString(missing))
    with open('./Syn_Results/PM25_App_Tonly_new_bw.dat', "wb") as file:
        pickle.dump([theta_est2, m_est2, theta_est_boot_arr2, m_est_boot_arr2], file)
