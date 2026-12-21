#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: November 28, 2026

Description: Synthesize the outputs from our simulation studies under the single
confounder, linear confounding, and nonlinear effect models. Missing bootstrap
outputs (e.g., from failed or timed-out array tasks) are skipped and reported.
If the output of task 1, which also contains the estimates on the original data,
is missing, the corresponding setting is skipped, and its existing file in
Syn_Results is left unchanged. (The GAM outputs are not affected by the changes
to the integral estimator, so they do not need to be rerun.)
"""

from Check_Missing_Jobs import ArrayString, CollectOutputs
import pickle

#=======================================================================================#

B = 1000
for model in ["Single_Conf", "Linear_Conf", "Nonlinear_Eff"]:
    for n in [500, 1000, 2000, 5000]:
        # Integral estimator, localized derivative estimator, and regression adjustment estimators
        out = CollectOutputs('./Results_New/'+model+'_Bootstrap_{}_new_bw_n'+str(n)+'.dat', B, n_first=4)
        if out is None:
            print("ERROR: "+model+", n="+str(n)+": the output of task 1 is missing; skipped.")
        else:
            (theta_est, m_est, Y_RA, Y_RA_deriv), \
            (theta_est_boot_arr, m_est_boot_arr, Y_RA_boot_arr, Y_RA_deriv_boot_arr), missing = out
            if len(missing) > 0:
                print(model+", n="+str(n)+": "+str(len(missing))+" missing tasks: "+ArrayString(missing))
            with open('./Syn_Results/'+model+'_new_bw_n'+str(n)+'.dat', "wb") as file:
                pickle.dump([theta_est, m_est, Y_RA, Y_RA_deriv,
                             theta_est_boot_arr, m_est_boot_arr, Y_RA_deriv_boot_arr, Y_RA_boot_arr], file)

        # GAM (only for the single confounder and nonlinear effect models)
        if model == "Linear_Conf":
            continue
        out = CollectOutputs('./Results_New/'+model+'_GAM_{}_n'+str(n)+'.dat', B, n_first=4)
        if out is None:
            print(model+", n="+str(n)+" (GAM): outputs not found; the existing file in Syn_Results is kept.")
        else:
            (m_gam, m_gam_tune, theta_gam, theta_gam_tune), \
            (m_gam_boot, m_gam_boot_tune, theta_gam_boot, theta_gam_boot_tune), missing = out
            if len(missing) > 0:
                print(model+", n="+str(n)+" (GAM): "+str(len(missing))+" missing tasks: "+ArrayString(missing))
            with open('./Syn_Results/'+model+'_GAM_n'+str(n)+'.dat', "wb") as file:
                pickle.dump([m_gam, m_gam_tune, theta_gam, theta_gam_tune,
                             m_gam_boot, m_gam_boot_tune, theta_gam_boot, theta_gam_boot_tune], file)
