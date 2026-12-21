#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: November 28, 2026

Description: Synthesize the bootstrap outputs from the simulation studies under
the heterogeneous effect models (Heterogeneous_Effect_Model.py and
Heterogeneous_Effect_GAM.py). Missing bootstrap outputs (e.g., from failed or
timed-out array tasks) are skipped and reported; the output of task 1, which
also contains the estimates on the original data, is required.
"""

import numpy as np
import pickle
from Check_Missing_Jobs import ArrayString

#=======================================================================================#

B = 1000
for model in ["hetero", "modif"]:
    for n in [500, 1000, 2000, 5000]:
        theta_est_boot_arr = []
        m_est_boot_arr = []
        Y_RA_boot_arr = []
        Y_RA_deriv_boot_arr = []
        missing = []
        for b in range(1, B+1):
            try:
                if b == 1:
                    with open('./Results_New/Hetero_Eff_'+model+'_Bootstrap_'+str(b)+'_n'+str(n)+'.dat', "rb") as file:
                        theta_est, m_est, Y_RA, Y_RA_deriv, theta_est_boot, m_est_boot, Y_RA_boot, Y_RA_deriv_boot = pickle.load(file)
                else:
                    with open('./Results_New/Hetero_Eff_'+model+'_Bootstrap_'+str(b)+'_n'+str(n)+'.dat', "rb") as file:
                        theta_est_boot, m_est_boot, Y_RA_boot, Y_RA_deriv_boot = pickle.load(file)
            except FileNotFoundError:
                if b == 1:
                    raise
                missing.append(b)
                continue
            theta_est_boot_arr.append(theta_est_boot)
            m_est_boot_arr.append(m_est_boot)
            Y_RA_boot_arr.append(Y_RA_boot)
            Y_RA_deriv_boot_arr.append(Y_RA_deriv_boot)
        if len(missing) > 0:
            print(model+", n="+str(n)+" (local polynomial): "+str(len(missing))+" missing tasks: "+ArrayString(missing))
        theta_est_boot_arr = np.array(theta_est_boot_arr)
        m_est_boot_arr = np.array(m_est_boot_arr)
        Y_RA_boot_arr = np.array(Y_RA_boot_arr)
        Y_RA_deriv_boot_arr = np.array(Y_RA_deriv_boot_arr)

        # Same ordering as in Syn_Sim_Results.py
        with open('./Syn_Results/Hetero_Eff_'+model+'_n'+str(n)+'.dat', "wb") as file:
            pickle.dump([theta_est, m_est, Y_RA, Y_RA_deriv,
                         theta_est_boot_arr, m_est_boot_arr, Y_RA_deriv_boot_arr, Y_RA_boot_arr], file)

        m_gam_boot = []
        m_gam_boot_tune = []
        theta_gam_boot = []
        theta_gam_boot_tune = []
        missing = []
        for b in range(1, B+1):
            try:
                if b == 1:
                    with open('./Results_New/Hetero_Eff_'+model+'_GAM_'+str(b)+'_n'+str(n)+'.dat', "rb") as file:
                        m_gam, m_gam_tune, theta_gam, theta_gam_tune, m_boot, m_boot_tune, theta_boot, theta_boot_tune = pickle.load(file)
                else:
                    with open('./Results_New/Hetero_Eff_'+model+'_GAM_'+str(b)+'_n'+str(n)+'.dat', "rb") as file:
                        m_boot, m_boot_tune, theta_boot, theta_boot_tune = pickle.load(file)
            except FileNotFoundError:
                if b == 1:
                    raise
                missing.append(b)
                continue
            m_gam_boot.append(m_boot)
            m_gam_boot_tune.append(m_boot_tune)
            theta_gam_boot.append(theta_boot)
            theta_gam_boot_tune.append(theta_boot_tune)
        if len(missing) > 0:
            print(model+", n="+str(n)+" (GAM): "+str(len(missing))+" missing tasks: "+ArrayString(missing))

        with open('./Syn_Results/Hetero_Eff_'+model+'_GAM_n'+str(n)+'.dat', "wb") as file:
            pickle.dump([m_gam, m_gam_tune, theta_gam, theta_gam_tune, np.array(m_gam_boot),
                         np.array(m_gam_boot_tune), np.array(theta_gam_boot),
                         np.array(theta_gam_boot_tune)], file)
