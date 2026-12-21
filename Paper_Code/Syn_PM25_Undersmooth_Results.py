#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: November 28, 2026

Description: Synthesize the bootstrap outputs of the bandwidth sensitivity analysis
for the PM2.5 CMR application with undersmoothed bandwidths (PM25_App_Undersmooth.py).
Missing bootstrap outputs are skipped and reported; the output of task 1, which also
contains the estimates on the original data, is required.
"""

import numpy as np
import pickle
from Check_Missing_Jobs import ArrayString

#=======================================================================================#

B = 1000
for setting in ["TS", "Full"]:
    theta_est_boot_arr = []
    m_est_boot_arr = []
    missing = []
    for b in range(1, B+1):
        try:
            if b == 1:
                with open('./Results_New/PM25_App_'+setting+'_Undersmooth_'+str(b)+'.dat', "rb") as file:
                    theta_est, m_est, theta_est_boot, m_est_boot = pickle.load(file)
            else:
                with open('./Results_New/PM25_App_'+setting+'_Undersmooth_'+str(b)+'.dat', "rb") as file:
                    theta_est_boot, m_est_boot = pickle.load(file)
        except FileNotFoundError:
            if b == 1:
                raise
            missing.append(b)
            continue
        theta_est_boot_arr.append(theta_est_boot)
        m_est_boot_arr.append(m_est_boot)
    if len(missing) > 0:
        print(setting+": "+str(len(missing))+" missing tasks: "+ArrayString(missing))

    with open('./Syn_Results/PM25_App_'+setting+'_Undersmooth.dat', "wb") as file:
        pickle.dump([theta_est, m_est, np.array(theta_est_boot_arr), np.array(m_est_boot_arr)], file)
