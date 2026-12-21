#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: December 20, 2026

Description: Compare the estimated dose-response curves, their derivatives, and the
95% uniform confidence bands in the PM2.5 CMR application under the bandwidths of
the main analysis (PM25_App_TS.py and PM25_App_Full.py) and the mildly undersmoothed
bandwidths (PM25_App_Undersmooth.py). It reads the synthesized outputs in Syn_Results
and saves "./Figures/PM25_undersmooth.pdf". As in "Real-World Applications.ipynb",
the results are shown for PM2.5 levels between 3.0 and 10.9 micrograms per cubic meter
(about the 2.5% and 97.5% sample quantiles of PM2.5).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

#=======================================================================================#

dat = pd.read_csv('PM25_county_CMR_avg.csv')
T = dat['PM2.5'].values
t_qry = np.linspace(min(T)+0.01, max(T)-0.01, 200)
cri_in = (t_qry >= 3.0) & (t_qry <= 10.9)
t_r = t_qry[cri_in]

def Bands(est, est_boot, alpha=0.05):
    '''
    Restrict the estimates to the PM2.5 range of interest and compute the half-widths
    of the uniform confidence bands over this range.
    '''
    diff = np.abs(est_boot - est)[:,cri_in]
    return est[cri_in], np.quantile(np.max(diff, axis=1), 1-alpha)

titles = {"TS": "Regress Y on T and spatial locations", "Full": "Regress Y on T and all covariates"}
plt.rcParams.update({'font.size': 20})
fig, ax = plt.subplots(2, 2, figsize=(16, 11.2))
for i, setting in enumerate(["TS", "Full"]):
    with open('./Syn_Results/PM25_App_'+setting+'_new_bw.dat', "rb") as file:
        theta_est, m_est, Y_RA, Y_RA_deriv, theta_est_boot_arr, m_est_boot_arr, \
        Y_RA_deriv_boot_arr, Y_RA_boot_arr = pickle.load(file)
    with open('./Syn_Results/PM25_App_'+setting+'_Undersmooth.dat', "rb") as file:
        theta_us, m_us, theta_us_boot_arr, m_us_boot_arr = pickle.load(file)

    for k, (est, est_boot, est_us, est_us_boot) in enumerate([(m_est, m_est_boot_arr, m_us, m_us_boot_arr),
                                                              (theta_est, theta_est_boot_arr, theta_us, theta_us_boot_arr)]):
        est_r, half = Bands(est, est_boot)
        est_us_r, half_us = Bands(est_us, est_us_boot)
        if k == 1:
            ax[i][k].plot(t_r, np.zeros_like(t_r), color='red', linewidth=2)
        ax[i][k].plot(t_r, est_r, color='blue', linewidth=4, label='Main analysis')
        ax[i][k].plot(t_r, est_r - half, linestyle='dashed', color='blue', linewidth=2)
        ax[i][k].plot(t_r, est_r + half, linestyle='dashed', color='blue', linewidth=2,
                      label='95% uniform band')
        ax[i][k].plot(t_r, est_us_r, color='darkorange', linewidth=4, label='Undersmoothed bandwidths')
        ax[i][k].plot(t_r, est_us_r - half_us, linestyle='dotted', color='darkorange', linewidth=3)
        ax[i][k].plot(t_r, est_us_r + half_us, linestyle='dotted', color='darkorange', linewidth=3,
                      label='95% uniform band')
        ax[i][k].set_title(titles[setting], fontsize=21)
        ax[i][k].margins(x=0.01)
    ax[i][0].set_ylabel('CMR')
    ax[i][1].set_ylabel('CMR changing rate')
for k in range(2):
    ax[1][k].set_xlabel(r'PM$_{2.5}$ concentration ($\mu g/m^3$)')
# A common legend on the right of the panels, as in the other figures
handles, labels = ax[0][0].get_legend_handles_labels()
fig.legend(handles, labels, fontsize=17, loc='center left', bbox_to_anchor=(1.0, 0.5))
fig.align_ylabels()
fig.tight_layout()
fig.savefig('./Figures/PM25_undersmooth.pdf', bbox_inches='tight')

# Print the half-widths of the uniform bands for the text
for setting in ["TS", "Full"]:
    with open('./Syn_Results/PM25_App_'+setting+'_new_bw.dat', "rb") as file:
        res = pickle.load(file)
    with open('./Syn_Results/PM25_App_'+setting+'_Undersmooth.dat', "rb") as file:
        res_us = pickle.load(file)
    m_r, m_half = Bands(res[1], res[5])
    th_r, th_half = Bands(res[0], res[4])
    m_us_r, m_us_half = Bands(res_us[1], res_us[3])
    th_us_r, th_us_half = Bands(res_us[0], res_us[2])
    print(setting, "m half-width: main %.2f, undersmoothed %.2f; max |diff| of m estimates %.2f" % (m_half, m_us_half, np.max(np.abs(m_r - m_us_r))))
    print(setting, "theta half-width: main %.2f, undersmoothed %.2f; max |diff| of theta estimates %.2f" % (th_half, th_us_half, np.max(np.abs(th_r - th_us_r))))
