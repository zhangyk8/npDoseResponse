#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: December 20, 2026

Description: Plot the results of the simulation studies under the heterogeneous
effect models (Heterogeneous_Effect_Model.py and Heterogeneous_Effect_GAM.py),
in the same style as the figures "sing_conf_full_gam.pdf" and
"nonlin_conf_full_gam.pdf" in "Simulation Figures.ipynb". It reads the synthesized
outputs in Syn_Results (from Syn_Hetero_Results.py) and saves
"./Figures/hetero_eff_full_gam.pdf".

Under the "modif" model (Assumption A2 fails), our estimators target
    theta_C(t) = 2t + 1 + 2*E[S1|T=t] and m_C(t) = E(Y) + E[int_T^t theta_C(s) ds]
instead of theta(t) = 2t + 1 and m(t) = t^2 + t + 1; these localized estimands are
computed by numerical integration and shown as dotted lines.
"""

import numpy as np
import matplotlib.pyplot as plt
import pickle

#=======================================================================================#

def LocalizedEstimands(t_eval, n_grid=400001):
    '''
    Localized estimands theta_C(t) and m_C(t) under the "modif" model, where
    S1 ~ Uniform[-1,1], T = sin(pi*S1) + E with E ~ Uniform[-0.3,0.3], and
    Y = T^2 + T + 1 + 10*S1 + 2*T*S1 + eps.
    '''
    s = np.linspace(-1, 1, n_grid)
    sin_s = np.sin(np.pi*s)
    # Fine grid of treatment levels covering the support [-1.3, 1.3] of T
    t_fine = np.linspace(-1.3, 1.3, 2601)
    E_S1 = np.zeros_like(t_fine)
    p_T = np.zeros_like(t_fine)
    for k, t in enumerate(t_fine):
        ind = np.abs(t - sin_s) <= 0.3
        # p_T(t) = (1/0.6) * P(|t - sin(pi*S1)| <= 0.3) and E[S1|T=t] = E[S1 | |t - sin(pi*S1)| <= 0.3]
        p_T[k] = np.mean(ind)/0.6
        E_S1[k] = np.mean(s[ind]) if np.any(ind) else 0
    theta_C = 2*t_fine + 1 + 2*E_S1
    # Theta_C(t) = int_{-1.3}^t theta_C(u) du by the cumulative trapezoidal rule
    dt = t_fine[1] - t_fine[0]
    Theta_C = np.concatenate([[0], np.cumsum(dt*(theta_C[1:] + theta_C[:-1])/2)])
    trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    E_Theta_C = trapz(Theta_C*p_T, t_fine)/trapz(p_T, t_fine)
    # E(Y) = E(T^2) + E(T) + 1 + 10*E(S1) + 2*E(T*S1) = (1/2 + 0.03) + 0 + 1 + 0 + 2/pi
    E_Y = 0.5 + 0.03 + 1 + 2/np.pi
    m_C = E_Y + np.interp(t_eval, t_fine, Theta_C) - E_Theta_C
    return np.interp(t_eval, t_fine, theta_C), m_C


def UniformBand(est, est_boot, alpha=0.05):
    return np.quantile(np.max(np.abs(est_boot - est), axis=1), 1-alpha)


plt.rcParams.update({'font.size': 25})
fig, ax = plt.subplots(2, 4, figsize=(32, 12), sharey='row')
j = 0
for model in ["hetero", "modif"]:
    for n in [1000, 5000]:
        np.random.seed(123)
        S1 = 2*np.random.rand(n) - 1
        S2 = 2*np.random.rand(n) - 1
        E = np.random.rand(n)*0.6 - 0.3
        T1 = np.sin(np.pi*S1) + E
        t_qry1 = np.linspace(min(T1)+0.01, max(T1)-0.01, 200)

        with open('./Syn_Results/Hetero_Eff_'+model+'_n'+str(n)+'.dat', "rb") as file:
            theta_est1, m_est1, Y_RA1, Y_RA_deriv1, theta_est_boot_arr1, m_est_boot_arr1, \
            Y_RA_deriv_boot_arr1, Y_RA_boot_arr1 = pickle.load(file)
        with open('./Syn_Results/Hetero_Eff_'+model+'_GAM_n'+str(n)+'.dat', "rb") as file:
            m_gam, m_gam_tune, theta_gam, theta_gam_tune, m_gam_boot, m_gam_boot_tune, \
            theta_gam_boot, theta_gam_boot_tune = pickle.load(file)

        m_alpha1 = UniformBand(m_est1, m_est_boot_arr1)
        theta_alpha1 = UniformBand(theta_est1, theta_est_boot_arr1)
        m_gam_alpha_tune = UniformBand(m_gam_tune, m_gam_boot_tune)
        theta_gam_alpha_tune = UniformBand(theta_gam_tune, theta_gam_boot_tune)

        title = (r'Effect modifier $S_2$' if model == "hetero" else r'Effect modifier $S_1$')+', n='+str(n)
        ax[0][j].plot(t_qry1, t_qry1**2 + t_qry1 + 1, color='red', linewidth=5, label=r'True curve $m(t)$')
        if model == "modif":
            theta_C, m_C = LocalizedEstimands(t_qry1)
            ax[0][j].plot(t_qry1, m_C, color='black', linestyle='dotted', linewidth=7,
                          label=r'Localized estimand $m_C(t)$')
        ax[0][j].plot(t_qry1, m_gam_tune, color='yellowgreen', linewidth=4, label=r'GAM-based RA estimator')
        ax[0][j].plot(t_qry1, m_gam_tune - m_gam_alpha_tune, linestyle='dashed', color='yellowgreen', linewidth=3)
        ax[0][j].plot(t_qry1, m_gam_tune + m_gam_alpha_tune, linestyle='dashed', color='yellowgreen', linewidth=3,
                      label='95% uniform band')
        ax[0][j].plot(t_qry1, m_est1, color='blue', linewidth=4, label=r'Our estimator $\widehat{m}_{\theta}(t)$')
        ax[0][j].plot(t_qry1, m_est1 - m_alpha1, linestyle='dashed', color='blue', linewidth=4)
        ax[0][j].plot(t_qry1, m_est1 + m_alpha1, linestyle='dashed', color='blue', linewidth=4, label='95% uniform band')
        ax[0][j].set_title(title, fontsize=27)

        ax[1][j].plot(t_qry1, 2*t_qry1 + 1, color='red', linewidth=5, label=r'True derivative $\theta(t)$')
        if model == "modif":
            ax[1][j].plot(t_qry1, theta_C, color='black', linestyle='dotted', linewidth=7,
                          label=r'Localized estimand $\theta_C(t)$')
        ax[1][j].plot(t_qry1, theta_gam_tune, color='darkorange', linewidth=4, label=r'GAM-based RA estimator')
        ax[1][j].plot(t_qry1, theta_gam_tune - theta_gam_alpha_tune, linestyle='dashed', color='darkorange', linewidth=3)
        ax[1][j].plot(t_qry1, theta_gam_tune + theta_gam_alpha_tune, linestyle='dashed', color='darkorange', linewidth=3,
                      label='95% uniform band')
        ax[1][j].plot(t_qry1, theta_est1, color='seagreen', linewidth=4, label=r'Our estimator $\widehat{\theta}_C(t)$')
        ax[1][j].plot(t_qry1, theta_est1 - theta_alpha1, linestyle='dashed', color='seagreen', linewidth=4)
        ax[1][j].plot(t_qry1, theta_est1 + theta_alpha1, linestyle='dashed', color='seagreen', linewidth=4,
                      label='95% uniform band')
        ax[1][j].set_xlabel('Treatment level $t$')
        j += 1

ax[0][0].set_ylabel(r'Dose-response curve $m(t)$', labelpad=-5)
ax[1][0].set_ylabel(r'Derivative effect $\theta(t)$', labelpad=-3)
# The legends of the last column contain all the curves (including the localized estimands)
ax[0][3].legend(fontsize=20, loc='upper left', bbox_to_anchor=(1.02, 1.0))
ax[1][3].legend(fontsize=20, loc='upper left', bbox_to_anchor=(1.02, 1.0))
fig.align_ylabels()
fig.tight_layout()
fig.subplots_adjust(wspace=0.15, hspace=0.11)
fig.savefig('./Figures/hetero_eff_full_gam.pdf', bbox_inches='tight')
