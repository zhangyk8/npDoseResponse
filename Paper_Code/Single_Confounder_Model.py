#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: December 8, 2026

Bootstrap inference on the dose-response curve by our integral estimator and 
traditional regression adjustment estimator under the single confounder model.

Bandwidths: (h, b) are given by the rule of thumb NPDoseResponse.RoTBWLocalPoly
(C_h=10, C_b=15; Section 5.1 of the paper) and h_bar by the normal reference rule,
all computed on the original data and kept fixed for the bootstrap samples, as in
Theorem 7 of the paper.
"""

import numpy as np
import pickle
# Rule-of-thumb bandwidths (computed on the original data and fixed in the bootstrap)
from NPDoseResponse import RoTBWLocalPoly
# Vectorized versions of DerivEffect, IntegEst, and RegAdjust with identical outputs
from NPDoseResponse_Fast import DerivEffectFast, IntegEstFast, RegAdjustFast
import sys

job_id = int(sys.argv[1])
print(job_id)

#=======================================================================================#

# Single confounder model
for n in [500, 1000, 2000, 5000]:
    np.random.seed(123)
    S1 = 2*np.random.rand(n) - 1
    E = np.random.rand(n)*0.6 - 0.3
    T1 = np.sin(np.pi*S1) + E
    Y1 = T1**2 + T1 + 1 + 10*S1 + np.random.normal(loc=0, scale=1, size=n)
    X1 = np.concatenate([T1.reshape(-1,1), S1.reshape(-1,1)], axis=1)

    # Estimate the dose-response curve and its derivative 
    t_qry1 = np.linspace(min(T1)+0.01, max(T1)-0.01, 200)

    # Rule-of-thumb bandwidths and the normal reference rule on the original data,
    # kept fixed in the bootstrap (Theorem 7)
    h_cur1, b_cur1 = RoTBWLocalPoly(Y1, X1, C_h=10, C_b=15)
    h_bar1 = (4/3)**(1/5)*(n**(-1/5))*np.std(X1[:,0])

    if job_id == 1:
        theta_est1 = DerivEffectFast(Y1, X1, t_eval=t_qry1, h_bar=h_bar1, kernT_bar="gaussian", 
                                 h=h_cur1, b=b_cur1, degree=2, deriv_ord=1, kernT="epanechnikov", 
                                 kernS="epanechnikov")

        m_est1 = IntegEstFast(Y1, X1, t_eval=t_qry1, h_bar=h_bar1, kernT_bar="gaussian", 
                            h=h_cur1, b=b_cur1, degree=2, deriv_ord=1, kernT="epanechnikov", 
                            kernS="epanechnikov")

        Y_RA1 = RegAdjustFast(Y1, X1, t_eval=t_qry1, degree=2, deriv_ord=0, h=h_cur1, b=b_cur1, 
                         kernT="epanechnikov", kernS="epanechnikov")

        Y_RA_deriv1 = RegAdjustFast(Y1, X1, t_eval=t_qry1, degree=2, deriv_ord=1, h=h_cur1, b=b_cur1,
                         kernT="epanechnikov", kernS="epanechnikov")


    # Bootstrap the original data
    np.random.seed(job_id)
    ind = np.random.choice(n, size=n, replace=True)
    X1_boot = X1[ind,:]
    Y1_boot = Y1[ind]

    # Estimate the dose-response curve and its derivative on the bootstrapping data
    theta_est1_boot = DerivEffectFast(Y1_boot, X1_boot, t_eval=t_qry1, h_bar=h_bar1, kernT_bar="gaussian", 
                                 h=h_cur1, b=b_cur1, degree=2, deriv_ord=1, kernT="epanechnikov", 
                                 kernS="epanechnikov")

    m_est1_boot = IntegEstFast(Y1_boot, X1_boot, t_eval=t_qry1, h_bar=h_bar1, kernT_bar="gaussian", 
                             h=h_cur1, b=b_cur1, degree=2, deriv_ord=1, kernT="epanechnikov", 
                             kernS="epanechnikov")

    Y_RA1_boot = RegAdjustFast(Y1_boot, X1_boot, t_eval=t_qry1, degree=2, deriv_ord=0, h=h_cur1, b=b_cur1, 
                     kernT="epanechnikov", kernS="epanechnikov")

    Y_RA_deriv1_boot = RegAdjustFast(Y1_boot, X1_boot, t_eval=t_qry1, degree=2, deriv_ord=1, h=h_cur1, b=b_cur1,
                     kernT="epanechnikov", kernS="epanechnikov")

    if job_id == 1:
        with open('./Results_New/Single_Conf_Bootstrap_'+str(job_id)+'_new_bw_n'+str(n)+'.dat', "wb") as file:
            pickle.dump([theta_est1, m_est1, Y_RA1, Y_RA_deriv1, theta_est1_boot, m_est1_boot, Y_RA1_boot, Y_RA_deriv1_boot], file)
    else:
        with open('./Results_New/Single_Conf_Bootstrap_'+str(job_id)+'_new_bw_n'+str(n)+'.dat', "wb") as file:
            pickle.dump([theta_est1_boot, m_est1_boot, Y_RA1_boot, Y_RA_deriv1_boot], file)

