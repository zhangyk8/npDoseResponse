#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: December 8, 2026

Bootstrap inference on the dose-response curve by the simple integral estimator
and traditional regression adjustment estimator under the nonlinear effect model.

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

# Simple effect model
for n in [500, 1000, 2000, 5000]:
    np.random.seed(123)
    S = np.concatenate([2*np.random.rand(n).reshape(-1,1) - 1, 
                        2*np.random.rand(n).reshape(-1,1) - 1], axis=1)
    Z = 4*S[:,0] + S[:,1]
    E = 0.2*np.random.rand(n) - 0.1
    T = np.cos(np.pi*Z**3) + Z/4 + E
    Y = T**2 + T + 10*Z + np.random.normal(loc=0, scale=1, size=n)
    X = np.concatenate([T.reshape(-1,1), S], axis=1)

    # Estimate the dose-response curve and its derivative 
    t_qry = np.linspace(min(T)+0.01, max(T)-0.01, 200)

    # Rule-of-thumb bandwidths and the normal reference rule on the original data,
    # kept fixed in the bootstrap (Theorem 7)
    h_cur, b_cur = RoTBWLocalPoly(Y, X, C_h=10, C_b=15)
    h_bar = (4/3)**(1/5)*(n**(-1/5))*np.std(X[:,0])

    if job_id == 1:
        theta_est = DerivEffectFast(Y, X, t_eval=t_qry, h_bar=h_bar, kernT_bar="gaussian", 
                    h=h_cur, b=b_cur, degree=2, deriv_ord=1, kernT="epanechnikov", kernS="epanechnikov")

        m_est = IntegEstFast(Y, X, t_eval=t_qry, h_bar=h_bar, kernT_bar="gaussian", 
                        h=h_cur, b=b_cur, degree=2, deriv_ord=1, kernT="epanechnikov", kernS="epanechnikov")

        Y_RA = RegAdjustFast(Y, X, t_eval=t_qry, degree=2, deriv_ord=0, h=h_cur, b=b_cur, 
                         kernT="epanechnikov", kernS="epanechnikov")

        Y_RA_deriv = RegAdjustFast(Y, X, t_eval=t_qry, degree=2, deriv_ord=1, h=h_cur, b=b_cur,
                         kernT="epanechnikov", kernS="epanechnikov")

    # var_est = AsymVarSurrogate(Y, X, t_eval=t_qry, h=None, kernT='epanechnikov', 
    #                            kernS="epanechnikov", h_den=None)

    # Bootstrap the original data
    np.random.seed(job_id)
    ind = np.random.choice(n, size=n, replace=True)
    X_boot = X[ind,:]
    Y_boot = Y[ind]

    # Estimate the dose-response curve and its derivative on the bootstrapping data
    theta_est_boot = DerivEffectFast(Y_boot, X_boot, t_eval=t_qry, h_bar=h_bar, kernT_bar="gaussian", 
                                 h=h_cur, b=b_cur, degree=2, deriv_ord=1, kernT="epanechnikov", 
                                 kernS="epanechnikov")

    m_est_boot = IntegEstFast(Y_boot, X_boot, t_eval=t_qry, h_bar=h_bar, kernT_bar="gaussian", 
                            h=h_cur, b=b_cur, degree=2, deriv_ord=1, kernT="epanechnikov", kernS="epanechnikov")

    Y_RA_boot = RegAdjustFast(Y_boot, X_boot, t_eval=t_qry, degree=2, deriv_ord=0, h=h_cur, b=b_cur, 
                     kernT="epanechnikov", kernS="epanechnikov")

    Y_RA_deriv_boot = RegAdjustFast(Y_boot, X_boot, t_eval=t_qry, degree=2, deriv_ord=1, h=h_cur, b=b_cur,
                     kernT="epanechnikov", kernS="epanechnikov")

    if job_id == 1:
        with open('./Results_New/Nonlinear_Eff_Bootstrap_'+str(job_id)+'_new_bw_n'+str(n)+'.dat', "wb") as file:
            pickle.dump([theta_est, m_est, Y_RA, Y_RA_deriv, theta_est_boot, m_est_boot, Y_RA_boot, Y_RA_deriv_boot], file)
    else:
        with open('./Results_New/Nonlinear_Eff_Bootstrap_'+str(job_id)+'_new_bw_n'+str(n)+'.dat', "wb") as file:
            pickle.dump([theta_est_boot, m_est_boot, Y_RA_boot, Y_RA_deriv_boot], file)