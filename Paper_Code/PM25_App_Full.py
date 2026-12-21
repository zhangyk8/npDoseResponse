#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: December 11, 2026

Apply the simple integral estimator with bootstrap inference to the PM2.5 CMR data
with full covariates.

Bandwidths: (h, b) are given by the rule of thumb NPDoseResponse.RoTBWLocalPoly
(C_h=2.7, C_b=15; Section 5.1 of the paper) and h_bar by the normal reference rule,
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
import pandas as pd

job_id = int(sys.argv[1])
print(job_id)

#=======================================================================================#

dat = pd.read_csv('PM25_county_CMR_avg.csv')
n = dat.shape[0]
T = dat['PM2.5'].values
X = dat[['PM2.5', 'lng', 'lat', 'population_2000',
       'civil_unemploy', 'median_HH_inc', 'femaleHH_ns_pct', 'vacant_HHunit',
       'owner_occ_pct', 'eduattain_HS', 'pctfam_pover']].values
Y = dat['CMR'].values

# Estimate the dose-response curve and its derivative 
t_qry = np.linspace(min(T)+0.01, max(T)-0.01, 200)

# Rule-of-thumb bandwidths and the normal reference rule on the original data,
# kept fixed in the bootstrap (Theorem 7)
h_cur, b_cur = RoTBWLocalPoly(Y, X, C_h=2.7, C_b=15)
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
    with open('./Results_New/PM25_App_Full_Bootstrap_'+str(job_id)+'_new_bw.dat', "wb") as file:
        pickle.dump([theta_est, m_est, Y_RA, Y_RA_deriv, theta_est_boot, m_est_boot, Y_RA_boot, Y_RA_deriv_boot], file)
else:
    with open('./Results_New/PM25_App_Full_Bootstrap_'+str(job_id)+'_new_bw.dat', "wb") as file:
        pickle.dump([theta_est_boot, m_est_boot, Y_RA_boot, Y_RA_deriv_boot], file)
