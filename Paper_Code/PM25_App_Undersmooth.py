#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: December 11, 2026

Bandwidth sensitivity analysis for the PM2.5 CMR application: apply the integral 
estimator and localized derivative estimator with bootstrap inference using mildly 
undersmoothed bandwidths (the bandwidths h and h_bar in the main analysis multiplied 
by n^(-1/20)), which are required for valid inference on m(t) (Remark 9 in the paper). 
The bandwidths of the main analysis are the rule of thumb NPDoseResponse.RoTBWLocalPoly
(C_h=2.7, C_b=15, as in PM25_App_TS.py and PM25_App_Full.py) and the normal reference rule,
and all bandwidths are kept fixed for the bootstrap samples. 
Both settings with spatial confounders only ("TS") and with all covariates ("Full") 
are considered.
"""

import numpy as np
import pickle
# Rule-of-thumb bandwidths of the main analysis
from NPDoseResponse import RoTBWLocalPoly
# Vectorized versions of DerivEffect and IntegEst with identical outputs
from NPDoseResponse_Fast import DerivEffectFast, IntegEstFast
import sys
import pandas as pd

job_id = int(sys.argv[1])
print(job_id)

#=======================================================================================#

dat = pd.read_csv('PM25_county_CMR_avg.csv')
n = dat.shape[0]
T = dat['PM2.5'].values
Y = dat['CMR'].values
cov_sets = {"TS": ['PM2.5', 'lng', 'lat'], 
            "Full": ['PM2.5', 'lng', 'lat', 'population_2000', 'civil_unemploy', 'median_HH_inc', 
                     'femaleHH_ns_pct', 'vacant_HHunit', 'owner_occ_pct', 'eduattain_HS', 'pctfam_pover']}
shrink = n**(-1/20)

# Estimate the dose-response curve and its derivative 
t_qry = np.linspace(min(T)+0.01, max(T)-0.01, 200)

for setting in ["TS", "Full"]:
    X = dat[cov_sets[setting]].values
    # Bandwidths of the main analysis (rule of thumb and normal reference rule, as in
    # PM25_App_TS.py and PM25_App_Full.py), with h and h_bar multiplied by n^(-1/20);
    # all fixed in the bootstrap
    h_cur, b_cur = RoTBWLocalPoly(Y, X, C_h=2.7, C_b=15)
    h_bar = (4/3)**(1/5)*(n**(-1/5))*np.std(X[:,0])
    h_cur = h_cur * shrink
    h_bar = h_bar * shrink
    if job_id == 1:

        theta_est = DerivEffectFast(Y, X, t_eval=t_qry, h_bar=h_bar, kernT_bar="gaussian", 
                    h=h_cur, b=b_cur, degree=2, deriv_ord=1, kernT="epanechnikov", kernS="epanechnikov")

        m_est = IntegEstFast(Y, X, t_eval=t_qry, h_bar=h_bar, kernT_bar="gaussian", 
                        h=h_cur, b=b_cur, degree=2, deriv_ord=1, kernT="epanechnikov", kernS="epanechnikov")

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

    if job_id == 1:
        with open('./Results_New/PM25_App_'+setting+'_Undersmooth_'+str(job_id)+'.dat', "wb") as file:
            pickle.dump([theta_est, m_est, theta_est_boot, m_est_boot], file)
    else:
        with open('./Results_New/PM25_App_'+setting+'_Undersmooth_'+str(job_id)+'.dat', "wb") as file:
            pickle.dump([theta_est_boot, m_est_boot], file)
