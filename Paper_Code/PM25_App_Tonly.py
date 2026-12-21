#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: December 8, 2026

Apply the local polynomial regression with bootstrap inference to the PM2.5 CMR data
with treatment only (setting (i) of the paper). The bandwidth h is the rule of thumb of
Yang and Tschernig (1999) with the same quartic pilot fit and constant (C_h=2.7) as the
h of NPDoseResponse.RoTBWLocalPoly in PM25_App_TS.py and PM25_App_Full.py. It is computed
on the original data and kept fixed for the bootstrap samples, with the same polynomial
degree as the estimates on the original data.
"""

import numpy as np
import pickle
from NPDoseResponse import LocalPolyReg1D, KernelRetrieval
import sys
import pandas as pd

job_id = int(sys.argv[1])
print(job_id)

#=======================================================================================#

dat = pd.read_csv('PM25_county_CMR_avg.csv')
n = dat.shape[0]
T = dat['PM2.5'].values
# X = dat[['PM2.5', 'lng', 'lat', 'population_2000',
#        'civil_unemploy', 'median_HH_inc', 'femaleHH_ns_pct', 'vacant_HHunit',
#        'owner_occ_pct', 'eduattain_HS', 'pctfam_pover']].values
Y = dat['CMR'].values

# Estimate the dose-response curve and its derivative 
t_qry = np.linspace(min(T)+0.01, max(T)-0.01, 200)

# Rule-of-thumb bandwidth on the original data (the h part of RoTBWLocalPoly without confounders)
_, sigmaK_sq, K_sq = KernelRetrieval("epanechnikov")
p_coeff = np.polyfit(T, Y, 4)
C_fun = np.mean((12*p_coeff[0]*T**2 + 6*p_coeff[1]*T + 2*p_coeff[2])**2)
lhs = np.column_stack([np.ones(n), T, T**2, T**3, T**4])
beta = np.linalg.lstsq(lhs, Y, rcond=np.finfo(float).eps*max(*lhs.shape))[0]
resid = np.sum((Y - lhs @ beta)**2) * (np.max(T) - np.min(T)) / (n-5)
h_cur = ((K_sq*resid)/(4*n*sigmaK_sq**2*C_fun))**(1/5) * 2.7

m_est = LocalPolyReg1D(Y, T, h=h_cur, x_eval=t_qry, degree=2, deriv_ord=0, kernel='epanechnikov')

theta_est = LocalPolyReg1D(Y, T, h=h_cur, x_eval=t_qry, degree=2, deriv_ord=1, kernel='epanechnikov')

# Bootstrap the original data
np.random.seed(job_id)
ind = np.random.choice(n, size=n, replace=True)
T_boot = T[ind]
Y_boot = Y[ind]

# Estimate the dose-response curve and its derivative on the bootstrapping data
# with the same bandwidth (fixed) and degree as on the original data
m_est_boot = LocalPolyReg1D(Y_boot, T_boot, h=h_cur, x_eval=t_qry, degree=2, 
                            deriv_ord=0, kernel='epanechnikov')

theta_est_boot = LocalPolyReg1D(Y_boot, T_boot, h=h_cur, x_eval=t_qry, degree=2, 
                                deriv_ord=1, kernel='epanechnikov')


with open('./Results_New/PM25_App_Tonly_Bootstrap_'+str(job_id)+'_new_bw.dat', "wb") as file:
    pickle.dump([theta_est, m_est, theta_est_boot, m_est_boot], file)
