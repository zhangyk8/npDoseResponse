#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: November 28, 2026

Bootstrap inference on the dose-response curve by linear additive spline model
with a traditional regression adjustment form under the heterogeneous effect
models in "Heterogeneous_Effect_Model.py".
"""

import numpy as np
import pickle
from pygam import LinearGAM, s

import sys

job_id = int(sys.argv[1])
print(job_id)

#=======================================================================================#

def GAM_RA(X, Y, t_eval, tune=False):
    '''
    Regression adjustment estimators of m(t) and theta(t) based on an additive
    spline model for the conditional mean outcome function.
    '''
    n = X.shape[0]
    if tune:
        gam = LinearGAM(s(0) + s(1) + s(2)).gridsearch(X, Y, keep_best=True)
    else:
        gam = LinearGAM(s(0) + s(1) + s(2)).fit(X, Y)
    mu_mat = np.zeros((n, t_eval.shape[0]))
    beta_mat = np.zeros((n, t_eval.shape[0]))
    for i in range(t_eval.shape[0]):
        X_mat = np.concatenate([t_eval[i]*np.ones((n,1)), X[:,1:]], axis=1)
        mu_mat[:,i] = gam.predict(X_mat)
    # Since the GAM is additive, the partial derivative with respect to t does not depend on 
    # the confounding variables, so it suffices to compute it once.
    eval_mat = np.concatenate([t_eval.reshape(-1,1),
                               np.repeat(X[0,1:].reshape(1,-1), t_eval.shape[0], axis=0)], axis=1)
    pd_t = gam.partial_dependence(term=0, X=eval_mat)
    beta_mat[:,:] = np.gradient(pd_t, t_eval[1]-t_eval[0])[None,:]
    return np.mean(mu_mat, axis=0), np.mean(beta_mat, axis=0)


for model in ["hetero", "modif"]:
    for n in [500, 1000, 2000, 5000]:
        np.random.seed(123)
        S1 = 2*np.random.rand(n) - 1
        S2 = 2*np.random.rand(n) - 1
        E = np.random.rand(n)*0.6 - 0.3
        T1 = np.sin(np.pi*S1) + E
        if model == "hetero":
            Y1 = T1**2 + T1 + 1 + 10*S1 + 2*T1*S2 + np.random.normal(loc=0, scale=1, size=n)
        else:
            Y1 = T1**2 + T1 + 1 + 10*S1 + 2*T1*S1 + np.random.normal(loc=0, scale=1, size=n)
        X1 = np.concatenate([T1.reshape(-1,1), S1.reshape(-1,1), S2.reshape(-1,1)], axis=1)

        t_eval = np.linspace(min(T1)+0.01, max(T1)-0.01, 200)

        if job_id == 1:
            m_est, theta_est = GAM_RA(X1, Y1, t_eval, tune=False)
            # Fine-tune the spline degree
            m_est_tune, theta_est_tune = GAM_RA(X1, Y1, t_eval, tune=True)

        np.random.seed(job_id)
        ind = np.random.choice(n, size=n, replace=True)
        X1_boot = X1[ind,:]
        Y1_boot = Y1[ind]

        m_est_boot, theta_est_boot = GAM_RA(X1_boot, Y1_boot, t_eval, tune=False)
        # Fine-tune the spline degree
        m_est_boot_tune, theta_est_boot_tune = GAM_RA(X1_boot, Y1_boot, t_eval, tune=True)

        if job_id == 1:
            with open('./Results_New/Hetero_Eff_'+model+'_GAM_'+str(job_id)+'_n'+str(n)+'.dat', "wb") as file:
                pickle.dump([m_est, m_est_tune, theta_est, theta_est_tune,
                             m_est_boot, m_est_boot_tune, theta_est_boot, theta_est_boot_tune], file)
        else:
            with open('./Results_New/Hetero_Eff_'+model+'_GAM_'+str(job_id)+'_n'+str(n)+'.dat', "wb") as file:
                pickle.dump([m_est_boot, m_est_boot_tune, theta_est_boot, theta_est_boot_tune], file)
