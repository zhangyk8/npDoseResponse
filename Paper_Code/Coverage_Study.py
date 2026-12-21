#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: December 8, 2026

Monte Carlo study of the coverage of pointwise bootstrap confidence intervals and
uniform bootstrap confidence bands for m(t) and theta(t). Each call is one Monte
Carlo replicate (for one model and one sample size) with its own B bootstrap
resamples. In Coverage_Study.sbatch, array task job_id runs replicate job_id for
all (model, n) settings.

Models:
    "band_quad":   T ~ Unif[-1,1], S = T + U with U ~ Unif[-0.3,0.3], Y = T^2 + T + 1 + 10*S + eps.
                   The joint support of (T,S) is a band of constant width, so positivity fails
                   while p_T is bounded away from zero (covered by our theory for m(t));
                   the local quadratic fit and the Nadaraya-Watson smoothing are bias-free.
    "band_sine":   same design with Y = sin(2*T) + T + 10*S + eps (nonzero smoothing bias).
    "single_sine": single confounder design T = sin(pi*S) + E, S ~ Unif[-1,1],
                   E ~ Unif[-0.3,0.3], with Y = sin(2*T) + T + 10*S + eps (robustness check;
                   p_T vanishes at the endpoints and has cusps at +/-0.7).
Bandwidths:
    "rot":   (h, b) given by the rule of thumb NPDoseResponse.RoTBWLocalPoly (C_h=10, C_b=15,
             as in the simulation studies of the paper) on each simulated sample, and the normal
             reference rule h_bar = (4/3)^(1/5) n^(-1/5) sd(T)
    "under": the bandwidths h and h_bar of "rot" multiplied by n^(-1/20) (mild undersmoothing)
    "under_all" (optional, pilot only): h, b and h_bar of "rot" all multiplied by n^(-1/20)
As in Theorem 7 of the paper, the bootstrap estimates use the same bandwidths (h, b, h_bar)
as the estimates on the original sample.

Usage: python Coverage_Study.py job_id model n [B] [prefix] [bandwidth sets]
    e.g., python Coverage_Study.py 1 band_quad 1000
          python Coverage_Study.py 1 band_quad 1000 100 Pilot rot,under,under_all   (Coverage_Pilot.sbatch)
B is the number of bootstrap samples (Default: 1000), the output is saved to
./Results_New/<prefix>_<model>_n<n>_<job_id>.dat (Default prefix: Coverage), and the
bandwidth sets are given as a comma-separated list (Default: rot,under).

The integral estimator
    m_hat(t) = (1/n) sum_i [Y_i + int_{T_i}^t theta_C_hat(s) ds] = mean(Y) + Theta(t) - (1/n) sum_i Theta(T_i),
with Theta(t) = int_{t_0}^t theta_C_hat(s) ds, is computed by evaluating theta_C_hat on a grid
(augmented by the evaluation points) and applying the cumulative trapezoidal rule to Theta.
The vectorized DerivEffectFast in NPDoseResponse_Fast.py gives the same theta_C_hat as
NPDoseResponse.DerivEffect up to floating-point error.
"""

import numpy as np
import pickle
from NPDoseResponse import RoTBWLocalPoly
from NPDoseResponse_Fast import DerivEffectFast
import sys

job_id = int(sys.argv[1])
model = sys.argv[2]
n = int(sys.argv[3])
B = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
prefix = sys.argv[5] if len(sys.argv) > 5 else "Coverage"
bw_sets = sys.argv[6].split(",") if len(sys.argv) > 6 else ["rot", "under"]
print(job_id, model, n, B, prefix, bw_sets)

#=======================================================================================#

def IntegEstGrid(Y, X, t_eval, t_grid, h, b, h_bar):
    '''
    Integral estimator of m(t) and localized derivative estimator of theta(t) at the
    points t_eval, where theta_C_hat is computed on the grid t_grid augmented by t_eval.
    '''
    t_all = np.unique(np.concatenate([t_grid, t_eval]))
    theta_all = DerivEffectFast(Y, X, t_eval=t_all, h_bar=h_bar, kernT_bar="gaussian",
                                h=h, b=b, degree=2, deriv_ord=1, kernT="epanechnikov",
                                kernS="epanechnikov")
    # Theta(t) = int_{t_all[0]}^t theta_C_hat(s) ds on t_all by the cumulative trapezoidal rule
    Theta = np.concatenate([[0], np.cumsum(np.diff(t_all)*(theta_all[1:] + theta_all[:-1])/2)])
    m_est = np.mean(Y) + np.interp(t_eval, t_all, Theta) - np.mean(np.interp(X[:,0], t_all, Theta))
    # t_eval is a subset of t_all, so that the interpolation below returns the exact values
    theta_est = np.interp(t_eval, t_all, theta_all)
    return m_est, theta_est


t_eval = np.linspace(-0.8, 0.8, 33)
if model == "band_quad":
    m_true = t_eval**2 + t_eval + 1
    theta_true = 2*t_eval + 1
elif model in ["band_sine", "single_sine"]:
    m_true = np.sin(2*t_eval) + t_eval
    theta_true = 2*np.cos(2*t_eval) + 1
else:
    raise ValueError("Unknown model: "+model)

# Monte Carlo replicate indexed by job_id
np.random.seed(job_id)
if model in ["band_quad", "band_sine"]:
    T1 = 2*np.random.rand(n) - 1
    S1 = T1 + np.random.rand(n)*0.6 - 0.3
else:
    S1 = 2*np.random.rand(n) - 1
    T1 = np.sin(np.pi*S1) + np.random.rand(n)*0.6 - 0.3
if model == "band_quad":
    Y1 = T1**2 + T1 + 1 + 10*S1 + np.random.normal(loc=0, scale=1, size=n)
else:
    Y1 = np.sin(2*T1) + T1 + 10*S1 + np.random.normal(loc=0, scale=1, size=n)
X1 = np.concatenate([T1.reshape(-1,1), S1.reshape(-1,1)], axis=1)
# The bootstrap samples are subsets of the original sample, so the grid covers their ranges
t_grid = np.linspace(min(T1), max(T1), 75)

# Rule-of-thumb bandwidths on the simulated sample (as in the simulation studies of the paper)
h_rot, b_rot = RoTBWLocalPoly(Y1, X1, C_h=10, C_b=15)
h_bar_rot = (4/3)**(1/5)*(n**(-1/5))*np.std(T1)

# Sample standard deviations, to express the bandwidths relative to the scales of T and S
res = {"sd_T": np.std(T1), "sd_S": np.std(S1)}
for bw in bw_sets:
    h_cur, b_cur, h_bar = h_rot, b_rot, h_bar_rot
    if bw in ["under", "under_all"]:
        h_cur = h_rot * n**(-1/20)
        h_bar = h_bar_rot * n**(-1/20)
    if bw == "under_all":
        b_cur = b_rot * n**(-1/20)
    m_est, theta_est = IntegEstGrid(Y1, X1, t_eval, t_grid, h_cur, b_cur, h_bar)

    m_boot = np.zeros((B, t_eval.shape[0]))
    theta_boot = np.zeros((B, t_eval.shape[0]))
    for bb in range(B):
        ind = np.random.choice(n, size=n, replace=True)
        X_boot = X1[ind,:]
        Y_boot = Y1[ind]
        # Same bandwidths as on the original sample (Theorem 7)
        m_boot[bb,:], theta_boot[bb,:] = IntegEstGrid(Y_boot, X_boot, t_eval, t_grid,
                                                      h_cur, b_cur, h_bar)

    # Pointwise intervals and uniform bands as in Section 3.3
    zeta_m = np.quantile(np.abs(m_boot - m_est), 0.95, axis=0)
    zeta_theta = np.quantile(np.abs(theta_boot - theta_est), 0.95, axis=0)
    xi_m = np.quantile(np.max(np.abs(m_boot - m_est), axis=1), 0.95)
    xi_theta = np.quantile(np.max(np.abs(theta_boot - theta_est), axis=1), 0.95)
    res[bw] = {"m_est": m_est, "theta_est": theta_est, "h": h_cur, "b": b_cur, "h_bar": h_bar,
               "cover_m_pt": np.abs(m_est - m_true) <= zeta_m,
               "cover_theta_pt": np.abs(theta_est - theta_true) <= zeta_theta,
               "cover_m_unif": np.max(np.abs(m_est - m_true)) <= xi_m,
               "cover_theta_unif": np.max(np.abs(theta_est - theta_true)) <= xi_theta,
               "width_m_pt": 2*zeta_m, "width_theta_pt": 2*zeta_theta,
               "width_m_unif": 2*xi_m, "width_theta_unif": 2*xi_theta,
               # Bootstrap standard deviations, to be compared with the Monte Carlo ones
               "sd_m_boot": np.std(m_boot, axis=0), "sd_theta_boot": np.std(theta_boot, axis=0),
               "B": B}

with open('./Results_New/'+prefix+'_'+model+'_n'+str(n)+'_'+str(job_id)+'.dat', "wb") as file:
    pickle.dump(res, file)
