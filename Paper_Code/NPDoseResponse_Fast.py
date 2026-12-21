#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: Yikun Zhang
Last Editing: November 28, 2026

Vectorized versions of DerivEffect, IntegEst, and RegAdjust in NPDoseResponse.py for
given bandwidths (h, b) and parallel=False. In the original functions, the partial local
polynomial regressions at (t, S_1), ..., (t, S_n) are solved one by one in a Python loop
for every query point t. Here, they are solved in a batch through their (column-scaled)
normal equations, which gives the same estimates up to floating-point error (about 1e-11
in our checks) while being roughly 10-15 times faster. Ill-conditioned or rank-deficient
local fits (e.g., with fewer data points in the kernel window than the number of local
parameters) are passed to NPDoseResponse.LocalPolyReg so that they are handled exactly as
in the original implementation.
"""

import numpy as np
import math
from rbf import KernelRetrieval
from NPDoseResponse import LocalPolyReg

# Kernels in rbf.py that are supported on [-1,1]
COMPACT_KERNELS = ["rectangular", "triangular", "epanechnikov", "biweight", "triweight", "tricube"]

#=======================================================================================#

def LocalPolyBatch(Y, X, t0, h, b, degree=2, deriv_ord=1, kernT="epanechnikov",
                   kernS="epanechnikov", cond_max=1e8, max_elem=4e6):
    '''
    Partial local polynomial regression estimates of the deriv_ord-th partial derivative
    with respect to t of the conditional mean outcome function at (t0, S_i), i=1,...,n,
    as in NPDoseResponse.LocalPolyRegMain with x_eval = [t0*1_n, S].

    Parameters
    ----------
        Y: (n,)-array
            The outcomes of n observations.
        X: (n,d+1)-array
            The first column is the treatment variable, and the remaining d columns are
            the confounding variables.
        t0: float
            The treatment level at which the local polynomial regressions are fitted.
        h, b: float
            The bandwidths for the treatment and confounding variables.
        degree: int
            The degree of local polynomials in the treatment variable. (Default: degree=2.)
        deriv_ord: int
            The order of the estimated derivative with respect to t. (Default: deriv_ord=1.)
        kernT, kernS: str
            The names of kernel functions for the treatment and confounding variables.
            (Default: "epanechnikov".)
        cond_max: float
            The local fits whose scaled normal matrices have condition numbers above
            cond_max are recomputed by NPDoseResponse.LocalPolyReg. (Default: cond_max=1e8.)
        max_elem: float
            The approximate maximum number of entries of the intermediate (rows, m, d)-arrays,
            which controls the memory usage. (Default: max_elem=4e6, i.e., about 32 MB per array.)

    Return
    ----------
        Y_est: (n,)-array
            The estimates at (t0, S_i), i=1,...,n.
    '''
    kernT_name, kernS_name = kernT, kernS
    kernT, _, _ = KernelRetrieval(kernT)
    kernS, _, _ = KernelRetrieval(kernS)
    n = X.shape[0]
    d = X.shape[1] - 1
    p = degree + 1 + d
    S = X[:,1:]
    Y_est = np.zeros((n,))

    # Only the data points with nonzero treatment kernel weights enter the local fits
    wT = kernT((X[:,0] - t0)/h)
    act = np.where(np.abs(wT) > 1e-26)[0]
    if act.shape[0] == 0:
        return Y_est

    # For kernels supported on [-1,1], the local fit at (t0, S_j) has no data point in its
    # window unless S_j is within b of the active points in every coordinate, so only
    # these rows are computed; the other fits return zero as in LocalPolyRegMain.
    if kernS_name in COMPACT_KERNELS:
        lo = np.min(S[act,:], axis=0) - b
        up = np.max(S[act,:], axis=0) + b
        rows = np.where(np.all((S >= lo) & (S <= up), axis=1))[0]
    else:
        rows = np.arange(n)
    if rows.shape[0] == 0:
        return Y_est
    
    # Column-scaled local design: ((T-t0)/h)^l, l=0,...,degree, and (S-S_j)/b
    u = (X[act,0] - t0)/h
    A = u[:,None]**np.arange(degree+1)[None,:]     ## (m, degree+1)
    Ya = Y[act]
    q1 = degree + 1
    m = act.shape[0]
    
    # The local fits are processed in chunks of rows to bound the memory usage
    chunk = max(1, int(max_elem // (m*max(d,1))))
    for st in range(0, rows.shape[0], chunk):
        rw = rows[st:(st+chunk)]
        n_rw = rw.shape[0]
        # Weights W[j,k] of the data point act[k] in the local fit at (t0, S_{rw[j]})
        D = (S[act,:][None,:,:] - S[rw,None,:])/b     ## (n_rw, m, d)
        W = wT[act][None,:] * np.prod(kernS(D), axis=2)
        W[np.abs(W) <= 1e-26] = 0
        
        G = np.zeros((n_rw, p, p))
        r = np.zeros((n_rw, p))
        G[:,:q1,:q1] = np.einsum('jk,ka,kc->jac', W, A, A, optimize=True)
        G[:,:q1,q1:] = np.einsum('jk,ka,jkc->jac', W, A, D, optimize=True)
        G[:,q1:,:q1] = np.transpose(G[:,:q1,q1:], (0,2,1))
        G[:,q1:,q1:] = np.einsum('jk,jka,jkc->jac', W, D, D, optimize=True)
        r[:,:q1] = np.einsum('jk,ka,k->ja', W, A, Ya, optimize=True)
        r[:,q1:] = np.einsum('jk,jka,k->ja', W, D, Ya, optimize=True)
        
        # Well-conditioned fits are solved in a batch; the others use the original routine.
        # Fits without any data point in the kernel window return zero, as in the least-squares 
        # solution of LocalPolyRegMain with an empty design matrix.
        n_pts = np.sum(W > 0, axis=1)
        cond = np.full((n_rw,), np.inf)
        cand = np.where(n_pts >= p)[0]
        if cand.shape[0] > 0:
            cond[cand] = np.linalg.cond(G[cand])
        good = np.where(cond < cond_max)[0]
        bad = np.setdiff1d(np.where(n_pts > 0)[0], good)
        if good.shape[0] > 0:
            coef = np.linalg.solve(G[good], r[good][:,:,None])[:,:,0]
            Y_est[rw[good]] = math.factorial(deriv_ord)*coef[:,deriv_ord]/(h**deriv_ord)
        if bad.shape[0] > 0:
            X_bad = np.concatenate([t0*np.ones((bad.shape[0],1)), S[rw[bad],:]], axis=1)
            Y_est[rw[bad]] = LocalPolyReg(Y, X, x_eval=X_bad, degree=degree, deriv_ord=deriv_ord, 
                                          h=h, b=b, print_bw=False, kernT=kernT_name, kernS=kernS_name)
    return Y_est


def DerivEffectFast(Y, X, t_eval=None, h_bar=None, kernT_bar="gaussian", h=None, b=None,
                    degree=2, deriv_ord=1, kernT="epanechnikov", kernS="epanechnikov"):
    '''
    Localized derivative estimator theta_C_hat(t), which agrees with
    NPDoseResponse.DerivEffect(..., parallel=False) for the same bandwidths and kernels.
    The bandwidths h and b must be given.
    '''
    if (h is None) or (b is None):
        raise ValueError("The bandwidths h and b must be specified.")
    if t_eval is None:
        t_eval = X[:,0].copy()
    n = X.shape[0]
    d = 1
    if h_bar is None:
        # The same Silverman's rule of thumb as in NPDoseResponse.DerivEffect
        h_bar = (4/(d+2))**(1/(d+4))*(n**(-1/(d+4)))*np.std(X[:,0])
    kernT_bar, _, _ = KernelRetrieval(kernT_bar)
    weight_mat = kernT_bar((t_eval - X[:,0].reshape(-1,1)) / h_bar)
    weight_mat = weight_mat / np.sum(weight_mat, axis=0)
    weight_mat[np.isnan(weight_mat)] = 0
    beta_mat = np.zeros((n, t_eval.shape[0]))
    for i in range(t_eval.shape[0]):
        beta_mat[:,i] = LocalPolyBatch(Y, X, t_eval[i], h, b, degree=degree,
                                       deriv_ord=deriv_ord, kernT=kernT, kernS=kernS)
    theta_C = np.sum(weight_mat * beta_mat, axis=0)
    return theta_C


def IntegEstFast(Y, X, t_eval=None, h_bar=None, kernT_bar="gaussian", h=None, b=None,
                 degree=2, deriv_ord=1, kernT="epanechnikov", kernS="epanechnikov"):
    '''
    Integral estimator m_hat(t), which agrees with NPDoseResponse.IntegEst(..., parallel=False)
    for the same bandwidths and kernels. The bandwidths h and b must be given.
    '''
    if t_eval is None:
        t_eval = X[:,0].copy()
    T_sort = np.sort(X[:,0])
    n = X.shape[0]

    # Compute theta_C at the order statistics of T
    theta_est = DerivEffectFast(Y, X, t_eval=T_sort, h_bar=h_bar, kernT_bar=kernT_bar,
                                h=h, b=b, degree=degree, deriv_ord=deriv_ord,
                                kernT=kernT, kernS=kernS)
    T_delta = T_sort[1:] - T_sort[:(n-1)]
    # Trapezoidal rule on each interval [T_(l), T_(l+1)] between consecutive order statistics
    theta_mid = (theta_est[:(n-1)] + theta_est[1:])/2

    int_mat_up = np.ones((n,)) * (T_delta*(np.arange(1, n)*theta_mid)).reshape(-1,1)
    int_mat_up = int_mat_up * (np.arange(n-1).reshape(-1,1) < np.arange(n))

    int_mat_down = np.ones((n,)) * (T_delta*((n-np.arange(1, n))*theta_mid)).reshape(-1,1)
    int_mat_down = int_mat_down * (np.arange(n-1).reshape(-1,1) >= np.arange(n))
    m_samp = np.mean(Y) + np.sum(int_mat_up - int_mat_down, axis=0)/n

    m_est = np.interp(t_eval, T_sort, m_samp)
    return m_est


def RegAdjustFast(Y, X, t_eval=None, h=None, b=None, degree=2, deriv_ord=0,
                  kernT="epanechnikov", kernS="epanechnikov"):
    '''
    Regression adjustment estimator, which agrees with NPDoseResponse.RegAdjust(..., parallel=False)
    for the same bandwidths and kernels. The bandwidths h and b must be given.
    '''
    if (h is None) or (b is None):
        raise ValueError("The bandwidths h and b must be specified.")
    if t_eval is None:
        t_eval = X[:,0].copy()
    n = X.shape[0]
    beta_mat = np.zeros((n, t_eval.shape[0]))
    for i in range(t_eval.shape[0]):
        beta_mat[:,i] = LocalPolyBatch(Y, X, t_eval[i], h, b, degree=degree,
                                       deriv_ord=deriv_ord, kernT=kernT, kernS=kernS)
    m_est = np.mean(beta_mat, axis=0)
    return m_est
