# -*- coding: utf-8 -*-

# Author: Yikun Zhang
# Last Editing: Oct 3, 2026

# Description: This script contains the implementations of the regression 
# adjustment (RA), inverse probability weighting (IPW), and doubly robust (DR) 
# estimators of the dose-response curve under the positivity condition.

import numpy as np
from .rbf import KernelRetrieval
from .utils1 import fresh_model, CondDenEst, CondDenEstKDE
from sklearn.model_selection import KFold

#=======================================================================================#


def RegAdjustDR(Y, X, t_eval, mu, L=1, multi_boot=False, B=1000):
    '''
    Estimating the dose-response curve through the regression adjustment
    (or G-computation) form.
    
    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.
            
        X: (n,d+1)-array
            The first column of X is the treatment/exposure variable, while 
            the other d columns are the confounding variables of n observations.
            
        t_eval: (m,)-array
            The coordinates of the m evaluation points.
            
        mu: scikit-learn model or any python model that can use ".fit()" and ".predict()"
            The conditional mean outcome (or regression) model of Y given X.
            
        L: int
            The number of data folds for cross-fitting. When L<= 1, no cross-fittings 
            are applied and the regression model is fitted on the entire dataset.
            (Default: L=1.)
            
        multi_boot: boolean
            An indicator of whether the multiplier bootstrap will be run. 
            (Default: multi_boot=False.)
            
        B: int
            The number of bootstrapping times. (Default: B=1000.)
            
    Return
    ----------
        m_est: (m,)-array
            The estimated dose-response curve evaluated at points "t_eval".
            
        mu_boot: (B,m)-array
            The estimated dose-response curves on bootstrapping data evaluated
            at points "t_eval". (Only return this quantity when "multi_boot=True".)

    Nonfinite predictions are excluded at each dose, including in multiplier
    replicates. A dose with no finite predictions returns NaN.
    '''
    n = len(Y)
    indices = np.arange(n)
    if L <= 1:
        split = [(indices, indices)]
    else:
        split = list(KFold(n_splits=L, shuffle=True, random_state=0).split(X))
    mu_hat = np.zeros((n, len(t_eval)))
    for tr_ind, te_ind in split:
        mu_fit = fresh_model(mu).fit(X[tr_ind], Y[tr_ind])
        for i, t in enumerate(t_eval):
            X_eval = np.column_stack([np.full(len(te_ind), t), X[te_ind, 1:]])
            mu_hat[te_ind, i] = mu_fit.predict(X_eval)
    # Average over finite predictions separately at each dose.
    valid = np.isfinite(mu_hat)
    n_valid = valid.sum(axis=0).astype(float)
    n_valid[n_valid == 0] = np.nan
    mu_hat = np.where(valid, mu_hat, 0.)
    m_est = mu_hat.sum(axis=0) / n_valid
    if multi_boot:
        mu_boot = np.zeros((B, len(t_eval)))
        for b in range(B):
            Z = np.random.randn(n, len(t_eval)) + 1
            mu_boot[b] = (Z * mu_hat).sum(axis=0) / n_valid
        return m_est, mu_boot
    return m_est


def IPWDR(Y, X, t_eval, condTS_type, condTS_mod, L, h, kern="epanechnikov", 
          tau=0.001, b=None, self_norm=True):
    '''
    Estimating the dose-response curve through the inverse probability weighting
    (IPW) form.
    
    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.
            
        X: (n,d+1)-array
            The first column of X is the treatment/exposure variable, while 
            the other d columns are the confounding variables of n observations.
            
        t_eval: (m,)-array
            The coordinates of the m evaluation points.
            
        condTS_type: str
            Specifying the model type for estimating the conditional density of
            the treatment variable T given the covariate vector S.
            
        condTS_mod: scikit-learn model or any python model that can use ".fit()" and ".predict()"
            The regression model for estimating the conditional density of T given S.
            
        L: int
            The number of data folds for cross-fitting. When L<= 1, no cross-fittings 
            are applied and the regression model is fitted on the entire dataset.
            (Default: L=1.)
            
        h: float
            The bandwidth parameter.
            
        kern: str
            The name of the kernel function. (Default: kern="epanechnikov".)
            
        tau: float
            The threshold value that lower bounds the estimated conditional density
            values. (Default: tau=0.001.)
            
        b: float
            The bandwidth parameter for the kernel-smoothed conditional density
            estimation methods. (Default: b=None.)
            
        self_norm: boolean
            An indicator of whether the self-normalized version is implemented.
            (Default: self_norm=True.)
            
    Return
    ----------
        m_est: (m,)-array
            The estimated dose-response curve evaluated at points "t_eval".
            
        cond_est_full: (n,)-array
            The estimated conditional density function of T given S evaluated at
            the n observed data points.

    Nonfinite observation contributions are excluded separately at each dose.
    Numerator and normalization use the same retained observations.
    Self-normalized estimates (and their standard errors) are NaN at doses
    with an invalid normalization denominator; other doses are still evaluated.
    '''
    if not np.isfinite(h) or h <= 0:
        raise ValueError('h must be finite and positive')
    if not np.isfinite(tau) or tau < 0:
        raise ValueError('The density floor tau must be finite and nonnegative')
    n = len(Y)
    indices = np.arange(n)
    if L <= 1:
        split = [(indices, indices)]
    else:
        split = list(KFold(n_splits=L, shuffle=True, random_state=0).split(X))
    # Estimate f(T_i|S_i) on held-out observations, using training data only.
    cond_est_full = np.zeros(n)
    for tr_ind, te_ind in split:
        if condTS_type == 'true':
            condTS_est = np.array(np.asarray(condTS_mod)[te_ind], dtype=float, copy=True)
        elif condTS_type == 'kde':
            condTS_est = CondDenEstKDE(X[tr_ind, 0], X[tr_ind, 1:],
                reg_mod=fresh_model(condTS_mod), y_eval=X[te_ind, 0],
                x_eval=X[te_ind, 1:], kern=kern, b=b)
        else:
            condTS_est = CondDenEst(X[tr_ind, 0], X[tr_ind, 1:],
                reg_mod=fresh_model(condTS_mod), y_eval=X[te_ind, 0],
                x_eval=X[te_ind, 1:], kern='gaussian', b=b)
        condTS_est = np.maximum(condTS_est, tau)
        if (condTS_est.shape != (len(te_ind),) or np.any(~np.isfinite(condTS_est))
                or np.any(condTS_est <= 0)):
            raise ValueError('Conditional densities must be finite and positive after flooring')
        cond_est_full[te_ind] = condTS_est
    kernel, sigmaK_sq, _ = KernelRetrieval(kern)
    weight = kernel((np.asarray(t_eval)[None, :] - X[:, :1])/h) / (h * cond_est_full[:, None])
    with np.errstate(invalid='ignore'):
        IPW_hat = weight * Y[:, None]
    # Exclude invalid contributions from both sums, across all held-out folds.
    valid = np.isfinite(weight) & np.isfinite(Y[:, None]) & np.isfinite(IPW_hat)
    n_valid = valid.sum(axis=0).astype(float)
    n_valid[n_valid == 0] = np.nan
    weight = np.where(valid, weight, 0.)
    IPW_hat = np.where(valid, IPW_hat, 0.)
    norm_w = weight.sum(axis=0) / n_valid
    if self_norm:
        # An undefined ratio at one dose should not stop the entire grid.
        norm_w[(~np.isfinite(norm_w)) | (norm_w <= 0)] = np.nan
        IPW_hat = IPW_hat / norm_w
    return IPW_hat.sum(axis=0) / n_valid, cond_est_full


def DRDR(Y, X, t_eval, mu, condTS_type, condTS_mod, L, h, kern="epanechnikov", 
         tau=0.001, b=None, self_norm=True):
    '''
    Estimating the dose-response curve through the doubly robust (DR) form.
    
    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.
            
        X: (n,d+1)-array
            The first column of X is the treatment/exposure variable, while 
            the other d columns are the confounding variables of n observations.
            
        t_eval: (m,)-array
            The coordinates of the m evaluation points.
            
        mu: scikit-learn model or any python model that can use ".fit()" and ".predict()"
            The conditional mean outcome (or regression) model of Y given X.
            
        condTS_type: str
            Specifying the model type for estimating the conditional density of
            the treatment variable T given the covariate vector S.
            
        condTS_mod: scikit-learn model or any python model that can use ".fit()" and ".predict()"
            The regression model for estimating the conditional density of T given S.
            
        L: int
            The number of data folds for cross-fitting. When L<= 1, no cross-fittings 
            are applied and the regression model is fitted on the entire dataset.
            
        h: float
            The bandwidth parameter.
            
        kern: str
            The name of the kernel function. (Default: kern="epanechnikov".)
            
        tau: float
            The threshold value that lower bounds the estimated conditional density
            values. (Default: tau=0.001.)
            
        b: float
            The bandwidth parameter for the kernel-smoothed conditional density
            estimation methods. (Default: b=None.)
            
        self_norm: boolean
            An indicator of whether the self-normalized version is implemented.
            (Default: self_norm=True.)
            
    Return
    ----------
        m_est: (m,)-array
            The estimated dose-response curve evaluated at points "t_eval".
            
        sd_est: (m,)-array
            The estimated asymptotic stdndard deviation of the DR estimator 
            evaluated at points "t_eval".

    Nonfinite observation contributions are excluded separately at each dose.
    DR terms and standard errors use the same retained observations.
    Self-normalized estimates (and their standard errors) are NaN at doses
    with an invalid normalization denominator; other doses are still evaluated.
    '''
    if not np.isfinite(h) or h <= 0:
        raise ValueError('h must be finite and positive')
    if not np.isfinite(tau) or tau < 0:
        raise ValueError('The density floor tau must be finite and nonnegative')
    n = len(Y)
    indices = np.arange(n)
    if L <= 1:
        split = [(indices, indices)]
    else:
        split = list(KFold(n_splits=L, shuffle=True, random_state=0).split(X))
    # Estimate f(T_i|S_i) on held-out observations, using training data only.
    cond_est_full = np.zeros(n)
    for tr_ind, te_ind in split:
        if condTS_type == 'true':
            condTS_est = np.array(np.asarray(condTS_mod)[te_ind], dtype=float, copy=True)
        elif condTS_type == 'kde':
            condTS_est = CondDenEstKDE(X[tr_ind, 0], X[tr_ind, 1:],
                reg_mod=fresh_model(condTS_mod), y_eval=X[te_ind, 0],
                x_eval=X[te_ind, 1:], kern=kern, b=b)
        else:
            condTS_est = CondDenEst(X[tr_ind, 0], X[tr_ind, 1:],
                reg_mod=fresh_model(condTS_mod), y_eval=X[te_ind, 0],
                x_eval=X[te_ind, 1:], kern='gaussian', b=b)
        condTS_est = np.maximum(condTS_est, tau)
        if (condTS_est.shape != (len(te_ind),) or np.any(~np.isfinite(condTS_est))
                or np.any(condTS_est <= 0)):
            raise ValueError('Conditional densities must be finite and positive after flooring')
        cond_est_full[te_ind] = condTS_est
    kernel, sigmaK_sq, _ = KernelRetrieval(kern)
    weight = kernel((np.asarray(t_eval)[None, :] - X[:, :1])/h) / (h * cond_est_full[:, None])
    mu_hat = np.zeros((n, len(t_eval)))
    for tr_ind, te_ind in split:
        mu_fit = fresh_model(mu).fit(X[tr_ind], Y[tr_ind])
        for i, t in enumerate(t_eval):
            X_eval = np.column_stack([np.full(len(te_ind), t), X[te_ind, 1:]])
            mu_hat[te_ind, i] = mu_fit.predict(X_eval)
    with np.errstate(invalid='ignore'):
        IPW_hat = weight * (Y[:, None] - mu_hat)
    # Use the same retained observations for correction, augmentation, and SE.
    valid = (np.isfinite(mu_hat) & np.isfinite(weight)
             & np.isfinite(Y[:, None]) & np.isfinite(IPW_hat))
    n_valid = valid.sum(axis=0).astype(float)
    n_valid[n_valid == 0] = np.nan
    weight = np.where(valid, weight, 0.)
    IPW_hat = np.where(valid, IPW_hat, 0.)
    mu_hat = np.where(valid, mu_hat, 0.)
    norm_w = weight.sum(axis=0) / n_valid
    if self_norm:
        # An undefined ratio at one dose should not stop the entire grid.
        norm_w[(~np.isfinite(norm_w)) | (norm_w <= 0)] = np.nan
        IPW_hat = IPW_hat / norm_w
    m_hat = IPW_hat + mu_hat
    m_est = m_hat.sum(axis=0) / n_valid
    # Linearize the ratio to include the empirical normalization denominator.
    centered = m_hat - m_est
    if self_norm:
        centered -= (IPW_hat.sum(axis=0)/n_valid) * (weight/norm_w - 1)
    centered = np.where(valid, centered, 0.)
    var_est = centered**2 * h
    sd_est = np.sqrt(var_est.sum(axis=0)/(n_valid**2*h))
    return m_est, sd_est


def DRCurve(Y, X, t_eval=None, est="RA", mu=None, condTS_type=None, condTS_mod=None, 
            L=1, h=None, kern="epanechnikov", tau=0.001, h_cond=None, self_norm=True, 
            print_bw=True):
    '''
    Dose-response curve estimation under the positivity condition.
    
    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.
            
        X: (n,d+1)-array
            The first column of X is the treatment/exposure variable, while 
            the other d columns are confounding variables of n observations.
            
        t_eval: (m,)-array
            The coordinates of the m evaluation points. (Default: t_eval=None. 
            Then, t_eval=X[:,0], which consists of the observed treatment variables.)
            
        est: str
            The type of the dose-response curve estimator. (Default: est="RA". 
            Other choices include "IPW" and "DR".)
            
        mu: scikit-learn model or any python model that can use ".fit()" and ".predict()"
            The conditional mean outcome (or regression) model of Y given X.
            
        condTS_type: str
            Specifying the model type for estimating the conditional density of
            the treatment variable T given the covariate vector S.
            
        condTS_mod: scikit-learn model or any python model that can use ".fit()" and ".predict()"
            The regression model for estimating the conditional density of T given S.
            
        L: int
            The number of data folds for cross-fitting. When L<= 1, no cross-fittings 
            are applied and the regression model is fitted on the entire dataset.
            
        h: float
            The bandwidth parameter for the IPW/DR estimator. (Default: h=None. 
            Then the Silverman's rule of thumb is applied; see Chen et al.(2016) 
            for details.)
            
        kern: str
            The name of the kernel function. (Default: kern="epanechnikov".)
            
        tau: float
            The threshold value that lower bounds the estimated conditional density
            values. (Default: tau=0.001.)
            
        h_cond: float
            The bandwidth parameter for the kernel-smoothed conditional density
            estimation methods. (Default: b=None.)
            
        self_norm: boolean
            An indicator of whether the self-normalized version is implemented.
            (Default: self_norm=True.)
            
        print_bw: boolean
            The indicator of whether the current bandwidth parameters should be
            printed to the console. (Default: print_bw=True.)
    
    Return
    ----------
        m_est: (m,)-array
            The estimated dose-response curve evaluated at points "t_eval".
            
        sd_est: (m,)-array (if est="DR")
            The estimated asymptotic standard deviation of the DR estimator 
            evaluated at points "t_eval".
    '''
    
    if t_eval is None: 
        t_eval = X[:,0].copy()
    
    n = X.shape[0]  ## Number of data points
    
    if h is None:
        # Apply Silverman's rule of thumb to select the bandwidth parameter 
        h = (4/3)**(1/5)*(n**(-1/5))*np.std(X[:,0])
    
    if print_bw:
        print("The current bandwidth for the "+str(est)+" estimator is "+ str(h) + ".\n")
    
    if est == "RA":
        m_est = RegAdjustDR(Y, X, t_eval, mu, L)
    elif est == "IPW":
        m_est, cond_est = IPWDR(Y, X, t_eval, condTS_type, condTS_mod, L, h, kern, tau, h_cond, 
                                self_norm)
    else:
        m_est = DRDR(Y, X, t_eval, mu, condTS_type, condTS_mod, L, h, kern, tau, h_cond, self_norm)
    
    return m_est
