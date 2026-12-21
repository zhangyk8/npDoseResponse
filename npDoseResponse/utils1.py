# -*- coding: utf-8 -*-

# Author: Yikun Zhang
# Last Editing: Nov 22, 2026

# Description: This script contains the utility functions for the main functions 
# for implementing our proposed methods.

import numpy as np
from copy import deepcopy
from .rbf import KernelRetrieval
import scipy.integrate as integrate
from sklearn.preprocessing import PolynomialFeatures
from sklearn.neighbors import KernelDensity
from sklearn.base import BaseEstimator, clone


def fresh_model(model):
    """Reset sklearn fitted state; copy other fit/predict models for each fit."""
    return clone(model) if isinstance(model, BaseEstimator) else deepcopy(model)


#=======================================================================================#
    
    
def BndKern(x_qry, kern, deriv_ord=0, alpha=1, bnd='left'):
    '''
    Generalized jackknife boundary kernel.
    
    Parameters
    ----------
        x_qry: (m,)-array
            The coordinates of m query points in the 1-dimensional Euclidean space.
       
        kern: python function
            The kernel function.
            
        deriv_ord: int
            The order of the derivative estimator. (Default: deriv_ord=0, which
            is for nonparametric density or curve estimation.)
        
        alpha: float
            The truncated proportion of the kernel support (0 <= alpha <= 1). 
            (Default: alpha=1, which recovers the original kernel function for 
             the interior points.)
        
        bnd: str
            Indicator of whether the input point is within the left or right 
            boundary of the support. (Default: bnd='left'.)
    
    Return
    ----------
        res: (m,)-array
            The boundary kernel function evaluated at m query points.
    '''
    kappa_lst = np.zeros((2*deriv_ord+3,))
    if bnd == 'left':
        sign = -1
    else:
        sign = 1
    for i in range(deriv_ord, 3*deriv_ord + 3):
        kappa_lst[i-deriv_ord] = integrate.quad(lambda x: ((sign*x)**i)*kern(x), 
                                                -np.inf, alpha)[0]
    mat = np.zeros((deriv_ord + 2, deriv_ord + 2))
    for i in range(deriv_ord + 2):
        mat[i,:] = kappa_lst[i:(i+deriv_ord+2)]
    B = np.zeros((deriv_ord + 2, ))
    B[deriv_ord] = 1
    coef = np.linalg.solve(mat, B)
    res = 0
    for j in range(deriv_ord+2):
        res += coef[j]*(x_qry**j)*kern(x_qry)
    return res


def KDE1D(x, data, kern='epanechnikov', h=None):
    '''
    One-dimensional kernel density estimation with generalized jackknife boundary
    corrections (Jones 1993).
    
    Parameters
    ----------
        x: (m,)-array
            The coordinates of m query points in the 1-dim Euclidean space.
    
        data: (n,)-array
            The coordinates of n random sample points in the 1-dimensional 
            Euclidean space.
       
        kern: str
            The name of the kernel function. (Default: "epanechnikov".)
            
        h: float
            The bandwidth parameter. (Default: h=None. Then the Silverman's 
            rule of thumb is applied; see Chen et al.(2016) for details.)
    
    Return
    ----------
        f_hat: (m,)-array
            The corresponding kernel density estimates at m query points.
    '''
    n = data.shape[0]  ## Number of data points
    d = 1  ## Dimension of the data
    kern, sigmaK_sq, K_sq = KernelRetrieval(kern)
    
    if h is None:
        # Apply Silverman's rule of thumb to select the bandwidth parameter 
        h = (4/(d+2))**(1/(d+4))*(n**(-1/(d+4)))*np.std(data)
        print("The current bandwidth for KDE is "+ str(h) + ".\n")
    
    f_hat = np.zeros((x.shape[0], ))
    for i in range(x.shape[0]):
        if x[i] < np.min(data) or x[i] > np.max(data):
            f_hat[i] = 0
        elif x[i] < np.min(data) + h:
            alpha = (x[i] - np.min(data))/h
            f_hat[i] = np.mean(BndKern((data - x[i])/h, kern=kern, deriv_ord=0, 
                                       alpha=alpha, bnd='left') / h)
        elif x[i] > np.max(data) - h:
            alpha = (np.max(data) - x[i])/h
            f_hat[i] = np.mean(BndKern((data - x[i])/h, kern=kern, deriv_ord=0, 
                                       alpha=alpha, bnd='right') / h)
        else:
            f_hat[i] = np.mean(kern((data - x[i])/h) / h)
    return f_hat


def KDE(x, data, kern='gaussian', h=None):
    '''
    Product-kernel density estimator in the d-dimensional Euclidean space.

    Parameters
    ----------
        x: (m,d)-array or (m,)-array
            The coordinates of m query points in the d-dim Euclidean space.
    
        data: (n,d)-array or (n,)-array
            The coordinates of n random sample points in the d-dimensional 
            Euclidean space.
            
        kern: str
            The name of the kernel function. (Default: "gaussian".)
       
        h: float
            The bandwidth parameter. (Default: h=None. Then the Silverman's 
            rule of thumb is applied. See Chen et al.(2016) for details.)
    
    Return
    ----------
        f_hat: (m,)-array
            The corresponding kernel density estimates at m query points.
    '''
    data = np.asarray(data)
    x = np.asarray(x)

    # Convert one-dimensional data to (n, 1)
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    n, d = data.shape

    # Handle query-point dimensions
    if x.ndim == 1:
        if d == 1:
            # m query points in one dimension
            x = x.reshape(-1, 1)
        else:
            # one query point in d dimensions
            x = x.reshape(1, -1)

    # Retrieve the requested one-dimensional kernel
    kernel_info = KernelRetrieval(kern)
    if kernel_info is None:
        raise ValueError(f"Unknown kernel: {kern}")

    kern_func, sigmaK_sq, K_sq = kernel_info
    
    if h is None:
        # Apply Silverman's rule of thumb to select the bandwidth parameter 
        h = (4/(d+2))**(1/(d+4))*(n**(-1/(d+4)))*np.std(data, axis=0)
        print("The current bandwidth is "+ str(h) + ".\n")

    h = np.broadcast_to(np.asarray(h, dtype=float), (d,))
    if np.any(~np.isfinite(h)) or np.any(h <= 0):
        raise ValueError('KDE bandwidth must be finite and positive in every coordinate')
    if x.ndim != 2 or x.shape[1] != d:
        raise ValueError('Query points and KDE data must have the same dimension')
    
    f_hat = np.zeros((x.shape[0], ))
    for i in range(x.shape[0]):
        u = (x[i, :] - data) / h
        f_hat[i] = np.mean(np.prod(kern_func(u), axis=1))/ np.prod(h)
    return f_hat


def CondDenEstKDE(Y, X, reg_mod, y_eval=None, x_eval=None, kern='epanechnikov', b=None):
    '''
    Conditional density estimation by applying the kernel density estimator (KDE) 
    on the regression residuals.
    
    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.
            
        X: (n,d)-array
            The d-dimensional covariates of n observations.
            
        reg_mod: scikit-learn model or any python model that can use ".fit()" and ".predict()"
            The conditional mean outcome (or regression) model of Y given X.
            
        y_eval: (m,)-array
            The outcome variables at which we evaluate the estimated conditional
            densities.
            
        x_eval: (m,d)-array
            The covariates at which we evaluate the estimated conditional
            densities.
            
        kern: str
            The name of the kernel function. (Default: kern="epanechnikov".)
            
        b: float
            The bandwidth parameter for KDE. (Default: b=None.)
    
    Return
    ----------
        cond_est: (m,)-array
            The estimated conditional densities at the m query points.
    '''
    if y_eval is None:
        y_eval = Y
    if x_eval is None:
        x_eval = X
    
    reg_hat = reg_mod.fit(X, Y)
    y_pred = reg_hat.predict(x_eval)
    
    # The KDE of the evaluation residuals is evaluated at themselves. With cross-fitting, a KDE
    # of the in-sample training residuals is too narrow when reg_mod overfits, and KDE1D is zero
    # outside the range of its data, so that many held-out points would get zero density.
    cond_est = KDE1D(x=y_eval-y_pred, data=y_eval-y_pred, kern=kern, h=b)
    return cond_est


def CondDenEst(Y, X, reg_mod, y_eval=None, x_eval=None, kern='gaussian', b=None, 
               poly_ext=False):
    '''
    Conditional density estimation via nonparametric regression on the kernel-smoothed 
    outcome variables.
    
    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.
            
        X: (n,d)-array
            The d-dimensional covariates of n observations.
            
        reg_mod: scikit-learn model or any python model that can use ".fit()" and ".predict()"
            The conditional mean outcome (or regression) model of Y given X.
            
        y_eval: (m,)-array
            The outcome variables on which we evaluate the estimated conditional
            densities.
            
        x_eval: (m,d)-array
            The covariates on which we evaluate the estimated conditional
            densities.
            
        kern: str
            The name of the kernel function. (Default: kern="gaussian".)
            
        b: float
            The bandwidth parameter for KDE. (Default: b=None.)
        
        poly_ext: boolean
            The indicator of whether polynomial features are generated from the 
            current covariates. (Default: poly_ext=False.)
    
    Return
    ----------
        cond_est: (m,)-array
            The estimated conditional densities at the m query points.
    '''
    n = X.shape[0]
    
    if b is None:
        # Apply Silverman's rule of thumb to select the bandwidth parameter 
        b = (4/3)**(1/5)*(n**(-1/5))*np.std(Y)
        print("The current bandwidth for the conditional density estimator is "+ str(b) + ".\n")
    
    if y_eval is None:
        y_eval = Y
    if x_eval is None:
        x_eval = X
    
    kern, sigmaK_sq, K_sq = KernelRetrieval(kern)
    cond_est = np.zeros((y_eval.shape[0],))
    if poly_ext:
        X_inter = PolynomialFeatures(degree=3, interaction_only=False, 
                                     include_bias=True).fit_transform(X)
        x_eval_inter = PolynomialFeatures(degree=3, interaction_only=False, 
                                          include_bias=True).fit_transform(x_eval)
    else:
        X_inter = X
        x_eval_inter = x_eval
    
    # Estimate the conditional density by fitting the kernelized outcomes
    for i in range(y_eval.shape[0]):
        Y_kern = kern((Y - y_eval[i])/b)/b
        # Each query has a different response; reset fitted/warm-start state.
        reg_hat = fresh_model(reg_mod).fit(X_inter, Y_kern)
        y_pred = reg_hat.predict(x_eval_inter[i,:].reshape(1,-1))
        cond_est[i] = y_pred[0]
    
    return cond_est
    


# Density integration for the corrected derivative estimators.


class GaussianKDE:
    """Product Gaussian KDE with separate coordinate bandwidths."""
    def __init__(self, data, bandwidth=None):
        self.data = np.asarray(data, dtype=float)
        if self.data.ndim == 1:
            self.data = self.data[:, None]
        n, d = self.data.shape
        if bandwidth is None:
            bandwidth = (4 / (d + 2) / n) ** (1 / (d + 4)) * self.data.std(0)
        self.bandwidth = np.broadcast_to(bandwidth, (d,)).astype(float).copy()
        if np.any(self.bandwidth <= 0) or not np.all(np.isfinite(self.bandwidth)):
            raise ValueError("KDE bandwidth must be finite and positive in every coordinate")
        self.model = KernelDensity(bandwidth=1).fit(self.data / self.bandwidth)

    def pdf(self, query):
        q = np.asarray(query, dtype=float).reshape(-1, self.data.shape[1])
        return np.exp(self.model.score_samples(q / self.bandwidth)
                      - np.log(self.bandwidth).sum())


def integration_rule(data, bandwidth, size=1025, seed=0):
    """Lebesgue integration on a grid (d=1), importance quadrature otherwise."""
    s = np.asarray(data, dtype=float)
    if s.ndim == 1:
        s = s[:, None]
    b = np.broadcast_to(bandwidth, (s.shape[1],))
    if size < 3:
        raise ValueError("At least three integration points are required")
    if s.shape[1] == 1:
        nodes = np.linspace(s.min() - 6*b[0], s.max() + 6*b[0], size)[:, None]
        weights = np.full(size, (nodes[-1, 0]-nodes[0, 0])/(size-1))
        weights[[0, -1]] /= 2
    else:
        rng = np.random.default_rng(seed)
        nodes = s[rng.integers(len(s), size=size)] + rng.normal(size=(size, s.shape[1]))*b
        proposal = GaussianKDE(s, b).pdf(nodes)
        weights = 1/(size*proposal)
    return nodes, weights


def interior_rule(joint, t, nodes, weights, threshold):
    """Return normalized quadrature weights and an evaluation function for q(s|t)."""
    if not 0 <= threshold < 1:
        raise ValueError("The relative level-set threshold must satisfy 0 <= c < 1")
    density = joint.pdf(np.column_stack([np.full(len(nodes), t), nodes]))
    cutoff = threshold * density.max()
    retained = density >= cutoff
    mass = np.dot(weights, density*retained)
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("Empty interior set or invalid density integral")
    quadrature = weights*density*retained/mass

    def evaluate(s):
        z = joint.pdf(np.column_stack([np.full(len(s), t), s]))
        return z*(z >= cutoff)/mass

    return quadrature, evaluate, cutoff, mass
