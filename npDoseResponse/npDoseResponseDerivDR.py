# -*- coding: utf-8 -*-

# Author: Yikun Zhang
# Last Editing: Nov 22, 2026

# Description: This script contains the implementations of the IPW and doubly 
# robust estimators of the derivative of a dose-response curve with and without 
# the positivity condition.

import numpy as np
from .rbf import KernelRetrieval
from dataclasses import dataclass
from .utils1 import fresh_model, CondDenEst, CondDenEstKDE, GaussianKDE, integration_rule, interior_rule
from sklearn.model_selection import KFold

import torch
import torch.nn as nn
import torch.optim as optim

#=======================================================================================#
# Implementations of the proposed estimators that assume the positivity condition

## Define the neural network
class NeurNet(nn.Module):
    def __init__(self, input_size):
        super(NeurNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 100)  # First layer
        self.silu = nn.SiLU()
        self.fc2 = nn.Linear(100, 50) # Second layer
        self.fc3 = nn.Linear(50, 1)
        
        # Apply Kaiming initialization to each layer
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc2.weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.fc3.weight, nonlinearity='linear')
        
        self.double()

    def forward(self, x):
        x = self.silu(self.fc1(x))
        x = self.silu(self.fc2(x))
        x = self.fc3(x)
        return x
    

def train(mod, X_train, Y_train, lr=0.01, n_epochs=10, momentum=0.7, weight_decay=0,
          print_loss=True):
    '''
    Utility function for training the PyTorch neural network model via stochastic
    gradient descent.
    
    Parameters
    ----------
        mod: python class
            The neural network class defined by PyTorch.
            
        X_train: (n,d+1)-torch.Tensor
            The first column of "X_train" is the treatment/exposure variable, 
            while the other d columns are the confounding variables of n observations.
            
        Y_train: (n,)-torch.Tensor
            The outcome variables of n observations.
            
        lr: float
            The learning rate (Default: lr=0.01.)
            
        n_epochs: int
            The number of training epochs. (Default: n_epochs=10.)
            
        momentum: float
            The momentum factor (Default: momentum=0.7.)
            
        weight_decay: float
            The weight decay (L2 penalty) (Default: weight_decay=0.)
            
        print_loss: boolean
            An indicator of whether the training loss will be printed to the console.
            
    Return
    ----------
        model: python object
            The fitted model instance of a neural network class defined by PyTorch.
    '''
    # Initialize the model, loss function, and optimizer
    model = mod(input_size=X_train.shape[1])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device=device, dtype=torch.float64)
    X_train = X_train.to(device=device, dtype=torch.float64)
    Y_train = Y_train.to(device=device, dtype=torch.float64).reshape(-1, 1)
    if len(Y_train) != len(X_train):
        raise ValueError('X_train and Y_train must have the same number of observations')
    criterion = nn.MSELoss()    
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=momentum, 
                          weight_decay=weight_decay)
    
    for epoch in range(n_epochs):
        model.train()
        # Forward pass
        outputs = model(X_train)
        loss = criterion(outputs, Y_train)
        
        # Backward pass and optimization
        optimizer.zero_grad()    # Zero the gradients
        loss.backward()          # Backpropagate
        optimizer.step()         # Update weights
        if print_loss:
            print(f'Epoch [{epoch + 1}/{n_epochs}], Loss: {loss.item():.4f}')
        
    return model


def predict_with_derivative(model, X, delta=.01, batch_size=4096):
    """Outcome predictions and treatment derivatives for a matrix of queries.

    PyTorch neural networks use batched autodifferentiation; regression models
    with .predict(), including scikit-learn models, use centered differences
    with half-step delta at each query. Batching assumes a row-wise prediction function,
    as in NeurNet (no operations coupling different observations).
    """
    if hasattr(model, 'predict'):
        if delta <= 0:
            raise ValueError('delta must be positive')
        plus, minus = np.array(X, copy=True), np.array(X, copy=True)
        plus[:, 0] += delta
        minus[:, 0] -= delta
        return model.predict(X), (model.predict(plus)-model.predict(minus))/(2*delta)
    parameter = next(model.parameters())
    model.eval()
    means, betas = [], []
    for start in range(0, len(X), batch_size):
        z = torch.as_tensor(X[start:start+batch_size], dtype=parameter.dtype,
                            device=parameter.device).clone().detach().requires_grad_(True)
        y = model(z).reshape(-1)
        gradient = torch.autograd.grad(y.sum(), z)[0][:, 0]
        means.append(y.detach().cpu().numpy())
        betas.append(gradient.detach().cpu().numpy())
    return np.concatenate(means), np.concatenate(betas)


def multiplier_band(estimate, draws=999, alpha=.05, seed=0):
    """
    Gaussian multiplier band on the supplied finite grid, where nuisances stay fixed.
    """
    if draws < 2 or not 0 < alpha < 1:
        raise ValueError("Invalid multiplier draw count or significance level")
    if np.any(~np.isfinite(estimate.se)) or np.any(estimate.se <= 0):
        raise ValueError("Cannot studentize a zero or invalid standard error")
    rng = np.random.default_rng(seed)
    n = estimate.influence.shape[0]
    maxima = []
    for start in range(0, draws, 100):
        z = rng.normal(size=(min(100, draws-start), n))
        boot = z @ estimate.influence / n / estimate.se
        maxima.extend(np.max(np.abs(boot), axis=1))
    critical = np.quantile(maxima, 1-alpha)
    return critical, estimate.theta-critical*estimate.se, estimate.theta+critical*estimate.se


def RADRDeriv(Y, X, t_eval, mu, L=1, n_iter=1000, lr=0.1, multi_boot=False,
              B=1000, delta=0.01):
    '''
    Estimating the derivative of a dose-response curve through the regression 
    adjustment (or G-computation) form under the positivity condition.
    
    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.
            
        X: (n,d+1)-array
            The first column of X is the treatment/exposure variable, while 
            the other d columns are the confounding variables of n observations.
            
        t_eval: (m,)-array
            The coordinates of the m evaluation points.
            
        mu: a PyTorch neural network class or a regression model with .fit() and .predict()
            The conditional mean outcome (or regression) model of Y given X.
            PyTorch models use automatic differentiation; regression models,
            including scikit-learn models, use centered finite differences.
            
        L: int
            The number of data folds for cross-fitting. When L<= 1, no cross-fittings 
            are applied and the regression model is fitted on the entire dataset.
            (Default: L=1.)
            
        n_iter: int
            The number of iterations or training epochs of the neural network model.
            This parameter is used for PyTorch models. (Default: n_iter=1000.)
            
        lr: float
            The learning rate for PyTorch models. (Default: lr=0.1.)
            
        multi_boot: boolean
            An indicator of whether the multiplier bootstrap will be run. 
            (Default: multi_boot=False.)
            
        B: int
            The number of bootstrapping times. (Default: B=1000.)

        delta: float
            The positive half-step for centered finite differences of regression
            predictions. PyTorch models use automatic differentiation instead.
            (Default: delta=0.01.)
            
    Return
    ----------
        theta_est: (m,)-array
            The estimated derivative of the dose-response curve evaluated at 
            points "t_eval".
            
        mu_boot: (B,m)-array
            The estimated derivatives of the dose-response curves on bootstrapping 
            data evaluated at points "t_eval". (Only return this quantity when 
            "multi_boot=True".)

    Nonfinite derivative predictions are excluded at each dose, including in
    multiplier replicates. A dose with no finite predictions returns NaN.
    '''
    n = len(Y)
    indices = np.arange(n)
    if L <= 1:
        split = [(indices, indices)]
    else:
        split = list(KFold(n_splits=L, shuffle=True, random_state=0).split(X))
    mu_hat = np.zeros((n, len(t_eval)))
    beta_hat = np.zeros_like(mu_hat)
    for tr_ind, te_ind in split:
        if hasattr(mu, 'fit') and hasattr(mu, 'predict'):
            mu_fit = fresh_model(mu).fit(X[tr_ind], Y[tr_ind])
        else:
            mu_fit = train(mu, torch.as_tensor(X[tr_ind], dtype=torch.float64),
                           torch.as_tensor(Y[tr_ind, None], dtype=torch.float64),
                           lr=lr, n_epochs=n_iter)
        for i, t in enumerate(t_eval):
            X_eval = np.column_stack([np.full(len(te_ind), t), X[te_ind, 1:]])
            mu_hat[te_ind, i], beta_hat[te_ind, i] = predict_with_derivative(mu_fit, X_eval, delta)
    # Average over finite derivative predictions separately at each dose.
    valid = np.isfinite(beta_hat)
    n_valid = valid.sum(axis=0).astype(float)
    n_valid[n_valid == 0] = np.nan
    beta_hat = np.where(valid, beta_hat, 0.)
    theta_est = beta_hat.sum(axis=0) / n_valid
    if multi_boot:
        theta_boot = np.zeros((B, len(t_eval)))
        for b in range(B):
            Z = np.random.randn(n, len(t_eval)) + 1
            theta_boot[b] = (Z * beta_hat).sum(axis=0) / n_valid
        return theta_est, theta_boot
    return theta_est


def IPWDRDeriv(Y, X, t_eval, condTS_type, condTS_mod, L, h, kern="epanechnikov", 
               tau=0.001, b=None, self_norm=True):
    '''
    Estimating the derivative of a dose-response curve through the inverse 
    probability weighting (IPW) form under the positivity condition.
    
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
        theta_est: (m,)-array
            The estimated derivative of the dose-response curve evaluated at 
            points "t_eval".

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
    u = (X[:, :1] - np.asarray(t_eval)[None, :])/h
    with np.errstate(invalid='ignore'):
        IPW_hat = u * weight * Y[:, None] / (h * sigmaK_sq)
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
    theta_est = IPW_hat.sum(axis=0) / n_valid
    return theta_est


def DRDRDeriv(Y, X, t_eval, mu, condTS_type, condTS_mod, L, h, kern="epanechnikov", 
              n_iter=1000, lr=0.01, tau=0.001, b=None, self_norm=True, delta=0.01,
              return_influence=False):
    '''
    Estimating the derivative of a dose-response curve through the doubly robust
    (DR) form under the positivity condition.
    
    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.
            
        X: (n,d+1)-array
            The first column of X is the treatment/exposure variable, while 
            the other d columns are the confounding variables of n observations.
            
        t_eval: (m,)-array
            The coordinates of the m evaluation points.
            
        mu: a PyTorch neural network class or a regression model with .fit() and .predict()
            The conditional mean outcome (or regression) model of Y given X.
            PyTorch models use automatic differentiation; regression models,
            including scikit-learn models, use centered finite differences.
            
        condTS_type: str
            Specifying the model type for estimating the conditional density of
            the treatment variable T given the covariate vector S.
            
        condTS_mod: cikit-learn model or any python model that can use ".fit()" and ".predict()"
            The regression model for estimating the conditional density of T given S.
            
        L: int
            The number of data folds for cross-fitting. When L<= 1, no cross-fittings 
            are applied and the regression model is fitted on the entire dataset.
            (Default: L=1.)
            
        h: float
            The bandwidth parameter.
            
        kern: str
            The name of the kernel function. (Default: kern="epanechnikov".)
            
        n_iter: int
            The number of iterations or training epochs of the neural network model.
            This parameter is used for PyTorch models. (Default: n_iter=1000.)
            
        lr: float
            The learning rate for PyTorch models. (Default: lr=0.01.)
            
        tau: float
            The threshold value that lower bounds the estimated conditional density
            values. (Default: tau=0.001.)
            
        b: float
            The bandwidth parameter for the kernel-smoothed conditional density
            estimation methods. (Default: b=None.)
            
        self_norm: boolean
            An indicator of whether the self-normalized version is implemented.
            (Default: self_norm=True.)

        delta: float
            The positive half-step for centered finite differences of regression
            predictions. PyTorch models use automatic differentiation instead.
            (Default: delta=0.01.)
            
    Return
    ----------
        theta_est: (m,)-array
            The estimated derivative of the dose-response curve evaluated at 
            points "t_eval".
            
        sd_est: (m,)-array
            The estimated asymptotic stdndard deviation of the DR derivative 
            estimator evaluated at points "t_eval".

        influence: (n,m)-array, returned only when return_influence=True
            The centered influence values with sd_est = sqrt(sum(influence**2))/n,
            which can be passed to multiplier_band for simultaneous bands.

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
    mu_hat = np.zeros((n, len(t_eval)))
    beta_hat = np.zeros_like(mu_hat)
    for tr_ind, te_ind in split:
        if hasattr(mu, 'fit') and hasattr(mu, 'predict'):
            mu_fit = fresh_model(mu).fit(X[tr_ind], Y[tr_ind])
        else:
            mu_fit = train(mu, torch.as_tensor(X[tr_ind], dtype=torch.float64),
                           torch.as_tensor(Y[tr_ind, None], dtype=torch.float64),
                           lr=lr, n_epochs=n_iter)
        for i, t in enumerate(t_eval):
            X_eval = np.column_stack([np.full(len(te_ind), t), X[te_ind, 1:]])
            mu_hat[te_ind, i], beta_hat[te_ind, i] = predict_with_derivative(mu_fit, X_eval, delta)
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
    difference = X[:, :1] - np.asarray(t_eval)[None, :]
    with np.errstate(invalid='ignore'):
        residual = Y[:, None] - mu_hat - difference * beta_hat
        IPW_hat = difference * weight * residual / (h**2 * sigmaK_sq)
    # Use the same retained observations for correction, augmentation, and SE.
    valid = (np.isfinite(mu_hat) & np.isfinite(beta_hat) & np.isfinite(weight)
             & np.isfinite(Y[:, None]) & np.isfinite(IPW_hat))
    n_valid = valid.sum(axis=0).astype(float)
    n_valid[n_valid == 0] = np.nan
    weight = np.where(valid, weight, 0.)
    IPW_hat = np.where(valid, IPW_hat, 0.)
    beta_hat = np.where(valid, beta_hat, 0.)
    norm_w = weight.sum(axis=0) / n_valid
    if self_norm:
        # An undefined ratio at one dose should not stop the entire grid.
        norm_w[(~np.isfinite(norm_w)) | (norm_w <= 0)] = np.nan
        IPW_hat = IPW_hat / norm_w
    theta_hat = IPW_hat + beta_hat
    theta_est = theta_hat.sum(axis=0) / n_valid
    # Linearize the ratio to include the empirical correction for the self-normalized version.
    centered = theta_hat - theta_est
    if self_norm:
        centered -= (IPW_hat.sum(axis=0)/n_valid) * (weight/norm_w - 1)
    centered = np.where(valid, centered, 0.)
    var_est = centered**2 * h**3
    sd_est = np.sqrt(var_est.sum(axis=0)/(n_valid**2*h**3))
    if return_influence:
        # Rescale so that sd_est = sqrt(sum(influence**2))/n, as in multiplier_band.
        return theta_est, sd_est, centered * (n / n_valid)
    return theta_est, sd_est


def DRDerivCurve(Y, X, t_eval=None, est="RA", beta_mod=None, n_iter=1000, lr=0.01, 
                 condTS_type=None, condTS_mod=None, L=1, h=None, kern="epanechnikov", 
                 tau=0.001, h_cond=None, delta=0.01, self_norm=True, print_bw=True,
                 return_influence=False):
    '''
    Dose-response curve derivative estimation under the positivity condition.
    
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
            
        beta_mod: a PyTorch neural network class or a regression model with .fit() and .predict()
            The conditional mean outcome (or regression) model of Y given X.
            PyTorch models use automatic differentiation; regression models,
            including scikit-learn models, use centered finite differences.
            
        n_iter: int
            The number of iterations or training epochs of the neural network model.
            This parameter is used for PyTorch models. (Default: n_iter=1000.)
            
        lr: float
            The learning rate for PyTorch models. (Default: lr=0.01.)
            
        condTS_type: str
            Specifying the model type for estimating the conditional density of
            the treatment variable T given the covariate vector S.
            
        condTS_mod: cikit-learn model or any python model that can use ".fit()" and ".predict()"
            The regression model for estimating the conditional density of T given S.
            
        L: int
            The number of data folds for cross-fitting. When L<= 1, no cross-fittings 
            are applied and the regression model is fitted on the entire dataset.
            (Default: L=1.)
            
        h: float
            The bandwidth parameter for the IPW/DR estimator. (Default: h=None. 
            Then the Silverman's rule of thumb is applied; see Chen et al.(2016) 
            for details.)
            
        tau: float
            The threshold value that lower bounds the estimated conditional density
            values. (Default: tau=0.001.)
            
        h_cond: float
            The bandwidth parameter for the kernel-smoothed conditional density
            estimation methods. (Default: b=None.)

        delta: float
            The positive half-step for centered finite differences of regression
            predictions. PyTorch models use automatic differentiation instead.
            (Default: delta=0.01.)
            
        self_norm: boolean
            An indicator of whether the self-normalized version is implemented.
            (Default: self_norm=True.)
            
        print_bw: boolean
            The indicator of whether the current bandwidth parameters should be
            printed to the console. (Default: print_bw=True.)

        return_influence: boolean
            If True and est="DR", also return the (n,m)-array of centered influence
            values for multiplier_band. (Default: return_influence=False.)
    
    Return
    ----------
        theta_est: (m,)-array
            The estimated derivative of the dose-response curve evaluated at 
            points "t_eval".
            
        sd_est: (m,)-array (if est="DR")
            The estimated asymptotic stdndard deviation of the DR derivative 
            estimator evaluated at points "t_eval".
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
        theta_est = RADRDeriv(Y, X, t_eval, beta_mod, L=L, n_iter=n_iter,
                              lr=lr, delta=delta)
    elif est == "IPW":
        theta_est = IPWDRDeriv(Y, X, t_eval, condTS_type, condTS_mod, L, h, kern, 
                               tau, h_cond, self_norm)
    else:
        theta_est = DRDRDeriv(Y, X, t_eval, beta_mod, condTS_type, condTS_mod, L, 
                              h, kern, n_iter, lr, tau, h_cond, self_norm, delta=delta,
                              return_influence=return_influence)
    
    return theta_est


#=======================================================================================#
# Implementations of the proposed estimators without assuming the positivity 
# condition (work for additive confounding models)

def RADRDerivBC(Y, X, t_eval, mu, L=1, n_iter=1000, lr=0.01, h_bar=None, 
                kernT_bar="gaussian", print_bw=False):
    '''
    Estimating the derivative of a dose-response curve through the regression 
    adjustment (or G-computation) form without assuming the positivity condition,
    under an additive confounding model. The fitted outcome derivatives are
    averaged using Nadaraya-Watson treatment-kernel weights at each query dose.
    
    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.
            
        X: (n,d+1)-array
            The first column of X is the treatment/exposure variable, while 
            the other d columns are the confounding variables of n observations.
            
        t_eval: (m,)-array
            The coordinates of the m evaluation points.
            
        mu: a PyTorch neural network class or a regression model with .fit() and .predict()
            The conditional mean outcome (or regression) model of Y given X.
            Neural derivatives use automatic differentiation; other regression
            models use centered finite differences.
            
        L: int
            The number of data folds for cross-fitting. When L<= 1, no cross-fittings 
            are applied and the regression model is fitted on the entire dataset.
            (Default: L=1.)
            
        n_iter: int
            The number of iterations or training epochs of the neural network model.
            This parameter is used for PyTorch models. (Default: n_iter=1000.)
            
        lr: float
            The learning rate for PyTorch models. (Default: lr=0.01.)
            
        h_bar: float
            The positive treatment bandwidth for the Nadaraya-Watson conditional
            averaging of fitted derivatives. When h_bar=None, Silverman's rule
            of thumb is used: (4/3)**(1/5) * n**(-1/5) * std(X[:,0]).
            (Default: h_bar=None.)
            
        kernT_bar: str
            The name of the treatment kernel for the Nadaraya-Watson conditional
            average. (Default: kernT_bar="gaussian".)
            
        print_bw: boolean
            The indicator of whether the current bandwidth parameters should be
            printed to the console. (Default: print_bw=False.)
            
    Return
    ----------
        theta_C: (m,)-array
            The estimated derivative of the dose-response curve evaluated at 
            points "t_eval".
    '''
    n = len(Y)
    indices = np.arange(n)
    if L <= 1:
        split = [(indices, indices)]
    else:
        split = list(KFold(n_splits=L, shuffle=True, random_state=0).split(X))
    if h_bar is None:
        h_bar = (4/3)**(1/5) * n**(-1/5) * np.std(X[:, 0])
    if print_bw:
        print("The current bandwidth for the conditional CDF estimator is " + str(h_bar) + ".")
    kernel, _, _ = KernelRetrieval(kernT_bar)
    weight_mat = kernel((np.asarray(t_eval)[None, :] - X[:, :1]) / h_bar)
    mu_hat = np.zeros((n, len(t_eval)))
    beta_hat = np.zeros_like(mu_hat)
    for tr_ind, te_ind in split:
        if hasattr(mu, 'fit') and hasattr(mu, 'predict'):
            mu_fit = fresh_model(mu).fit(X[tr_ind], Y[tr_ind])
        else:
            mu_fit = train(mu, torch.as_tensor(X[tr_ind], dtype=torch.float64),
                           torch.as_tensor(Y[tr_ind, None], dtype=torch.float64),
                           lr=lr, n_epochs=n_iter)
        for i, t in enumerate(t_eval):
            X_eval = np.column_stack([np.full(len(te_ind), t), X[te_ind, 1:]])
            mu_hat[te_ind, i], beta_hat[te_ind, i] = predict_with_derivative(mu_fit, X_eval)
    # Exclude invalid predictions and their weights from both sums at each dose.
    valid = np.isfinite(beta_hat) & np.isfinite(weight_mat)
    weight_mat = np.where(valid, weight_mat, 0.)
    beta_hat = np.where(valid, beta_hat, 0.)
    norm_w = weight_mat.sum(axis=0)
    # Mark unsupported doses without discarding supported grid points.
    norm_w[(~np.isfinite(norm_w)) | (norm_w <= 0)] = np.nan
    return (weight_mat * beta_hat).sum(axis=0) / norm_w


@dataclass
class Estimate:
    theta: np.ndarray
    se: np.ndarray
    influence: np.ndarray  # unscaled, centered; se = sqrt(sum(IF**2))/n
    diagnostics: dict


def IPWDRDerivBC(Y, X, t_eval, L=1, h=None, kern="epanechnikov", b=None,
                 thres_val=0.75, self_norm=True, integration_points=1025,
                 seed=0, return_details=False):
    '''
    Estimating the derivative of a dose-response curve through the corrected
    inverse probability weighting (IPW) form without assuming the positivity
    condition, under an additive confounding model. A trimmed covariate density
    q(S|t) is normalized by integration separately within each training fold.

    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.

        X: (n,d+1)-array
            The first column of X is the treatment/exposure variable, while
            the other d columns are the confounding variables of n observations.

        t_eval: (m,)-array
            The coordinates of the m evaluation points.

        L: int
            The number of data folds for cross-fitting. When L<=1, the density
            model is fitted and evaluated on the entire dataset. Otherwise,
            densities and trimming thresholds are estimated on training folds
            and evaluated on the corresponding held-out observations.
            (Default: L=1.)

        h: float
            The positive treatment bandwidth for the derivative estimator.
            When h=None, h=1.25 * std(X[:,0]) * n**(-1/5) is used.
            (Default: h=None.)

        kern: str
            The name of the treatment kernel. The joint-density estimator uses
            Gaussian kernels regardless of this setting.
            (Default: kern="epanechnikov".)

        b: float or (d+1,)-array
            The positive bandwidth for the joint Gaussian KDE of (T,S). A scalar
            is used in every coordinate; an array specifies one bandwidth per
            coordinate. When b=None, coordinate-specific normal-reference
            bandwidths are computed from each training fold. (Default: b=None.)

        thres_val: float
            The relative trimming threshold, satisfying 0<=thres_val<1. At each
            query dose, retain covariate locations whose estimated joint density
            is at least thres_val times its maximum over the integration nodes,
            then normalize the retained density by its covariate integral.
            Thresholds are computed separately for each training fold and dose.
            (Default: thres_val=0.75.)

        self_norm: boolean
            Whether the IPW correction is divided by the mean density weight
            over valid observations within each held-out fold. The fold estimates
            are combined using their original fold sizes.
            (Default: self_norm=True.)

        integration_points: int
            The number of points for covariate integration. A trapezoidal grid
            is used with one covariate; importance integration is used with
            multiple covariates. (Default: integration_points=1025.)

        seed: int
            The random seed for cross-fitting and importance integration.
            (Default: seed=0.)

        return_details: boolean
            An indicator of whether to return an Estimate object containing
            the centered influence values and simulation density diagnostics.
            (Default: return_details=False.)

    Return
    ----------
        theta_est: (m,)-array
            The estimated derivative evaluated at points "t_eval". With
            heterogeneous treatment effects, the normalized interior density
            defines a weighted target that can differ from the full-population
            dose-response derivative.

        condST_full: (n,m)-array
            The untrimmed estimates of f(S_i|T=t_eval[j]), evaluated using the
            training fold associated with observation i. Rows follow the
            original observation order. These are not f(T_i|S_i) evaluations.

        result: Estimate, returned only when return_details=True
            An object containing theta, se, influence, and diagnostics instead
            of the default pair of arrays. The influence array has shape (n,m)
            and satisfies se=sqrt(sum(influence**2, axis=0))/n. Diagnostics
            contain the untrimmed conditional densities, trimming fractions,
            retained masses, effective sample sizes, and integration masses.
    '''
    Y, X, t_eval = np.asarray(Y, float), np.asarray(X, float), np.asarray(t_eval, float)
    n = X.shape[0]
    if (Y.shape != (n,) or X.ndim != 2 or t_eval.ndim != 1
            or not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y))
            or not np.all(np.isfinite(t_eval))):
        raise ValueError('Invalid outcome, design, or evaluation grid')
    if h is None:
        h = 1.25*np.std(X[:, 0])*n**(-1/5)
    if not np.isfinite(h) or h <= 0:
        raise ValueError('The treatment bandwidth must be finite and positive')
    kern, sigmaK_sq, _ = KernelRetrieval(kern)

    # Use one full-data fold when cross-fitting is not requested.
    indices = np.arange(n)
    if L <= 1:
        split = [(indices, indices)]
    else:
        split = list(KFold(n_splits=L, shuffle=True, random_state=seed).split(X))
    fold_sizes = np.array([len(te_ind) for _, te_ind in split])
    theta_fold = np.full((len(split), len(t_eval)), np.nan)
    influence = np.zeros((n, len(t_eval)))
    condST_full = np.zeros_like(influence)
    trimmed = np.zeros_like(influence, dtype=bool)
    local = np.abs(X[:, :1]-t_eval) <= h
    retained_mass = np.zeros_like(theta_fold)
    effective_size = np.zeros_like(theta_fold)
    quadrature_mass = np.zeros_like(theta_fold)

    for fold, (tr_ind, te_ind) in enumerate(split):
        # 1. Fit the joint density and construct covariate integration points.
        X_tr, X_te, Y_te = X[tr_ind], X[te_ind], Y[te_ind]
        joint = GaussianKDE(X_tr, b)
        nodes, int_weight = integration_rule(X_tr[:, 1:], joint.bandwidth[1:],
                                             integration_points, seed+fold)
        joint_den = joint.pdf(X_te)
        if np.any(joint_den <= 0) or not np.all(np.isfinite(joint_den)):
            raise ValueError('Joint KDE underflow; adjust bandwidth or evaluation region')

        for i, t in enumerate(t_eval):
            # 2. Normalize the trimmed covariate density by its integral.
            q_weight, _, cutoff, mass = interior_rule(joint, t, nodes, int_weight, thres_val)
            X_eval = np.column_stack([np.full(len(te_ind), t), X_te[:, 1:]])
            X_nodes = np.column_stack([np.full(len(nodes), t), nodes])
            joint_at_t = joint.pdf(X_eval)
            marginal_t = np.dot(int_weight, joint.pdf(X_nodes))
            condST_full[te_ind, i] = joint_at_t/marginal_t
            trimmed[te_ind, i] = joint_at_t < cutoff
            q_hat = joint_at_t*(joint_at_t >= cutoff)/mass
            retained_mass[fold, i] = mass/marginal_t
            quadrature_mass[fold, i] = q_weight.sum()

            # 3. Evaluate the corrected IPW numerator and denominator weights.
            u = (X_te[:, 0]-t)/h
            weight = kern(u)*q_hat/(h*joint_den)
            with np.errstate(invalid='ignore'):
                IPW_hat = u*weight*Y_te/(h*sigmaK_sq)
            valid = np.isfinite(weight) & np.isfinite(IPW_hat)
            n_valid = valid.sum()
            weight = np.where(valid, weight, 0.)
            IPW_hat = np.where(valid, IPW_hat, 0.)
            weight_sq = np.dot(weight, weight)
            effective_size[fold, i] = weight.sum()**2/weight_sq if weight_sq else 0.
            if n_valid == 0:
                influence[te_ind, i] = np.nan
                continue

            # 4. Estimate the fold correction and its centered influence values.
            correction = IPW_hat.sum()/n_valid
            if self_norm:
                norm_w = weight.sum()/n_valid
                if not np.isfinite(norm_w) or norm_w <= 0:
                    influence[te_ind, i] = np.nan
                    continue
                correction /= norm_w
                centered = (IPW_hat-correction*weight)/norm_w
            else:
                centered = np.where(valid, IPW_hat-correction, 0.)
            theta_fold[fold, i] = correction
            influence[te_ind, i] = (len(te_ind)/n_valid)*centered

    # Combine folds with their original evaluation-sample sizes.
    theta_est = np.sum(fold_sizes[:, None]*theta_fold, axis=0)/n
    sd_est = np.sqrt(np.sum(influence**2, axis=0))/n
    if return_details:
        diagnostics = dict(raw_conditional=condST_full,
            trimmed_fraction=trimmed.mean(axis=0),
            local_trimmed_fraction=np.sum(trimmed & local, axis=0)/np.maximum(local.sum(axis=0), 1),
            local_count=local.sum(axis=0), retained_probability=retained_mass.mean(axis=0),
            effective_size=effective_size.sum(axis=0), quadrature_mass=quadrature_mass,
            bandwidth=h, cross_fitted=L > 1)
        return Estimate(theta_est, sd_est, influence, diagnostics)
    return theta_est, condST_full


def DRDRDerivBC(Y, X, t_eval, mu, L=1, h=None, kern="epanechnikov", n_iter=1000,
                lr=0.01, b=None, thres_val=0.75, self_norm=True,
                integration_points=1025, seed=0, return_details=False):
    '''
    Estimating the derivative of a dose-response curve through the corrected
    doubly robust (DR) form without assuming the positivity condition, under an
    additive confounding model. The residual correction uses a normalized
    interior density q(S|t); the regression term integrates the fitted outcome
    derivative against the same q with respect to the covariate Lebesgue measure.

    Parameters
    ----------
        Y: (n,)-array
            The outcome variables of n observations.

        X: (n,d+1)-array
            The first column of X is the treatment/exposure variable, while
            the other d columns are the confounding variables of n observations.

        t_eval: (m,)-array
            The coordinates of the m evaluation points.

        mu: a PyTorch neural network class or a regression model with .fit() and .predict()
            The conditional mean outcome (or regression) model of Y given X.
            Neural derivatives use automatic differentiation; other regression
            models use centered finite differences.

        L: int
            The number of data folds for cross-fitting. When L<=1, the density
            and outcome models are fitted on the entire dataset. Otherwise,
            nuisance models, trimming thresholds, and regression integrals are
            computed from training folds, and residual corrections are evaluated
            on the corresponding held-out observations. (Default: L=1.)

        h: float
            The positive treatment bandwidth for the derivative estimator.
            When h=None, h=1.25 * std(X[:,0]) * n**(-1/5) is used.
            (Default: h=None.)

        kern: str
            The name of the treatment kernel. The joint-density estimator uses
            Gaussian kernels regardless of this setting.
            (Default: kern="epanechnikov".)

        n_iter: int
            The number of iterations or training epochs of the neural network
            model. This parameter is used for PyTorch models.
            (Default: n_iter=1000.)

        lr: float
            The learning rate for PyTorch models. (Default: lr=0.01.)

        b: float or (d+1,)-array
            The positive bandwidth for the joint Gaussian KDE of (T,S). A scalar
            is used in every coordinate; an array specifies one bandwidth per
            coordinate. When b=None, coordinate-specific normal reference
            bandwidths are computed from each training fold. (Default: b=None.)

        thres_val: float
            The relative trimming threshold, satisfying 0<=thres_val<1. At each
            query dose, retain covariate locations whose estimated joint density
            is at least thres_val times its maximum over the integration nodes,
            then normalize the retained density by its covariate integral.
            Thresholds are computed separately for each training fold and dose.
            (Default: thres_val=0.75.)

        self_norm: boolean
            Whether the residual correction is divided by the mean density
            weight over valid observations within each held-out fold. The
            regression integral uses the same normalized q. Fold estimates are
            combined using their original fold sizes. (Default: self_norm=True.)

        integration_points: int
            The number of points for covariate integration. A trapezoidal grid
            is used with one covariate; importance integration is used with
            multiple covariates. (Default: integration_points=1025.)

        seed: int
            The random seed for cross-fitting and importance integration.
            For DR, it also controls neural-network initialization within each
            fold. (Default: seed=0.)

        return_details: boolean
            An indicator of whether to return an Estimate object containing
            the centered influence values and simulation density diagnostics.
            (Default: return_details=False.)

    Return
    ----------
        theta_est: (m,)-array
            The estimated derivative evaluated at points "t_eval". With
            heterogeneous treatment effects, the normalized interior density
            defines a weighted target that can differ from the full-population
            dose-response derivative.

        sd_est: (m,)-array
            The estimated standard error of the DR derivative estimator at
            points "t_eval", treating the fitted nuisance functions as fixed.
            For self-normalization, it includes the empirical-denominator
            correction. Excluded held-out rows are also excluded from variance
            calculations, with the retained count used within each fold.

        result: Estimate, returned only when return_details=True
            An object containing theta, se, influence, and diagnostics instead
            of the default pair of arrays. The influence array has shape (n,m)
            and satisfies se=sqrt(sum(influence**2, axis=0))/n. Diagnostics
            contain the untrimmed conditional densities, trimming fractions,
            retained masses, effective sample sizes, and integration masses.
    '''
    Y, X, t_eval = np.asarray(Y, float), np.asarray(X, float), np.asarray(t_eval, float)
    n = X.shape[0]
    if (Y.shape != (n,) or X.ndim != 2 or t_eval.ndim != 1
            or not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y))
            or not np.all(np.isfinite(t_eval))):
        raise ValueError('Invalid outcome, design, or evaluation grid')
    if h is None:
        h = 1.25*np.std(X[:, 0])*n**(-1/5)
    if not np.isfinite(h) or h <= 0:
        raise ValueError('The treatment bandwidth must be finite and positive')
    kern, sigmaK_sq, _ = KernelRetrieval(kern)

    # Use one full-data fold when cross-fitting is not requested.
    indices = np.arange(n)
    if L <= 1:
        split = [(indices, indices)]
    else:
        split = list(KFold(n_splits=L, shuffle=True, random_state=seed).split(X))
    fold_sizes = np.array([len(te_ind) for _, te_ind in split])
    theta_fold = np.full((len(split), len(t_eval)), np.nan)
    influence = np.zeros((n, len(t_eval)))
    condST_full = np.zeros_like(influence)
    trimmed = np.zeros_like(influence, dtype=bool)
    local = np.abs(X[:, :1]-t_eval) <= h
    retained_mass = np.zeros_like(theta_fold)
    effective_size = np.zeros_like(theta_fold)
    quadrature_mass = np.zeros_like(theta_fold)

    for fold, (tr_ind, te_ind) in enumerate(split):
        # 1. Fit the outcome and joint-density models on the training fold.
        X_tr, X_te, Y_tr, Y_te = X[tr_ind], X[te_ind], Y[tr_ind], Y[te_ind]
        joint = GaussianKDE(X_tr, b)
        nodes, int_weight = integration_rule(X_tr[:, 1:], joint.bandwidth[1:],
                                             integration_points, seed+fold)
        torch.manual_seed(seed+fold)
        if hasattr(mu, 'fit') and hasattr(mu, 'predict'):
            mu_fit = fresh_model(mu).fit(X_tr, Y_tr)
        else:
            mu_fit = train(mu, torch.as_tensor(X_tr, dtype=torch.float64),
                           torch.as_tensor(Y_tr[:, None], dtype=torch.float64),
                           lr=lr, n_epochs=n_iter, print_loss=False)
        joint_den = joint.pdf(X_te)
        if np.any(joint_den <= 0) or not np.all(np.isfinite(joint_den)):
            raise ValueError('Joint KDE underflow; adjust bandwidth or evaluation region')

        for i, t in enumerate(t_eval):
            # 2. Normalize q and integrate the regression derivative against q.
            q_weight, _, cutoff, mass = interior_rule(joint, t, nodes, int_weight, thres_val)
            X_eval = np.column_stack([np.full(len(te_ind), t), X_te[:, 1:]])
            X_nodes = np.column_stack([np.full(len(nodes), t), nodes])
            joint_at_t = joint.pdf(X_eval)
            marginal_t = np.dot(int_weight, joint.pdf(X_nodes))
            condST_full[te_ind, i] = joint_at_t/marginal_t
            trimmed[te_ind, i] = joint_at_t < cutoff
            q_hat = joint_at_t*(joint_at_t >= cutoff)/mass
            retained_mass[fold, i] = mass/marginal_t
            quadrature_mass[fold, i] = q_weight.sum()
            mu_hat, beta_hat = predict_with_derivative(mu_fit, X_eval)
            _, beta_nodes = predict_with_derivative(mu_fit, X_nodes)
            # Zero-mass nodes do not contribute; positive-mass nodes cannot be dropped.
            RA_hat = np.dot(q_weight, np.where(q_weight != 0, beta_nodes, 0.))

            # 3. Evaluate the local-linear residual correction on held-out rows.
            u = (X_te[:, 0]-t)/h
            weight = kern(u)*q_hat/(h*joint_den)
            with np.errstate(invalid='ignore'):
                residual = Y_te-mu_hat-(X_te[:, 0]-t)*beta_hat
                IPW_hat = u*weight*residual/(h*sigmaK_sq)
            valid = (np.isfinite(weight) & np.isfinite(IPW_hat)
                     & np.isfinite(mu_hat) & np.isfinite(beta_hat))
            n_valid = valid.sum()
            weight = np.where(valid, weight, 0.)
            IPW_hat = np.where(valid, IPW_hat, 0.)
            weight_sq = np.dot(weight, weight)
            effective_size[fold, i] = weight.sum()**2/weight_sq if weight_sq else 0.
            if n_valid == 0 or not np.isfinite(RA_hat):
                influence[te_ind, i] = np.nan
                continue

            # 4. Add the regression integral and linearize the ratio correction.
            correction = IPW_hat.sum()/n_valid
            if self_norm:
                norm_w = weight.sum()/n_valid
                if not np.isfinite(norm_w) or norm_w <= 0:
                    influence[te_ind, i] = np.nan
                    continue
                correction /= norm_w
                centered = (IPW_hat-correction*weight)/norm_w
            else:
                centered = np.where(valid, IPW_hat-correction, 0.)
            theta_fold[fold, i] = correction+RA_hat
            influence[te_ind, i] = (len(te_ind)/n_valid)*centered

    # The regression integral is fixed conditional on the training fold.
    theta_est = np.sum(fold_sizes[:, None]*theta_fold, axis=0)/n
    sd_est = np.sqrt(np.sum(influence**2, axis=0))/n
    if return_details:
        diagnostics = dict(raw_conditional=condST_full,
            trimmed_fraction=trimmed.mean(axis=0),
            local_trimmed_fraction=np.sum(trimmed & local, axis=0)/np.maximum(local.sum(axis=0), 1),
            local_count=local.sum(axis=0), retained_probability=retained_mass.mean(axis=0),
            effective_size=effective_size.sum(axis=0), quadrature_mass=quadrature_mass,
            bandwidth=h, cross_fitted=L > 1)
        return Estimate(theta_est, sd_est, influence, diagnostics)
    return theta_est, sd_est


#=======================================================================================#

def RADRDerivSKLearn(Y, X, t_eval, mu, L=1, delta=0.01):
    '''
    Backward-compatible wrapper for npDoseResponse <= 0.0.10. RADRDeriv now accepts
    scikit-learn regression models directly, so this function calls RADRDeriv with the
    same arguments.
    '''
    return RADRDeriv(Y, X, t_eval, mu, L=L, delta=delta)


def DRDRDerivSKLearn(Y, X, t_eval, mu, condTS_type, condTS_mod, L, h, kern="epanechnikov",
                     tau=0.001, b=None, delta=0.01, self_norm=True):
    '''
    Backward-compatible wrapper for npDoseResponse <= 0.0.10. DRDRDeriv now accepts
    scikit-learn regression models directly, so this function calls DRDRDeriv with the
    same arguments.
    '''
    return DRDRDeriv(Y, X, t_eval, mu, condTS_type, condTS_mod, L, h, kern=kern, tau=tau,
                     b=b, delta=delta, self_norm=self_norm)
