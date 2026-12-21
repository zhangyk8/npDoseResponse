# Code for the Paper

This folder contains the code, data, and synthesized results for the simulation studies and the case study in [[1]](#npdoseresponse).

- `NPDoseResponse.py` implements our integral estimator of the dose-response curve $m(t)$, the localized derivative estimator of $\theta(t)=m'(t)$, their bootstrap versions, the regression adjustment (RA) estimators, and the rule-of-thumb bandwidth selector `RoTBWLocalPoly`; `rbf.py` and `utils.py` contain the kernel functions and helper functions.
- `NPDoseResponse_Fast.py` contains vectorized versions of `DerivEffect`, `IntegEst`, and `RegAdjust` for given bandwidths. They give the same estimates as the original functions (up to about $10^{-11}$) and are roughly 10–15 times faster, so the simulation scripts use them.
- The same methods are available in the Python and R packages [npDoseResponse](https://github.com/zhangyk8/npDoseResponse).

## Requirements

Python 3 with `numpy`, `scipy`, `pandas`, `matplotlib`, and `pygam` (for the GAM-based RA estimators). The notebooks also use `seaborn`, `ray`, and `basemap` (for the county map).

## Workflow

1. Each simulation or bootstrap script is run as a Slurm array job through its `.sbatch` file. Each array task computes one bootstrap sample or one Monte Carlo replicate and saves its output to `./Results_New/`. Create the folders `out/` and `Results_New/` before submitting the jobs.
2. After all array tasks finish, the corresponding `Syn_*.py` script collects the outputs into `./Syn_Results/`. Failed or timed-out tasks can be found with `Check_Missing_Jobs.py`, which prints the array IDs to resubmit.
3. The figures are produced from `./Syn_Results/` and saved to `./Figures/`.

The synthesized results used in the paper are included in `Syn_Results/`, so all figures and tables can be reproduced without rerunning the simulations.

## Simulation Studies

- **Single confounder model:** $Y=T^2+T+1+10S+\epsilon$, $T=\sin(\pi S)+E$, with $S\sim\text{Uniform}[-1,1]$, $E\sim\text{Uniform}[-0.3,0.3]$, and $\epsilon\sim\mathcal{N}(0,1)$. Our estimators and the kernel-based RA estimator: `Single_Confounder_Model.py`. GAM-based RA estimator: `Single_Confounder_GAM.py`.
- **Nonlinear confounding model:** $Y=T^2+T+10Z+\epsilon$, $T=\cos(\pi Z^3)+Z/4+E$, $Z=4S_1+S_2$, with $(S_1,S_2)\sim\text{Uniform}[-1,1]^2$, $E\sim\text{Uniform}[-0.1,0.1]$, and $\epsilon\sim\mathcal{N}(0,1)$. Our estimators: `Nonlinear_Effect_Model1.py`. GAM-based RA estimator: `Nonlinear_Effect_Model_GAM.py`.
- **Linear confounding model** (not reported in the paper): `Linear_Confounding_Model.py`.
- **Synthesis and figures:** `Syn_Sim_Results.py` collects the outputs, and `Simulation Figures.ipynb` produces Figures 1–3.
- **Coverage of the bootstrap inference (Table 1):** `Coverage_Study.py` runs one Monte Carlo replicate per array task under the band-quadratic, band-sine, and single-sine designs, and `Syn_Coverage_Results.py` computes the empirical coverage probabilities and average widths (`Syn_Results/Coverage_Summary.csv` and `Syn_Results/Coverage_Table.tex`).
- **Heterogeneous treatment effects (Appendix C):** `Heterogeneous_Effect_Model.py` (our estimators) and `Heterogeneous_Effect_GAM.py` (GAM-based RA estimator), synthesized by `Syn_Hetero_Results.py`. `Hetero_Figures.py` produces Figure 5.

## Case Study: PM2.5 Exposure and Cardiovascular Mortality Rate (CMR)

We study the relationship between the PM2.5 concentration and the CMR in 2132 counties of the United States from 1990 to 2010. The data are from Wyatt et al. (2020) [[2]](#data) and are in `SES_PM25_CMR_data/`; the county-level averages are in `PM25_county_CMR_avg.csv`.

- Data preprocessing: `PM25_DataPreprocess.py`.
- Setting (i), local quadratic regression of $Y$ on $T$ only: `PM25_App_Tonly.py`.
- Setting (ii), our estimators adjusting for spatial locations: `PM25_App_TS.py`.
- Setting (iii), our estimators adjusting for spatial locations and socioeconomic covariates: `PM25_App_Full.py`.
- Synthesis: `Syn_PM25_App_Results.py`. Figure 4 is produced in `Real-World Applications.ipynb`.
- Bandwidth sensitivity analysis (Appendix D): `PM25_App_Undersmooth.py` and `Syn_PM25_Undersmooth_Results.py`. `PM25_Undersmooth_Figure.py` produces Figure 6.

## References

<a name="npdoseresponse">[1]</a> Y. Zhang, Y.-C. Chen, and A. Giessing (2024+). Nonparametric Inference on Dose-Response Curves Under Positivity Violations via Integrated Derivative Effects. [arXiv:2405.09003](https://arxiv.org/abs/2405.09003).

<a name="data">[2]</a> L. Wyatt, G. Peterson, T. Wade, L. Neas, and A. Rappold (2020). Annual PM2.5 and cardiovascular mortality rate data: Trends modified by county socioeconomic status in 2,132 US counties. _Data in Brief_ **30** 105318.
