#meta learner conditional dependence:
from ood_vimp_wrapper import * 
from permuCATE_vimp import *
from pathlib import Path 
import numpy as np 
import pandas as pd 
from sklearn.decomposition import PCA 
from sklearn.preprocessing import StandardScaler
from collections import Counter

def permuCATE_vimp_with_porisk(
    X, Y, W,
    model_registry=MODEL_REGISTRY,
    model_m="rf_regressor",
    model_e="logistic_classifier",
    model_tau="rf_regressor",
    model_nu="rf_regressor",
    model_nu_bi="logistic_classifier",
    model_nu_multi="multinomial_classifier",
    n_perm=100,
    test_size=0.5,
    seed=0,
    clip_e=0.01,
    normalize=False,
):
    X = np.asarray(X)
    Y = _as_1d(Y)
    W = _as_1d(W).astype(int)
    X_train, X_test, W_train, W_test, Y_train, Y_test = train_test_split(
        X, W, Y, test_size=test_size, stratify=W, random_state=seed
    )
    n, p = X.shape
    rng = np.random.default_rng(seed)
    outputs = permuCATE_fit_nuisance(
        X_train, Y_train, W_train,
        model_registry=model_registry,
        model_m=model_m, model_e=model_e, model_tau=model_tau,
        model_nu=model_nu, model_nu_bi=model_nu_bi, model_nu_multi=model_nu_multi,
        clip_e=clip_e, seed=seed,
    )
    tau_est = outputs["model_tau"]["predict"](outputs["model_tau_fit"], X_new=X_test)
    mu0_test = outputs["model_outcome0"]["predict"](outputs["mu0_fit"], X_new=X_test)
    mu1_test = outputs["model_outcome1"]["predict"](outputs["mu1_fit"], X_new=X_test)
    pi_test = np.clip(
        outputs["model_propensity_score"]["predict"](outputs["model_e_fit"], X_new=X_test),
        clip_e, 1 - clip_e,
    )
    po_risk_original = po_risk(tau_est, Y_test, W_test, mu0_test, mu1_test, pi_test)
    vimp = np.zeros(p, dtype=float)
    vimp_sd = np.zeros(p, dtype = float)
    vimp_median = np.zeros(p, dtype = float)
    for j in range(p):
        rng = np.random.default_rng(seed+j)
        nu_spec = outputs["nu_model"][j]["model_nu"]
        nu_fit = outputs["nu_model"][j]["model_nu_fit"]
        nu_hat = nu_spec["predict"](nu_fit, np.delete(X_test, j, axis=1)).ravel()
        residual = (X_test[:, j] - nu_hat).ravel()
        drops = np.zeros(n_perm, dtype=float)
        for k in range(n_perm):
            X_perm = X_test.copy()
            X_perm[:, j] = nu_hat + rng.permutation(residual)
            tau_perm = outputs["model_tau"]["predict"](outputs["model_tau_fit"], X_perm)
            drops[k] = po_risk(tau_perm, Y_test, W_test, mu0_test, mu1_test, pi_test) - po_risk_original
        vimp[j] = drops.mean()
        vimp_sd[j] = drops.std()
        vimp_median[j] = float(np.median(drops))
    #output the site-specific statistic:
    if normalize:
        return vimp / np.sum(vimp)
    return vimp, vimp_sd, vimp_median, po_risk_original


cfg = {
  'model_m': 'rf_regressor',
  'model_e': 'logistic_classifier',
  'model_registry': MODEL_REGISTRY,
  'n_perm': 100,
  'test_size': 0.3,
  'clip_e': 0.01,
  'normalize': False
}
def meta_feature_conditional_dependence(df_ctr, df_trt, cfg):
	#store the dict back to the dataframe which is very straightforward here.
	feature_names = df_ctr.columns.tolist()
	df_ctr = np.asarray(df_ctr)
	df_trt = np.asarray(df_trt)
	cd_vimp_dict = {}
	cs_vimp_dict = {}
	po_risk_dict = np.zeros_like(np.hstack([df_ctr, df_trt]))
    for i in range(df.shape[1]):
        Y = np.concatenate([df_ctr[:, i].ravel(),
        	df_trt[:, i].ravel()])
        T = np.concatenate([np.zeros(len(df_ctr)),
            np.ones(len(df_trt))])
        X_ref = np.delete(df_ctr, i, axis = 1)
        X_new = np.delete(df_trt, i, axis = 1)
        X = np.hstack([X_ref, X_new])
        model_m = cfg['model_m']
        model_e = cfg['model_e']
        model_registry = cfg['model_registry']
        vimp_mean, vimp_sd, vimp_median, po_risk = permuCATE_vimp(X, Y, T, **cfg)
        po_risk_dict[:, i] = po_risk.ravel()
        cd_vimp_dict[feature_names[i]] = [vimp_mean, vimp_sd, vimp_median]
        vimp_rf = RF_domain_classifier(X, T.astype(int), seed = i * 10)
        vimp_mmd_loco = MMD_LOCO(X_ref, X_new, seed = i * 11)
        cs_vimp_dict[feature_names[i]] = [vimp_rf, vimp_mmd_loco]
    return cs_vimp_dict, cd_vimp_dict













