"""Bayesian hierarchical survival modeling."""
import pymc as pm
import numpy as np

def bayesian_survival_model(data, config):
    """Fit Bayesian hierarchical survival model with specified priors."""
    with pm.Model() as model:
        # Study-level random effects
        tau = pm.HalfCauchy('tau', beta=1.0)
        study_effects = pm.Normal('study_effects', mu=0, sigma=tau, 
                                  shape=data['n_studies'])
        
        # Baseline hazard (Weibull shape and scale)
        alpha = pm.Gamma('alpha', alpha=2, beta=1)
        lambda_baseline = pm.Gamma('lambda', alpha=2, beta=1)
        
        # Regression coefficients
        beta_age = pm.Normal('beta_age', mu=0, sigma=2.5)
        beta_stage = pm.Normal('beta_stage', mu=0, sigma=2.5)
        beta_histology = pm.Normal('beta_histology', mu=0, sigma=2.5)
        
        # Linear predictor
        eta = (study_effects[data['study_id']] + 
               beta_age * data['age'] + 
               beta_stage * data['stage'] + 
               beta_histology * data['histology'])
        
        # Weibull likelihood
        lambda_i = lambda_baseline * pm.math.exp(eta)
        survival_time = pm.Weibull('survival', alpha=alpha, beta=lambda_i, 
                                   observed=data['survival_months'])
        
        # MCMC sampling
        trace = pm.sample(
            draws=5000,
            tune=2000,
            chains=4,
            return_inferencedata=True,
            target_accept=0.95
        )
        
        return model, trace

def check_convergence(trace):
    """Verify R-hat < 1.01 for all parameters."""
    import arviz as az
    rhat = az.rhat(trace)
    max_rhat = float(rhat.max())
    return max_rhat < 1.01, max_rhat
