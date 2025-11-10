"""Propensity score analysis and causal inference."""
from sklearn.linear_model import LogisticRegression
import numpy as np

def propensity_score_matching(df, treatment_col, covariates):
    """Perform propensity score matching."""
    # Estimate propensity scores
    ps_model = LogisticRegression(max_iter=1000, random_state=42)
    ps_model.fit(df[covariates], df[treatment_col])
    df['propensity_score'] = ps_model.predict_proba(df[covariates])[:, 1]
    
    # 1:1 nearest neighbor matching
    treated = df[df[treatment_col] == 1]
    control = df[df[treatment_col] == 0]
    
    matched_pairs = []
    for _, t_patient in treated.iterrows():
        distances = np.abs(control['propensity_score'] - t_patient['propensity_score'])
        match_idx = distances.idxmin()
        matched_pairs.append((t_patient.name, match_idx))
        control = control.drop(match_idx)
    
    return matched_pairs

def calculate_smd(df_matched, treatment_col, covariates):
    """Calculate standardized mean differences."""
    treated = df_matched[df_matched[treatment_col] == 1][covariates]
    control = df_matched[df_matched[treatment_col] == 0][covariates]
    
    smd = {}
    for var in covariates:
        mean_diff = treated[var].mean() - control[var].mean()
        pooled_sd = np.sqrt((treated[var].std()**2 + control[var].std()**2) / 2)
        smd[var] = mean_diff / pooled_sd if pooled_sd > 0 else 0
    
    return smd

def calculate_evalue(hr, ci_lower, ci_upper):
    """Calculate E-value for unmeasured confounding sensitivity."""
    if hr < 1:
        e_value_point = 1/hr + np.sqrt((1/hr) * ((1/hr) - 1))
        e_value_ci = 1/ci_upper + np.sqrt((1/ci_upper) * ((1/ci_upper) - 1))
    else:
        e_value_point = hr + np.sqrt(hr * (hr - 1))
        e_value_ci = ci_lower + np.sqrt(ci_lower * (ci_lower - 1))
    
    return {'point': e_value_point, 'ci_limit': e_value_ci}
