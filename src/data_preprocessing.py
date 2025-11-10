"""Data preprocessing and standardization pipeline."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import IterativeImputer

def preprocess_data(df, config):
    """Preprocess appendiceal neoplasm patient data."""
    df_processed = df.copy()
    
    # Z-score standardization for continuous variables
    continuous_vars = ['age', 'year']
    scaler = StandardScaler()
    df_processed[continuous_vars] = scaler.fit_transform(df_processed[continuous_vars])
    
    # Log-transform survival time
    df_processed['log_survival'] = np.log1p(df_processed['survival_months'])
    df_processed['log_survival'] = StandardScaler().fit_transform(
        df_processed[['log_survival']])
    
    # Logit transform proportions
    proportion_vars = [col for col in df.columns if 'rate' in col or 'pct' in col]
    for var in proportion_vars:
        df_processed[f'{var}_logit'] = np.log(
            (df_processed[var] + 0.001) / (1 - df_processed[var] + 0.001))
    
    # One-hot encoding for categorical variables
    categorical_vars = ['histology', 'treatment', 'race']
    df_processed = pd.get_dummies(df_processed, columns=categorical_vars)
    
    # Multiple imputation (m=50)
    if df_processed.isnull().any().any():
        imputer = IterativeImputer(max_iter=50, random_state=42)
        df_processed_imp = imputer.fit_transform(df_processed)
        df_processed = pd.DataFrame(df_processed_imp, columns=df_processed.columns)
    
    return df_processed, scaler

def create_study_folds(df):
    """Create leave-one-study-out folds."""
    studies = df['study_id'].unique()
    folds = []
    for study in studies:
        train_idx = df[df['study_id'] != study].index
        test_idx = df[df['study_id'] == study].index
        folds.append((train_idx, test_idx))
    return folds
