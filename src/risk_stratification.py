"""Ensemble risk stratification model."""
import numpy as np
import yaml
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

class EnsembleRiskModel:
    """Ensemble model combining XGBoost, Random Forest, and Logistic Regression."""
    
    def __init__(self, config_path='config/model_config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize models
        self.xgb_model = XGBRegressor(
            **self.config['ensemble']['xgboost'])
        
        self.rf_model = RandomForestRegressor(
            **self.config['ensemble']['random_forest'])
        
        self.lr_model = LogisticRegression(
            **self.config['ensemble']['logistic_regression'])
        
        self.weights = self.config['ensemble']['weights']
        
    def fit(self, X, y, eval_set=None):
        """Train all models."""
        self.xgb_model.fit(X, y, eval_set=eval_set, verbose=False)
        self.rf_model.fit(X, y)
        self.lr_model.fit(X, (y > y.median()).astype(int))
        return self
    
    def predict(self, X):
        """Generate ensemble predictions."""
        xgb_pred = self.xgb_model.predict(X)
        rf_pred = self.rf_model.predict(X)
        lr_pred = self.lr_model.predict_proba(X)[:, 1]
        
        ensemble_pred = (
            self.weights['xgboost'] * xgb_pred +
            self.weights['random_forest'] * rf_pred +
            self.weights['logistic_regression'] * lr_pred
        )
        return ensemble_pred
    
    def cross_validate(self, X, y, cv_folds):
        """Perform leave-one-study-out cross-validation."""
        scores = []
        for train_idx, test_idx in cv_folds:
            self.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = self.predict(X.iloc[test_idx])
            score = self._calculate_cindex(y.iloc[test_idx], pred)
            scores.append(score)
        return np.array(scores)
    
    @staticmethod
    def _calculate_cindex(y_true, y_pred):
        """Calculate Harrell's C-index."""
        from lifelines.utils import concordance_index
        return concordance_index(y_true, y_pred)
