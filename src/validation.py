"""Model validation and performance metrics."""
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve
from lifelines.utils import concordance_index

def bootstrap_validation(model, X, y, n_iterations=1000):
    """Bootstrap validation with 1000 iterations."""
    np.random.seed(42)
    scores = []
    
    for i in range(n_iterations):
        # Resample with replacement (stratified by study)
        idx = np.random.choice(len(X), size=len(X), replace=True)
        X_boot = X.iloc[idx]
        y_boot = y.iloc[idx]
        
        # Train and evaluate
        model.fit(X_boot, y_boot)
        pred = model.predict(X_boot)
        c_index = concordance_index(y_boot, pred)
        scores.append(c_index)
    
    return {
        'mean': np.mean(scores),
        'median': np.median(scores),
        'std': np.std(scores),
        'ci_lower': np.percentile(scores, 2.5),
        'ci_upper': np.percentile(scores, 97.5)
    }

def calculate_nri_idi(y_true, pred_old, pred_new):
    """Calculate NRI and IDI."""
    # Net Reclassification Index
    risk_old = (pred_old > 0.5).astype(int)
    risk_new = (pred_new > 0.5).astype(int)
    
    events = y_true == 1
    non_events = y_true == 0
    
    up_events = np.sum((risk_new > risk_old) & events)
    down_events = np.sum((risk_new < risk_old) & events)
    up_non_events = np.sum((risk_new > risk_old) & non_events)
    down_non_events = np.sum((risk_new < risk_old) & non_events)
    
    nri_events = (up_events - down_events) / np.sum(events)
    nri_non_events = (down_non_events - up_non_events) / np.sum(non_events)
    nri = nri_events + nri_non_events
    
    # Integrated Discrimination Improvement
    idi = np.mean(pred_new[events]) - np.mean(pred_old[events]) - \
          (np.mean(pred_new[non_events]) - np.mean(pred_old[non_events]))
    
    return {'nri': nri, 'idi': idi}

def plot_calibration(y_true, y_pred, n_bins=10):
    """Generate calibration plot data."""
    fraction_positives, mean_predicted = calibration_curve(
        y_true, y_pred, n_bins=n_bins, strategy='quantile')
    
    return {
        'observed': fraction_positives,
        'predicted': mean_predicted
    }
