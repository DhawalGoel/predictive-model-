"""
ADVANCED TECHNIQUES - MODEL IMPROVEMENT & OPTIMIZATION
=======================================================
Examples and templates for taking your models to the next level
"""

# ============================================================================
# ADVANCED TECHNIQUE 1: HYPERPARAMETER TUNING WITH GridSearchCV
# ============================================================================

"""
Hyperparameter Tuning finds the best configuration for your model.
Think of it as automated trial-and-error with all combinations.
"""

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import pandas as pd

# Create sample data
X, y = make_classification(n_samples=1000, n_features=10, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("="*70)
print("ADVANCED TECHNIQUE 1: HYPERPARAMETER TUNING (GridSearchCV)")
print("="*70)

# Define hyperparameter grid
param_grid = {
    'n_estimators': [50, 100, 200],      # Number of trees
    'max_depth': [5, 10, 15, None],      # Tree depth
    'min_samples_split': [2, 5, 10],     # Min samples to split
    'min_samples_leaf': [1, 2, 4],       # Min samples in leaf
    'bootstrap': [True, False]            # Sampling with/without replacement
}

# Create GridSearchCV object
# cv=5 means 5-fold cross-validation
# n_jobs=-1 uses all CPU cores
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid,
    cv=5,                           # 5-fold cross-validation
    scoring='roc_auc',              # Optimize for ROC-AUC
    n_jobs=-1,                      # Use all cores
    verbose=1
)

print("\nSearching for best hyperparameters...")
total_combos = 1
for v in param_grid.values():
    total_combos *= len(v)
print(f"Total combinations to try: {total_combos}")

# This will try all combinations and find the best
grid_search.fit(X_train, y_train)

print(f"\n✅ Best parameters found:")
for param, value in grid_search.best_params_.items():
    print(f"   {param}: {value}")

print(f"\nBest cross-validation score: {grid_search.best_score_:.4f}")
print(f"Test set score: {grid_search.score(X_test, y_test):.4f}")

# Use the best model
best_model = grid_search.best_estimator_
predictions = best_model.predict(X_test)

# ============================================================================
# ADVANCED TECHNIQUE 2: RANDOMIZED SEARCH (For Large Parameter Spaces)
# ============================================================================

print("\n\n" + "="*70)
print("ADVANCED TECHNIQUE 2: RANDOMIZED SEARCH")
print("="*70)

"""
When you have many hyperparameters, GridSearchCV becomes slow.
RandomizedSearchCV samples random combinations instead.
Much faster for large spaces!
"""

from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_dist = {
    'n_estimators': randint(50, 300),           # Random int between 50-300
    'max_depth': [5, 10, 15, 20, None],        # Still specify specific values
    'min_samples_split': randint(2, 20),       # Random int between 2-20
    'min_samples_leaf': randint(1, 10),        # Random int between 1-10
    'max_features': ['sqrt', 'log2']           # Feature sampling method
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_distributions=param_dist,
    n_iter=20,              # Try 20 random combinations (vs. all in GridSearch)
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42
)

print("Running randomized search (20 combinations)...")
random_search.fit(X_train, y_train)

print(f"\n✅ Best parameters found:")
for param, value in random_search.best_params_.items():
    print(f"   {param}: {value}")

print(f"Best cross-validation score: {random_search.best_score_:.4f}")

# ============================================================================
# ADVANCED TECHNIQUE 3: K-FOLD CROSS-VALIDATION
# ============================================================================

print("\n\n" + "="*70)
print("ADVANCED TECHNIQUE 3: K-FOLD CROSS-VALIDATION")
print("="*70)

"""
Cross-validation provides more robust performance estimates than a single train-test split.
It uses multiple train-test splits and averages the results.
"""

from sklearn.model_selection import cross_val_score, cross_validate
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, roc_auc_score

# Basic cross-validation
print("\nSimple K-Fold Cross-Validation (k=5):")
model = RandomForestClassifier(n_estimators=100, random_state=42)
cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')

print(f"Fold scores:       {cv_scores}")
print(f"Mean score:        {cv_scores.mean():.4f}")
print(f"Std deviation:     {cv_scores.std():.4f}")
print(f"95% CI:            [{cv_scores.mean() - 1.96*cv_scores.std():.4f}, {cv_scores.mean() + 1.96*cv_scores.std():.4f}]")

# Multiple metrics cross-validation
print("\n\nMultiple Metrics Cross-Validation:")
scoring = {
    'accuracy': make_scorer(accuracy_score),
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0),
    'roc_auc': make_scorer(roc_auc_score)
}

cv_results = cross_validate(model, X_train, y_train, cv=5, scoring=scoring)

results_df = pd.DataFrame({
    'Fold': range(1, 6),
    'Accuracy': cv_results['test_accuracy'],
    'Precision': cv_results['test_precision'],
    'Recall': cv_results['test_recall'],
    'ROC-AUC': cv_results['test_roc_auc']
})

print(results_df.to_string(index=False))
print(f"\nMean Accuracy:  {cv_results['test_accuracy'].mean():.4f} ± {cv_results['test_accuracy'].std():.4f}")
print(f"Mean Precision: {cv_results['test_precision'].mean():.4f} ± {cv_results['test_precision'].std():.4f}")
print(f"Mean Recall:    {cv_results['test_recall'].mean():.4f} ± {cv_results['test_recall'].std():.4f}")
print(f"Mean ROC-AUC:   {cv_results['test_roc_auc'].mean():.4f} ± {cv_results['test_roc_auc'].std():.4f}")

# ============================================================================
# ADVANCED TECHNIQUE 4: HANDLING CLASS IMBALANCE WITH SMOTE
# ============================================================================

print("\n\n" + "="*70)
print("ADVANCED TECHNIQUE 4: HANDLING CLASS IMBALANCE (SMOTE)")
print("="*70)

"""
SMOTE (Synthetic Minority Over-sampling Technique) creates synthetic examples
of the minority class to balance the dataset.
"""

try:
    from imblearn.over_sampling import SMOTE
    
    print("\nClass distribution BEFORE SMOTE:")
    print(f"Class 0: {sum(y_train == 0)} samples ({sum(y_train == 0)/len(y_train)*100:.1f}%)")
    print(f"Class 1: {sum(y_train == 1)} samples ({sum(y_train == 1)/len(y_train)*100:.1f}%)")
    
    # Apply SMOTE
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    
    print("\nClass distribution AFTER SMOTE:")
    print(f"Class 0: {sum(y_train_balanced == 0)} samples ({sum(y_train_balanced == 0)/len(y_train_balanced)*100:.1f}%)")
    print(f"Class 1: {sum(y_train_balanced == 1)} samples ({sum(y_train_balanced == 1)/len(y_train_balanced)*100:.1f}%)")
    
    # Train model on balanced data
    balanced_model = RandomForestClassifier(n_estimators=100, random_state=42)
    balanced_model.fit(X_train_balanced, y_train_balanced)
    
    print(f"\nModel performance with balanced data:")
    print(f"Test accuracy: {balanced_model.score(X_test, y_test):.4f}")
    
except ImportError:
    print("\nNote: imbalanced-learn not installed")
    print("Install with: pip install imbalanced-learn")

# ============================================================================
# ADVANCED TECHNIQUE 5: FEATURE SELECTION
# ============================================================================

print("\n\n" + "="*70)
print("ADVANCED TECHNIQUE 5: FEATURE SELECTION")
print("="*70)

"""
Feature selection reduces the number of features to improve:
- Model interpretability
- Training speed
- Generalization
- Reduce overfitting
"""

from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.preprocessing import StandardScaler

# Method 1: SelectKBest - Select top K best features
print("\nMethod 1: SelectKBest (Top 5 features)")
selector = SelectKBest(score_func=f_classif, k=5)
X_train_selected = selector.fit_transform(X_train, y_train)
X_test_selected = selector.transform(X_test)

selected_features = selector.get_support()
print(f"Selected feature indices: {[i for i, s in enumerate(selected_features) if s]}")
print(f"Feature scores: {selector.scores_}")

# Train model with selected features
model_selected = RandomForestClassifier(n_estimators=100, random_state=42)
model_selected.fit(X_train_selected, y_train)
print(f"Accuracy with 5 selected features: {model_selected.score(X_test_selected, y_test):.4f}")
print(f"Accuracy with all 10 features:      {RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train).score(X_test, y_test):.4f}")

# Method 2: Recursive Feature Elimination (RFE)
print("\n\nMethod 2: Recursive Feature Elimination (RFE)")
rfe = RFE(estimator=RandomForestClassifier(n_estimators=100, random_state=42), n_features_to_select=5)
X_train_rfe = rfe.fit_transform(X_train, y_train)
X_test_rfe = rfe.transform(X_test)

print(f"Selected feature indices: {[i for i, s in enumerate(rfe.support_) if s]}")
print(f"Feature ranking: {rfe.ranking_}")

# ============================================================================
# ADVANCED TECHNIQUE 6: ENSEMBLE METHODS - STACKING
# ============================================================================

print("\n\n" + "="*70)
print("ADVANCED TECHNIQUE 6: ENSEMBLE METHODS - STACKING")
print("="*70)

"""
Stacking combines multiple models by training a meta-learner on their predictions.
Often gives better results than any single model.
"""

from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Define base models
base_models = [
    ('lr', LogisticRegression(max_iter=1000, random_state=42)),
    ('dt', DecisionTreeClassifier(max_depth=10, random_state=42)),
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42))
]

# Define meta-learner
meta_learner = LogisticRegression(random_state=42)

# Create stacking classifier
stacking_clf = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_learner,
    cv=5  # Use 5-fold cross-validation for training meta-learner
)

print("Training stacking ensemble...")
stacking_clf.fit(X_train, y_train)

print(f"Stacking ensemble accuracy: {stacking_clf.score(X_test, y_test):.4f}")

# Compare with individual models
print(f"\nComparison:")
for name, model in base_models:
    model.fit(X_train, y_train)
    print(f"{name.ljust(15)}: {model.score(X_test, y_test):.4f}")
print(f"{'Stacking'.ljust(15)}: {stacking_clf.score(X_test, y_test):.4f}")

# ============================================================================
# ADVANCED TECHNIQUE 7: THRESHOLD OPTIMIZATION
# ============================================================================

print("\n\n" + "="*70)
print("ADVANCED TECHNIQUE 7: THRESHOLD OPTIMIZATION")
print("="*70)

"""
By default, classification uses 0.5 probability threshold.
We can adjust this to optimize for precision, recall, or other metrics.
"""

from sklearn.metrics import precision_recall_curve
import numpy as np

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Get probability predictions
y_proba = model.predict_proba(X_test)[:, 1]

# Calculate precision and recall for different thresholds
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

# Find F1-score for each threshold
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
best_threshold_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_threshold_idx] if best_threshold_idx < len(thresholds) else 0.5

print(f"\nDefault threshold: 0.50")
print(f"Optimal threshold for F1: {best_threshold:.4f}")
print(f"F1-score at default: {2 * (precision[np.argmin(np.abs(thresholds - 0.5))] * recall[np.argmin(np.abs(thresholds - 0.5))]) / (precision[np.argmin(np.abs(thresholds - 0.5))] + recall[np.argmin(np.abs(thresholds - 0.5))]) if np.argmin(np.abs(thresholds - 0.5)) < len(f1_scores) else f1_scores[0]:.4f}")
print(f"F1-score at optimal: {f1_scores[best_threshold_idx]:.4f}")

# Use optimized threshold
y_pred_optimized = (y_proba >= best_threshold).astype(int)
from sklearn.metrics import accuracy_score, precision_score, recall_score
print(f"\nWith optimized threshold ({best_threshold:.4f}):")
print(f"Accuracy:  {accuracy_score(y_test, y_pred_optimized):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_optimized, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_optimized, zero_division=0):.4f}")

# ============================================================================
# ADVANCED TECHNIQUE 8: LEARNING CURVES
# ============================================================================

print("\n\n" + "="*70)
print("ADVANCED TECHNIQUE 8: LEARNING CURVES")
print("="*70)

"""
Learning curves show how model performance improves with more training data.
Helps diagnose bias (underfitting) vs variance (overfitting).
"""

from sklearn.model_selection import learning_curve

def plot_learning_curve_analysis(model, X, y):
    """Analyze learning curve to identify bias vs variance issues"""
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=5,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='roc_auc'
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)
    
    gap = val_mean[-1] - train_mean[-1]
    
    print(f"\nTraining set score (final): {train_mean[-1]:.4f}")
    print(f"Validation set score (final): {val_mean[-1]:.4f}")
    print(f"Gap (overfitting indicator): {gap:.4f}")
    
    if gap > 0.05:
        print("\n⚠️ High variance (overfitting) detected!")
        print("   Solutions: Add more data, reduce model complexity, increase regularization")
    elif train_mean[-1] - val_mean[-1] > 0.1:
        print("\n⚠️ High bias (underfitting) detected!")
        print("   Solutions: Increase model complexity, add features, reduce regularization")
    else:
        print("\n✅ Good bias-variance balance")
    
    return train_sizes, train_mean, train_std, val_mean, val_std

print("\nAnalyzing learning curves...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
plot_learning_curve_analysis(model, X_train, y_train)

# ============================================================================
# SUMMARY & RECOMMENDATIONS
# ============================================================================

print("\n\n" + "="*70)
print("SUMMARY: ADVANCED TECHNIQUES FOR MODEL IMPROVEMENT")
print("="*70)

summary = """
✅ TECHNIQUE 1: HYPERPARAMETER TUNING
   - GridSearchCV: Try all combinations (for small spaces)
   - RandomizedSearchCV: Random sampling (for large spaces)
   - Use cross-validation for robust evaluation

✅ TECHNIQUE 2: CROSS-VALIDATION
   - K-Fold provides better performance estimates
   - Multiple metrics give complete picture
   - Standard: 5-10 folds

✅ TECHNIQUE 3: CLASS IMBALANCE
   - SMOTE: Create synthetic minority examples
   - Class weights: Penalize wrong minority predictions
   - Adjust decision threshold: Trade precision for recall

✅ TECHNIQUE 4: FEATURE SELECTION
   - SelectKBest: Statistical tests
   - RFE: Recursive elimination
   - Improves interpretability and speed

✅ TECHNIQUE 5: ENSEMBLE METHODS
   - Stacking: Meta-learner on base model predictions
   - Voting: Democratic decision
   - Boosting: Sequential error correction

✅ TECHNIQUE 6: THRESHOLD OPTIMIZATION
   - Default: 0.5 (not always optimal)
   - Precision-focused: Higher threshold
   - Recall-focused: Lower threshold

✅ TECHNIQUE 7: LEARNING CURVES
   - Diagnose bias vs variance
   - Guide data collection decisions
   - Early stopping signal

WHEN TO USE EACH:

- Start simple → GridSearchCV + 5-fold CV
- Imbalanced data → SMOTE + balanced evaluation metrics
- Many features → Feature selection
- Need best accuracy → Stacking/Ensemble
- High precision required → Threshold optimization
- Overfitting issues → Learning curves + regularization
- Large hyperparameter space → RandomizedSearchCV

TYPICAL IMPROVEMENT WORKFLOW:

1. Baseline model (simple model, basic train-test split)
2. Cross-validation (more robust evaluation)
3. Hyperparameter tuning (GridSearchCV)
4. Feature selection (reduce complexity)
5. Ensemble methods (combine strengths)
6. Threshold tuning (business optimization)
7. Monitor & retrain (production readiness)
"""

print(summary)

print("="*70)
print("All advanced techniques demonstrated successfully!")
print("="*70)
