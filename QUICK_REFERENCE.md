# QUICK REFERENCE: ADVANCED ML TECHNIQUES

## 🚀 Advanced Techniques Overview

This guide provides quick code snippets for implementing advanced machine learning techniques to improve model performance.

---

## 1️⃣ HYPERPARAMETER TUNING

### GridSearchCV (Exhaustive Search)
```python
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10]
}

grid = GridSearchCV(
    estimator=RandomForestClassifier(),
    param_grid=param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)

grid.fit(X_train, y_train)
print(grid.best_params_)      # Best configuration
print(grid.best_score_)        # Best CV score
print(grid.score(X_test, y_test))  # Test score
```

**When to use**: Small hyperparameter spaces (< 1000 combinations)

### RandomizedSearchCV (Random Sampling)
```python
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_dist = {
    'n_estimators': randint(50, 300),
    'max_depth': [5, 10, 15, 20, None],
    'min_samples_split': randint(2, 20)
}

random_search = RandomizedSearchCV(
    estimator=RandomForestClassifier(),
    param_distributions=param_dist,
    n_iter=20,  # Try 20 random combinations
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train, y_train)
```

**When to use**: Large hyperparameter spaces (> 1000 combinations)

---

## 2️⃣ CROSS-VALIDATION

### K-Fold Cross-Validation
```python
from sklearn.model_selection import cross_val_score

model = RandomForestClassifier(n_estimators=100, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')

print(f"Scores: {cv_scores}")
print(f"Mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
```

### Multiple Metrics
```python
from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score

scoring = {
    'accuracy': make_scorer(accuracy_score),
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': make_scorer(recall_score, zero_division=0),
    'roc_auc': 'roc_auc'
}

results = cross_validate(model, X, y, cv=5, scoring=scoring)

# View results for each fold
for metric in results:
    print(f"{metric}: {results[metric]}")
```

**Key points**:
- cv=5 or cv=10 is standard
- Higher cv = more robust but slower
- Keeps train-test leak impossible

---

## 3️⃣ HANDLING CLASS IMBALANCE

### SMOTE (Synthetic Minority Oversampling)
```python
from imblearn.over_sampling import SMOTE

print("Before SMOTE:")
print(f"Class 0: {sum(y_train == 0)}")
print(f"Class 1: {sum(y_train == 1)}")

smote = SMOTE(random_state=42)
X_balanced, y_balanced = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(f"Class 0: {sum(y_balanced == 0)}")
print(f"Class 1: {sum(y_balanced == 1)}")

# Train on balanced data
model.fit(X_balanced, y_balanced)
```

### Class Weights
```python
model = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',  # Auto-weight by class frequency
    random_state=42
)

model.fit(X_train, y_train)
```

### Combined Strategy
```python
from imblearn.pipeline import Pipeline as ImbPipeline

pipe = ImbPipeline([
    ('smote', SMOTE(random_state=42)),
    ('model', RandomForestClassifier(random_state=42))
])

pipe.fit(X_train, y_train)
```

---

## 4️⃣ FEATURE SELECTION

### Method 1: SelectKBest (Statistical)
```python
from sklearn.feature_selection import SelectKBest, f_classif

selector = SelectKBest(score_func=f_classif, k=5)
X_selected = selector.fit_transform(X_train, y_train)

# See which features selected
selected_features = selector.get_support()
print(f"Selected indices: {[i for i, s in enumerate(selected_features) if s]}")
print(f"Scores: {selector.scores_}")
```

### Method 2: RFE (Recursive Feature Elimination)
```python
from sklearn.feature_selection import RFE

rfe = RFE(
    estimator=RandomForestClassifier(n_estimators=100, random_state=42),
    n_features_to_select=5
)

X_rfe = rfe.fit_transform(X_train, y_train)
print(f"Selected features: {[i for i, s in enumerate(rfe.support_) if s]}")
```

### Method 3: Feature Importance
```python
# Train model and get importances
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Get top 10 features
importances = model.feature_importances_
top_indices = np.argsort(importances)[::-1][:10]
print(f"Top 10 features: {[feature_names[i] for i in top_indices]}")

# Use only top features
X_top = X_train[:, top_indices]
```

---

## 5️⃣ ENSEMBLE METHODS

### Stacking Classifiers
```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

base_models = [
    ('lr', LogisticRegression(max_iter=1000)),
    ('dt', DecisionTreeClassifier(max_depth=10)),
    ('rf', RandomForestClassifier(n_estimators=100))
]

meta_learner = LogisticRegression(random_state=42)

stacking = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_learner,
    cv=5
)

stacking.fit(X_train, y_train)
print(f"Score: {stacking.score(X_test, y_test):.4f}")
```

### Voting Classifier
```python
from sklearn.ensemble import VotingClassifier

voting = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression(max_iter=1000)),
        ('dt', DecisionTreeClassifier()),
        ('rf', RandomForestClassifier())
    ],
    voting='soft'  # Use probability averages
)

voting.fit(X_train, y_train)
```

---

## 6️⃣ THRESHOLD OPTIMIZATION

### Find Optimal Threshold
```python
from sklearn.metrics import precision_recall_curve
import numpy as np

# Get probability predictions
y_proba = model.predict_proba(X_test)[:, 1]

# Calculate metrics for all thresholds
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

# Find F1-score maximizing threshold
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

print(f"Best threshold: {best_threshold:.4f}")

# Use optimized threshold
y_pred_optimized = (y_proba >= best_threshold).astype(int)
```

### Threshold for Different Goals
```python
# High Precision (reduce false positives)
threshold_high_precision = 0.7  # More conservative

# High Recall (reduce false negatives)
threshold_high_recall = 0.3  # More aggressive

# Balanced (F1-score)
threshold_balanced = 0.5  # Or from precision_recall_curve
```

---

## 7️⃣ LEARNING CURVES & DIAGNOSTICS

### Plot Learning Curves
```python
from sklearn.model_selection import learning_curve
import matplotlib.pyplot as plt

train_sizes, train_scores, val_scores = learning_curve(
    model, X, y, cv=5,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='roc_auc'
)

train_mean = np.mean(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)

plt.plot(train_sizes, train_mean, label='Training score')
plt.plot(train_sizes, val_mean, label='Validation score')
plt.xlabel('Training Set Size')
plt.ylabel('Score')
plt.legend()
plt.show()
```

### Diagnose Bias vs Variance
```python
gap = val_mean[-1] - train_mean[-1]

if gap > 0.05:
    print("High variance (overfitting)!")
    print("Solutions: More data, reduce complexity, increase regularization")
elif train_mean[-1] - val_mean[-1] > 0.1:
    print("High bias (underfitting)!")
    print("Solutions: Increase complexity, add features, reduce regularization")
else:
    print("Good balance!")
```

---

## 8️⃣ PIPELINE FOR PRODUCTION

### Complete ML Pipeline
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Create pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train
pipeline.fit(X_train, y_train)

# Predict
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)

# With feature selection
from sklearn.feature_selection import SelectKBest, f_classif

pipeline_with_fs = Pipeline([
    ('feature_selection', SelectKBest(f_classif, k=5)),
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(random_state=42))
])
```

---

## 🎯 IMPROVEMENT CHECKLIST

- [ ] **Baseline**: Simple model + train-test split
- [ ] **CV**: Implement 5-fold cross-validation
- [ ] **Metrics**: Use multiple evaluation metrics
- [ ] **Tune**: GridSearchCV or RandomizedSearchCV
- [ ] **Imbalance**: Check class distribution, apply SMOTE if needed
- [ ] **Features**: Feature selection + engineering
- [ ] **Ensemble**: Try stacking or voting
- [ ] **Threshold**: Optimize for business objectives
- [ ] **Monitor**: Learning curves + bias-variance analysis
- [ ] **Production**: Create proper pipeline + save model

---

## 📊 TYPICAL IMPROVEMENT GAINS

| Technique | Typical Gain | Effort | Recommendation |
|-----------|-------------|--------|-----------------|
| Cross-validation | 0-5% | Low | Essential |
| Hyperparameter tuning | 2-10% | Medium | Recommended |
| Feature engineering | 5-20% | High | If domain expertise |
| SMOTE | 10-15% | Low | For imbalanced data |
| Ensemble methods | 3-8% | Medium | When possible |
| Feature selection | 2-5% | Low | For interpretability |
| Threshold optimization | 5-15% | Low | For specific metrics |

---

## 🚨 COMMON PITFALLS

1. **Data Leakage**: Don't fit scaler on full data
   ```python
   # ❌ Wrong
   scaler.fit(X)
   X_scaled = scaler.transform(X)
   train_test_split(X_scaled, y)
   
   # ✅ Correct
   X_train, X_test, y_train, y_test = train_test_split(X, y)
   scaler.fit(X_train)
   X_train_scaled = scaler.transform(X_train)
   X_test_scaled = scaler.transform(X_test)
   ```

2. **Hyperparameter on Test Set**: Use CV for tuning, never test set

3. **Ignoring Class Imbalance**: Always check `y.value_counts()`

4. **Single Metric**: Always use multiple metrics

5. **No Cross-Validation**: At least 5-fold CV required

---

## 📚 QUICK IMPORT REFERENCE

```python
# Core ML
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

# Model Selection
from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV,
    cross_val_score, cross_validate, learning_curve
)

# Preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# Feature Selection
from sklearn.feature_selection import SelectKBest, RFE

# Metrics
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, roc_auc_score,
    precision_recall_curve, make_scorer
)

# Class Imbalance
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
```

---

## 🎓 LEARNING RESOURCES

1. **Scikit-learn Documentation**: https://scikit-learn.org
2. **Cross-validation Guide**: https://scikit-learn.org/stable/modules/cross_validation.html
3. **Imbalanced-learn**: https://imbalanced-learn.org
4. **XGBoost Docs**: https://xgboost.readthedocs.io

---

## ✅ SUCCESS METRICS

Good model:
- ✅ Consistent CV scores (low std dev)
- ✅ Test score close to CV score
- ✅ Learning curve shows improvement
- ✅ Multiple metrics are balanced
- ✅ Business objectives achieved

Model needs improvement:
- ⚠️ Large gap between train and test
- ⚠️ One metric good, others poor
- ⚠️ Flat learning curve
- ⚠️ Test score much lower than CV score

---

**Last Updated**: 2024  
**Focus**: Practical implementation and quick reference  
**Level**: Intermediate to Advanced
