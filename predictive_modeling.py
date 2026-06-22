"""
Predictive Modeling using Machine Learning
=========================================
A comprehensive project demonstrating supervised learning with:
- Data generation and preprocessing
- Multiple algorithms: Linear Regression, Decision Trees, Random Forest
- Train-test split and model evaluation
- Visualizations: Confusion matrices, ROC curves, feature importance
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, accuracy_score,
    roc_curve, auc, roc_auc_score, precision_recall_curve
)
from sklearn.datasets import make_classification
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. DATA GENERATION AND EXPLORATION
# ============================================================================
print("="*70)
print("PREDICTIVE MODELING PROJECT - SUPERVISED LEARNING")
print("="*70)

# Create a realistic dataset for binary classification
# Dataset: Predicting customer churn
X, y = make_classification(
    n_samples=1000,           # 1000 samples
    n_features=10,            # 10 features
    n_informative=8,          # 8 informative features
    n_redundant=2,            # 2 redundant features
    n_clusters_per_class=2,
    weights=[0.7, 0.3],       # Imbalanced dataset (70% class 0, 30% class 1)
    random_state=42
)

# Create feature names for interpretability
feature_names = [
    'Customer_Age', 'Account_Length', 'Monthly_Charges',
    'Total_Charges', 'Contract_Month', 'Internet_Usage',
    'Support_Calls', 'Payment_Delay', 'Service_Quality', 'Satisfaction'
]

# Create DataFrame
df = pd.DataFrame(X, columns=feature_names)
df['Churn'] = y

print("\n1. DATASET OVERVIEW")
print("-" * 70)
print(f"Dataset shape: {df.shape}")
print(f"Features: {len(feature_names)}")
print(f"Classes: {np.unique(y)}")
print(f"Class distribution:\n{df['Churn'].value_counts()}")
print(f"\nFirst few rows:\n{df.head()}")
print(f"\nStatistical summary:\n{df.describe()}")

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================
print("\n\n2. DATA PREPROCESSING")
print("-" * 70)

# Separate features and target
X = df.drop('Churn', axis=1).values
y = df['Churn'].values

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")
print(f"Training set class distribution: {np.bincount(y_train)}")
print(f"Test set class distribution: {np.bincount(y_test)}")

# Feature scaling (important for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed (StandardScaler)")

# ============================================================================
# 3. MODEL TRAINING AND EVALUATION
# ============================================================================
print("\n\n3. MODEL TRAINING AND EVALUATION")
print("-" * 70)

models = {}
predictions = {}
probabilities = {}

# Model 1: Logistic Regression
print("\n📊 MODEL 1: LOGISTIC REGRESSION")
print("-" * 70)
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
models['Logistic Regression'] = lr_model

lr_pred = lr_model.predict(X_test_scaled)
lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]
predictions['Logistic Regression'] = lr_pred
probabilities['Logistic Regression'] = lr_prob

lr_accuracy = accuracy_score(y_test, lr_pred)
print(f"Accuracy: {lr_accuracy:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, lr_pred, target_names=['No Churn', 'Churn']))

# Model 2: Decision Tree
print("\n📊 MODEL 2: DECISION TREE")
print("-" * 70)
dt_model = DecisionTreeClassifier(
    max_depth=8,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)
dt_model.fit(X_train, y_train)
models['Decision Tree'] = dt_model

dt_pred = dt_model.predict(X_test)
dt_prob = dt_model.predict_proba(X_test)[:, 1]
predictions['Decision Tree'] = dt_pred
probabilities['Decision Tree'] = dt_prob

dt_accuracy = accuracy_score(y_test, dt_pred)
print(f"Accuracy: {dt_accuracy:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, dt_pred, target_names=['No Churn', 'Churn']))

# Model 3: Random Forest
print("\n📊 MODEL 3: RANDOM FOREST")
print("-" * 70)
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
models['Random Forest'] = rf_model

rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]
predictions['Random Forest'] = rf_pred
probabilities['Random Forest'] = rf_prob

rf_accuracy = accuracy_score(y_test, rf_pred)
print(f"Accuracy: {rf_accuracy:.4f}")
print(f"\nClassification Report:")
print(classification_report(y_test, rf_pred, target_names=['No Churn', 'Churn']))

# ============================================================================
# 4. MODEL COMPARISON
# ============================================================================
print("\n\n4. MODEL COMPARISON")
print("-" * 70)

accuracies = {
    'Logistic Regression': lr_accuracy,
    'Decision Tree': dt_accuracy,
    'Random Forest': rf_accuracy
}

for model_name, accuracy in accuracies.items():
    print(f"{model_name:20s}: {accuracy:.4f}")

best_model_name = max(accuracies, key=accuracies.get)
print(f"\n✅ Best performing model: {best_model_name}")

# ============================================================================
# 5. VISUALIZATIONS
# ============================================================================
print("\n\n5. GENERATING VISUALIZATIONS")
print("-" * 70)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create a figure with multiple subplots
fig = plt.figure(figsize=(20, 12))

# ---- CONFUSION MATRICES ----
model_list = ['Logistic Regression', 'Decision Tree', 'Random Forest']
for idx, model_name in enumerate(model_list, 1):
    ax = plt.subplot(3, 3, idx)
    cm = confusion_matrix(y_test, predictions[model_name])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    ax.set_title(f'Confusion Matrix - {model_name}', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')

# ---- ROC CURVES ----
for idx, model_name in enumerate(model_list, 4):
    ax = plt.subplot(3, 3, idx)
    fpr, tpr, _ = roc_curve(y_test, probabilities[model_name])
    roc_auc = auc(fpr, tpr)
    
    ax.plot(fpr, tpr, linewidth=2.5, label=f'ROC (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier')
    ax.set_xlabel('False Positive Rate', fontsize=10)
    ax.set_ylabel('True Positive Rate', fontsize=10)
    ax.set_title(f'ROC Curve - {model_name}', fontsize=12, fontweight='bold')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

# ---- ACCURACY COMPARISON ----
ax = plt.subplot(3, 3, 7)
model_names = list(accuracies.keys())
accuracy_values = list(accuracies.values())
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
bars = ax.bar(model_names, accuracy_values, color=colors, edgecolor='black', linewidth=1.5)
ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
ax.set_title('Model Accuracy Comparison', fontsize=12, fontweight='bold')
ax.set_ylim([0, 1])
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
ax.grid(axis='y', alpha=0.3)
plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha='right')

# ---- FEATURE IMPORTANCE (Random Forest) ----
ax = plt.subplot(3, 3, 8)
feature_importance = rf_model.feature_importances_
indices = np.argsort(feature_importance)[::-1][:10]
top_features = [feature_names[i] for i in indices]
top_importance = feature_importance[indices]

ax.barh(top_features, top_importance, color='#45B7D1', edgecolor='black', linewidth=1.5)
ax.set_xlabel('Importance', fontsize=11, fontweight='bold')
ax.set_title('Top 10 Feature Importance\n(Random Forest)', fontsize=12, fontweight='bold')
ax.invert_yaxis()
for i, v in enumerate(top_importance):
    ax.text(v, i, f' {v:.3f}', va='center', fontweight='bold', fontsize=9)

# ---- PRECISION-RECALL CURVE ----
ax = plt.subplot(3, 3, 9)
for model_name in model_list:
    precision, recall, _ = precision_recall_curve(y_test, probabilities[model_name])
    ax.plot(recall, precision, linewidth=2.5, marker='o', markersize=6, 
            label=model_name, alpha=0.7)

ax.set_xlabel('Recall', fontsize=11, fontweight='bold')
ax.set_ylabel('Precision', fontsize=11, fontweight='bold')
ax.set_title('Precision-Recall Curves', fontsize=12, fontweight='bold')
ax.legend(loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/model_evaluation.png', dpi=300, bbox_inches='tight')
print("✅ Saved: model_evaluation.png")

# ============================================================================
# 6. DETAILED PERFORMANCE METRICS
# ============================================================================
print("\n\n6. DETAILED PERFORMANCE METRICS")
print("-" * 70)

for model_name in model_list:
    print(f"\n{model_name.upper()}")
    print("-" * 50)
    
    y_pred = predictions[model_name]
    y_prob = probabilities[model_name]
    
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}")
    print(f"Recall:      {recall:.4f}")
    print(f"F1-Score:    {f1:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"ROC-AUC:     {roc_auc:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {tn}")
    print(f"  False Positives: {fp}")
    print(f"  False Negatives: {fn}")
    print(f"  True Positives:  {tp}")

# ============================================================================
# 7. EXAMPLE PREDICTIONS
# ============================================================================
print("\n\n7. EXAMPLE PREDICTIONS ON NEW DATA")
print("-" * 70)

# Create a sample customer profile
sample_customer = np.array([[
    45,    # Customer_Age
    24,    # Account_Length
    65.5,  # Monthly_Charges
    1572,  # Total_Charges
    12,    # Contract_Month
    450,   # Internet_Usage
    2,     # Support_Calls
    0,     # Payment_Delay
    4.2,   # Service_Quality
    3.8    # Satisfaction
]]).reshape(1, -1)

print(f"\nSample Customer Profile:")
print(f"{'Age:':<20} 45 years")
print(f"{'Account Length:':<20} 24 months")
print(f"{'Monthly Charges:':<20} $65.50")
print(f"{'Service Quality:':<20} 4.2/5")
print(f"{'Satisfaction:':<20} 3.8/5")

# Scale sample for Logistic Regression
sample_scaled = scaler.transform(sample_customer)

print(f"\nPredictions:")
print(f"{'Logistic Regression:':<25} {rf_model.predict(sample_customer)[0]} (Churn: {lr_model.predict_proba(sample_scaled)[0][1]:.2%})")
print(f"{'Decision Tree:':<25} {dt_model.predict(sample_customer)[0]} (Churn: {dt_model.predict_proba(sample_customer)[0][1]:.2%})")
print(f"{'Random Forest:':<25} {rf_model.predict(sample_customer)[0]} (Churn: {rf_model.predict_proba(sample_customer)[0][1]:.2%})")

# ============================================================================
# 8. SUMMARY AND KEY LEARNINGS
# ============================================================================
print("\n\n" + "="*70)
print("KEY LEARNINGS - SUPERVISED LEARNING & MODEL EVALUATION")
print("="*70)

summary = """
✅ ALGORITHMS USED:
   1. Logistic Regression: Linear model for binary classification
   2. Decision Tree: Non-linear, interpretable tree-based model
   3. Random Forest: Ensemble of decision trees (typically best performer)

✅ TRAIN-TEST SPLIT:
   - 80% training data for model learning
   - 20% test data for unbiased performance evaluation
   - Stratified split to maintain class distribution

✅ EVALUATION METRICS:
   - Accuracy: Overall correctness of predictions
   - Precision: When model predicts churn, how often is it correct?
   - Recall: Of actual churns, how many did model identify?
   - F1-Score: Harmonic mean of precision and recall
   - ROC-AUC: Trade-off between true positive and false positive rates

✅ VISUALIZATIONS:
   - Confusion Matrix: Shows True/False Positives and Negatives
   - ROC Curve: Model's ability to distinguish between classes
   - Accuracy Comparison: Which model performs best?
   - Feature Importance: Which features drive predictions?
   - Precision-Recall: Different perspectives on model performance

✅ KEY INSIGHTS:
   - Random Forest typically outperforms other models on complex data
   - Feature scaling crucial for distance-based algorithms (Logistic Regression)
   - Class imbalance can affect model performance
   - ROC-AUC is better metric than accuracy for imbalanced datasets
   - Feature importance helps understand model decisions

✅ NEXT STEPS:
   - Hyperparameter tuning using GridSearchCV or RandomizedSearchCV
   - Cross-validation for more robust performance estimates
   - Handling class imbalance with SMOTE or class weights
   - Feature engineering to create more informative features
   - Ensemble methods combining multiple models
"""

print(summary)
print("="*70)
print("✅ PROJECT COMPLETED SUCCESSFULLY!")
print("="*70)
