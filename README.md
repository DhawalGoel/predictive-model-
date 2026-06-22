# Predictive Modeling Using Machine Learning

## 📋 Project Overview

This project demonstrates **supervised learning** with practical implementation of multiple machine learning algorithms to predict binary outcomes (customer churn prediction in this case).

**Goal**: Build, train, evaluate, and compare different ML models to understand their strengths and weaknesses.

---

## 🎯 Key Objectives Achieved

✅ **Algorithm Implementation**: Linear Regression, Decision Trees, Random Forest  
✅ **Model Training**: 80-20 train-test split with stratification  
✅ **Performance Evaluation**: Multiple metrics and comprehensive analysis  
✅ **Visualizations**: Confusion matrices, ROC curves, feature importance  
✅ **Practical Insights**: Real-world application to customer churn prediction  

---

## 📊 Dataset Details

### Dataset Characteristics
- **Total Samples**: 1,000 customer records
- **Features**: 10 predictive features
- **Target Variable**: Customer Churn (Binary: 0 = No Churn, 1 = Churn)
- **Class Distribution**: 70% No Churn, 30% Churn (imbalanced)

### Feature Description
| Feature | Description |
|---------|-------------|
| Customer_Age | Age of customer in years |
| Account_Length | Months since account creation |
| Monthly_Charges | Monthly service charges ($) |
| Total_Charges | Cumulative charges paid ($) |
| Contract_Month | Contract length in months |
| Internet_Usage | Monthly internet usage (GB) |
| Support_Calls | Number of support calls made |
| Payment_Delay | Count of late/delayed payments |
| Service_Quality | Service quality rating (1-5) |
| Satisfaction | Customer satisfaction score (1-5) |

### Data Split
- **Training Set**: 800 samples (70% class 0, 30% class 1)
- **Test Set**: 200 samples (70% class 0, 30% class 1)
- **Method**: Stratified train-test split to maintain class distribution

---

## 🤖 Models Implemented

### 1. Logistic Regression
**Type**: Linear binary classifier  
**When to Use**: When you need interpretable, fast predictions with linear relationships  
**Advantages**:
- Simple and interpretable
- Fast to train and predict
- Works well with standardized features
- Probabilistic output (confidence scores)

**Disadvantages**:
- Assumes linear relationship
- Sensitive to feature scaling
- Poor performance on non-linear data

**Performance**:
- **Accuracy**: 71.50%
- **ROC-AUC**: 0.7733
- **Precision**: 54.84%
- **Recall**: 28.33%

---

### 2. Decision Tree
**Type**: Non-linear, tree-based classifier  
**When to Use**: When you need interpretable models with non-linear relationships  
**Advantages**:
- Handles non-linear relationships
- No feature scaling required
- Provides feature importance
- Works with mixed data types
- Easy to interpret and visualize

**Disadvantages**:
- Prone to overfitting
- High variance (small data changes → big tree changes)
- Can be unstable
- Biased toward high-cardinality features

**Performance**:
- **Accuracy**: 81.50%
- **ROC-AUC**: 0.8496
- **Precision**: 71.70%
- **Recall**: 63.33%

---

### 3. Random Forest
**Type**: Ensemble of decision trees  
**When to Use**: When you need robust, high-accuracy predictions with non-linear data  
**Advantages**:
- Reduces overfitting through ensemble averaging
- Provides reliable feature importance
- Handles non-linear relationships well
- Works without feature scaling
- Very robust and flexible

**Disadvantages**:
- Less interpretable than single tree
- Slower training and prediction (more trees)
- More hyperparameters to tune
- Uses more memory

**Performance**:
- **Accuracy**: 86.00% ⭐ **BEST**
- **ROC-AUC**: 0.9331 ⭐ **BEST**
- **Precision**: 88.10%
- **Recall**: 61.67%

---

## 📈 Model Evaluation Metrics

### Accuracy
- **Definition**: Correct predictions / Total predictions
- **Formula**: (TP + TN) / (TP + TN + FP + FN)
- **When to Use**: Balanced datasets
- **Limitation**: Misleading with imbalanced data

### Precision
- **Definition**: True positives / (True positives + False positives)
- **Question**: "Of predicted churners, how many actually churned?"
- **Use Case**: When false positives are costly
- **Example**: Marketing campaign - don't want to waste money on non-churners

### Recall (Sensitivity)
- **Definition**: True positives / (True positives + False negatives)
- **Question**: "Of actual churners, how many did we identify?"
- **Use Case**: When false negatives are costly
- **Example**: Disease detection - missing a patient is dangerous

### F1-Score
- **Definition**: Harmonic mean of precision and recall
- **Formula**: 2 × (Precision × Recall) / (Precision + Recall)
- **Use Case**: Balanced view of precision-recall trade-off
- **Range**: 0-1 (higher is better)

### ROC-AUC (Receiver Operating Characteristic)
- **Definition**: Area under the curve of TPR vs FPR
- **Range**: 0-1 (higher is better; 0.5 = random classifier)
- **Advantage**: Works well with imbalanced datasets
- **Interpretation**: Probability that model ranks random positive higher than random negative

### Confusion Matrix
Shows 4 outcomes:
```
                 Predicted No Churn    Predicted Churn
Actual No Churn         TN                  FP
Actual Churn            FN                  TP
```

---

## 📊 Visualizations Explained

### 1. Confusion Matrices (Top Row)
Shows the breakdown of correct and incorrect predictions for each model.
- **Green diagonal** = Correct predictions
- **Red off-diagonal** = Incorrect predictions

### 2. ROC Curves (Middle Row)
- **X-axis**: False Positive Rate (Type I error)
- **Y-axis**: True Positive Rate (Recall)
- **Higher curve** = Better model
- **AUC value** = Single number summary (0-1)

### 3. Accuracy Comparison (Bottom Left)
Bar chart comparing test accuracy across all three models.

### 4. Feature Importance (Bottom Middle)
Top 10 most important features for Random Forest.
- Shows which features drive predictions
- Importance = how much feature decreases impurity across all splits

### 5. Precision-Recall Curves (Bottom Right)
- **X-axis**: Recall (TPR)
- **Y-axis**: Precision
- Shows trade-off between catching more positives vs. predicting accurately
- **Higher curve** = Better model

---

## 🔍 Model Comparison & Results

| Metric | Logistic Regression | Decision Tree | Random Forest |
|--------|-------------------|----------------|---------------|
| Accuracy | 71.50% | 81.50% | **86.00%** ⭐ |
| Precision | 54.84% | 71.70% | **88.10%** ⭐ |
| Recall | 28.33% | 63.33% | 61.67% |
| F1-Score | 37.36% | 67.26% | **72.55%** ⭐ |
| Specificity | 90.00% | 89.29% | **96.43%** ⭐ |
| ROC-AUC | 77.33% | 84.96% | **93.31%** ⭐ |

### 🏆 Winner: Random Forest
**Why?**
- Highest accuracy (86%)
- Highest ROC-AUC (93.31%)
- Best precision (88.10%)
- Most robust on imbalanced data
- Balanced performance across metrics

---

## 💡 Key Learnings & Insights

### 1. Algorithm Selection Matters
- **Linear Regression**: Simple but underfits on complex data
- **Decision Tree**: Better but can overfit
- **Random Forest**: Ensemble approach wins

### 2. Feature Scaling Importance
- Essential for Logistic Regression
- Not needed for tree-based models
- Always apply before distance-based algorithms

### 3. Handling Imbalanced Data
- Stratified split maintains class distribution
- ROC-AUC better than accuracy for imbalanced data
- Consider SMOTE or class weights if imbalance is severe

### 4. Train-Test Split
- 80-20 split is standard
- Prevents overfitting assessment
- Ensures unbiased performance evaluation

### 5. Evaluation Strategy
- Never use just one metric
- Consider business context (precision vs. recall)
- Use ROC-AUC for imbalanced datasets
- Confusion matrix reveals actual errors

---

## 🚀 Next Steps for Improvement

### 1. Hyperparameter Tuning
```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
grid_search.fit(X_train, y_train)
```

### 2. Cross-Validation
```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5)
print(f"CV Scores: {scores}")
print(f"Mean: {scores.mean()}, Std: {scores.std()}")
```

### 3. Handle Class Imbalance
```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
```

### 4. Feature Engineering
- Create interaction features
- Polynomial features
- Domain-specific features
- Feature selection with SelectKBest

### 5. Ensemble Methods
- Gradient Boosting (XGBoost, LightGBM)
- Stacking multiple models
- Voting classifiers

---

## 📁 Project Files

### 1. **predictive_modeling.py**
Main Python script containing:
- Data generation and exploration
- Data preprocessing and scaling
- Model training (3 algorithms)
- Comprehensive evaluation
- Visualizations generation
- Performance metrics reporting

**Run**: `python predictive_modeling.py`

### 2. **model_evaluation.png**
Comprehensive visualization dashboard with:
- 3 Confusion matrices
- 3 ROC curves
- Accuracy comparison
- Feature importance chart
- Precision-recall curves

### 3. **README.md** (This file)
Complete documentation including:
- Project overview
- Dataset details
- Algorithm explanations
- Metric definitions
- Results and insights
- Improvement suggestions

---

## 🛠️ Installation & Dependencies

### Required Libraries
```bash
pip install numpy pandas scikit-learn matplotlib seaborn
```

### Versions Used
- Python 3.8+
- scikit-learn 0.24+
- pandas 1.2+
- numpy 1.20+
- matplotlib 3.3+
- seaborn 0.11+

---

## 📚 Understanding Each Metric

### Why Multiple Metrics?
Different use cases require different focus:

**Spam Detection** → Prioritize Precision
- False positives (legitimate email marked spam) are annoying

**Disease Screening** → Prioritize Recall
- False negatives (missing disease) are dangerous

**Business Churn** → Balanced approach
- Both FP (wasting retention efforts) and FN (losing customers) are costly

---

## 🎓 Learning Outcomes

After completing this project, you understand:

✅ **Supervised Learning**: How to build predictive models from labeled data  
✅ **Algorithm Selection**: When to use which algorithm  
✅ **Model Evaluation**: How to properly assess model performance  
✅ **Train-Test Split**: Why and how to split data correctly  
✅ **Feature Scaling**: When and how to normalize features  
✅ **Metrics Interpretation**: What different metrics tell us  
✅ **Visualization**: How to communicate model performance effectively  
✅ **Imbalanced Data**: Challenges and solutions  

---

## 🔗 Real-World Applications

This project framework applies to:
- **Customer Churn**: Telecom, SaaS, streaming services
- **Fraud Detection**: Credit cards, insurance, e-commerce
- **Disease Prediction**: Healthcare, screening programs
- **Loan Default**: Banking, lending platforms
- **Email Classification**: Spam detection, categorization
- **Credit Scoring**: Finance, lending decisions
- **Employee Attrition**: HR, retention strategies

---

## 📝 Notes

1. **Data Generated**: Using `make_classification` for reproducibility
2. **Random State**: Set to 42 for consistent results
3. **Imbalanced Classes**: Real-world scenario (70-30 split)
4. **Feature Names**: Domain-relevant for interpretability
5. **Visualizations**: Professional quality, publication-ready

---

## 🎯 Conclusion

This project demonstrates the complete machine learning workflow:
1. **Understand** the problem and data
2. **Prepare** data for modeling
3. **Train** multiple algorithms
4. **Evaluate** with multiple metrics
5. **Visualize** results effectively
6. **Compare** and select best model
7. **Interpret** and communicate findings

**Key Takeaway**: Always use multiple models and metrics for robust evaluation!

---

## 📧 Questions?

For clarifications on:
- **Algorithms**: See algorithm-specific sections
- **Metrics**: Refer to evaluation metrics table
- **Implementation**: Check Python comments in main script
- **Visualizations**: See visualization explanations

---

**Project Status**: ✅ Complete  
**Best Model**: Random Forest (86% accuracy, 93.31% ROC-AUC)  
**Files Generated**: 3 (Python script, PNG visualization, MD documentation)
