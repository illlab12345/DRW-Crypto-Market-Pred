# Crypto Market Prediction Competition Solution

## Project Overview
This project is a quantitative finance competition focused on crypto market prediction, which uses machine learning algorithms to infer the return of cryptocurrencies within a specific future time window. It is a typical regression prediction problem, employing the Pearson correlation coefficient as the core evaluation metric to measure the goodness of fit between predicted values and actual values.
The competition link: https://www.kaggle.com/competitions/drw-crypto-market-prediction


## Project Structure
```
code/
├── Stacking.ipynb      # Model ensemble implementation
├── model_lgbimp.ipynb  # LightGBM model implementation
├── model_linear.ipynb  # Linear regression model implementation
├── model_tree.ipynb    # XGBoost tree model implementation
└── README.md           # Project documentation
```


## Tech Stack
- **Programming Language**: Python
- **Core Libraries**:
  - pandas: Data processing and analysis
  - numpy: Numerical computation
  - scikit-learn: Machine learning algorithm implementation
  - LightGBM: Gradient boosting tree model
  - XGBoost: High-performance gradient boosting tree model
  - scipy: Scientific computing (including correlation coefficient calculation)


## Dataset Introduction
The dataset is from the DRW Crypto Market Prediction Competition, including the following key contents:
- **Market Microstructure Features**: bid_qty, ask_qty, buy_qty, sell_qty, volume
- **Anonymous Features**: 780 features from X1 to X780
- **Target Variable**: label (future return)
- **Data Scale**: The training set contains 525,886 records and 785 features


## Implementation Methods

### 1. Data Preprocessing and Optimization

#### Memory Optimization
An efficient data type optimization function is implemented to significantly reduce memory usage by downcasting numerical types:
```python
def reduce_memory_usage(df):
    """Optimize DataFrame memory usage by downcasting numerical column types"""
    # Reduce memory usage by converting float64 to float32 or float16
    # Optimization effect: Training set reduced from 3.08GB to 0.77GB (74.9% reduction)
```

#### Data Cleaning
- Missing value handling: 0-filling or median-filling strategy
- Outlier handling: Replace infinite values to ensure numerical stability


### 2. Feature Engineering
A rich set of features driven by market microstructure theory is designed:

#### Order Flow Features
- Net order flow and standardized metrics
- Order flow imbalance measures
- Buy-sell pressure indicators

#### Liquidity Depth Features
- Total depth and depth imbalance
- Relative bid-ask spread
- Depth-to-volume ratio

#### Advanced Microstructure Features
- Kyle Lambda price impact measure
- Flow toxicity indicators
- Trading information content
- Market efficiency indicators

#### Nonlinear Transformation and Interaction Features
- Logarithmic, square, square root transformations
- Feature crossing and interaction terms
- Statistical aggregation features


### 3. Model Design
Three complementary base models are implemented:

#### LightGBM Model
- Efficient implementation based on gradient boosting decision trees
- Strong feature importance analysis capability
- Supports GPU acceleration and distributed training

#### Linear Regression Model
- Captures linear relationships between features
- Feature selection strategy based on correlation coefficients
- Fast training speed and high interpretability

#### XGBoost Tree Model
- GPU-optimized parameter settings
- Deep tree structure to capture complex patterns
- Regularization parameters to control overfitting


### 4. Validation and Evaluation

#### Rigorous Cross-Validation Strategy
```python
# GroupKFold cross-validation (grouped by month)
gkf = GroupKFold(n_splits=n_folds)
groups = train_df.month  # Group by month to avoid time-series data leakage
```
- Time-based grouped cross-validation to avoid data leakage
- Evaluated using the competition's official metric (Pearson correlation coefficient)
- Early stopping strategy to prevent overfitting

#### Feature Importance Analysis
```python
# Calculate and analyze feature importance
imp = 0
for model_ in models:
    imp += pd.DataFrame([model_.feature_name(), model_.feature_importance()]).T.set_index(0)
```


### 5. Model Ensemble
The model ensemble strategy is implemented via Stacking.ipynb, which fuses the prediction results of multiple base models to improve overall performance and stability.


## Competition Results
Standing out among over 1,000 teams, we achieved an excellent result in the top 7%.


## Technical Highlights
1. **In-depth Market Microstructure Feature Engineering**: Designed over 60 theory-driven features
2. **Efficient Memory Optimization**: Reduced memory usage by 74.9%
3. **Grouped Cross-Validation**: Ensured model generalization by grouping by time
4. **Multi-model Fusion**: Combined the advantages of different types of models
5. **Feature Importance-driven Optimization**: Continuously optimized feature sets based on model feedback
6. **Time Decay Weighting**: Adapted to dynamic market changes


## Summary
This solution comprehensively solves the crypto currency return prediction problem through a systematic approach, covering data preprocessing, feature engineering, model development and ensemble. By deeply understanding market microstructure and combining powerful machine learning models, we achieved competitive prediction performance.
