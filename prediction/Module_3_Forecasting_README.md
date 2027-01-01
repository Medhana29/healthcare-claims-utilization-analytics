# Module 3: Healthcare Claims and Utilization Forecasting

## 1. Introduction

The objective of this module is to analyse historical healthcare claims data and forecast:

1. **Monthly healthcare expenditure:** Predicting the total billed charges recorded each month.
2. **Monthly claim count:** Predicting the number of unique active claims recorded each month.

The module explores statistical and machine-learning approaches to identify patterns in historical healthcare data, compare forecasting performance and understand the limitations of predicting expenditure and claim volumes.

The forecasting pipeline includes data preparation, monthly aggregation, feature engineering, model development, chronological evaluation, additional experiments and performance analysis.

## 2. Dataset and Data Preparation

The project uses Synthea synthetic healthcare data, primarily:

- `claims.csv`
- `claims_transactions.csv`

The claims dataset contains claim-level information, while the transactions dataset contains financial transaction records associated with claims.

### 2.1 Data understanding

The datasets were examined to understand their structure, transaction types, date ranges and relationship between claims and transactions.

The claims and transaction datasets contain matching unique claim IDs, allowing transaction records to be associated with their corresponding claims.

### 2.2 Transaction filtering

For expenditure forecasting, only records with:

`TYPE == "CHARGE"`

were considered.

This decision is important because the transaction dataset also contains PAYMENT, TRANSFERIN and TRANSFEROUT records. Adding all transaction types together could mix different financial activities and distort the expenditure calculation.

### 2.3 Monthly aggregation

Two forecasting targets were constructed:

**A. Monthly billed expenditure**

The amount of all CHARGE transactions was summed for each month.

\[
E_t = \sum_{i \in t} AMOUNT_i
\]

Here, \(E_t\) represents the total billed charges for month \(t\).

**B. Monthly active claim count**

The number of unique claim IDs with at least one CHARGE transaction in each month was calculated.

\[
C_t = \text{Unique CLAIMIDs in month }t
\]

A claim appearing in multiple months can contribute to the active claim count in each of those months. Therefore, this represents monthly active claims, not necessarily newly created claims.

### 2.4 Handling incomplete months

The available data ends on 19 November 2021. Therefore, November 2021 represents a partial month.

To avoid treating incomplete monthly activity as a complete observation, the primary forecasting analysis uses complete months from January 2002 to October 2021.

This provides 238 monthly observations.

A separate partial-month sensitivity experiment was also performed to understand how including November 2021 affects evaluation results.

## 3. Exploratory Analysis and Feature Engineering

Before training the models, monthly expenditure and claim-count trends were examined to understand historical variations and potential patterns.

### 3.1 Feature engineering

Created time-series features to capture historical patterns.

**Lag features**

- Lag 1: Previous month's value.
- Lag 2: Value from two months earlier.
- Lag 3: Value from three months earlier.
- Lag 6: Value from six months earlier.
- Lag 12: Value from the corresponding month in the previous year.

**Rolling averages**

- 3-month rolling mean.
- 6-month rolling mean.
- 12-month rolling mean.

The rolling averages are calculated using shifted historical values to avoid including the current month's target in its own features.

**Time and seasonal features**

- Year.
- Month number.
- Time trend.
- Month sine transformation.
- Month cosine transformation.

The sine and cosine transformations represent the cyclical nature of months and help models capture recurring seasonal patterns.

### 3.2 Avoiding data leakage

Chronological ordering was maintained throughout the forecasting process.

Random train-test splitting was avoided because it could allow future observations to influence model training.

Lag and rolling features were constructed using historical observations, ensuring that the model only uses information available before the prediction period.

## 4. Models Implemented

Multiple approaches were tested to compare simple forecasting baselines, regression models, ensemble methods and statistical time-series models.

### 4.1 Baseline models

Baseline models provide reference performance against which more complex models can be compared.

- **Naive Forecast:** Uses the previous month's actual value as the next month's prediction.
- **Seasonal Naive:** Uses the value from the same month in the previous year.
- **Mean Baseline:** Predicts the average value of the training observations.
- **12-Month Rolling Mean:** Uses the average of the preceding 12 months.

These models are important because a complex model should ideally outperform simple historical forecasting approaches.

### 4.2 Linear Regression

Linear Regression models the relationship between the target and engineered time-series features.

It was implemented separately for monthly expenditure and claim counts. It provides a relatively simple and interpretable approach for identifying relationships between historical values and future observations.

### 4.3 Ridge Regression

Ridge Regression was tested as a regularised version of Linear Regression.

It applies L2 regularisation to reduce the impact of large coefficients and control model complexity, particularly when multiple features are correlated.

### 4.4 Random Forest Regressor

Random Forest combines multiple decision trees to capture nonlinear relationships between historical features and the forecasting target.

The implementation used:

- 300 estimators.
- Maximum depth of 5.
- Minimum samples split of 5.
- Minimum samples leaf of 2.
- Random state of 42.

It was evaluated for both expenditure and claim-count forecasting.

### 4.5 Log-transformed models

Expenditure values can have large variations and may be highly skewed.

To investigate whether transforming the target could improve model performance, logarithmic transformations were tested.

The transformation used was:

\[
Y' = \log(1+Y)
\]

Linear Regression and Random Forest were evaluated using transformed expenditure values.

**Smearing correction** was also tested to account for retransformation bias when converting logarithmic predictions back to the original expenditure scale.

### 4.6 XGBoost

XGBoost was included as a gradient-boosting approach.

Unlike Random Forest, which combines independently trained trees, gradient boosting builds trees sequentially to improve predictions based on previous model errors.

It was tested to determine whether boosting could capture more complex patterns in expenditure and claim counts.

### 4.7 SARIMA

SARIMA (Seasonal Autoregressive Integrated Moving Average) was evaluated as a statistical time-series forecasting method.

It considers:

- Autoregressive components.
- Differencing.
- Moving-average components.
- Seasonal patterns.

It was tested to understand whether statistical time-series modelling could better capture the historical expenditure pattern.

### 4.8 Log SARIMA

A logarithmic transformation was applied before SARIMA modelling to investigate whether reducing the influence of large expenditure variations could improve forecasts.

Predictions were converted back to the original expenditure scale for evaluation.

### 4.9 ETS and Holt-Winters

Exponential smoothing approaches were also explored.

- ETS models represent error, trend and seasonal components.
- Holt-Winters models account for level, trend and seasonality.
- Damped trend forecasting was tested to prevent the estimated trend from continuing indefinitely at the same rate.

### 4.10 Year-over-Year Growth Forecasting

Instead of predicting expenditure directly, this experiment modelled year-over-year expenditure growth.

The predicted growth rates were then used to reconstruct expenditure values.

This approach was explored to determine whether modelling relative changes rather than absolute expenditure could improve forecasting performance.

## 5. Model Evaluation Methodology

A chronological evaluation strategy was adopted to simulate forecasting on future observations.

### 5.1 Test-window evaluation

Models were compared using different test-window lengths:

- 12 months.
- 24 months.
- 36 months.
- 46 months.

The training data consisted of observations preceding each test window.

The purpose was to check whether model performance remained consistent across different evaluation periods.

### 5.2 Walk-forward one-step-ahead evaluation

For the main lag-feature models, walk-forward evaluation was used.

In this approach:

1. The model is trained using historical observations.
2. It predicts the next month.
3. The actual observation becomes available.
4. The process moves to the next month using the newly available historical information.

This evaluates the model's ability to predict one month ahead when recent actual observations are available.

### 5.3 Rolling-origin fixed-horizon backtesting

An additional rolling-origin experiment was performed to evaluate multi-step forecasting.

The forecast horizons considered were:

- 1 month.
- 3 months.
- 6 months.
- 12 months.

The experiment used an initial training period of 120 months and evaluated 18 forecast origins per horizon.

At each origin:

1. The model uses observations available up to that origin.
2. It forecasts the required future horizon.
3. Actual values within that forecast horizon are not used as inputs.
4. The forecast origin moves forward and the experiment is repeated.

This provides a more realistic assessment of how models behave when forecasting several months into the future without receiving actual observations during the forecast period.

### 5.4 SARIMA evaluation

SARIMA and Log SARIMA were evaluated separately using a fixed-origin 12-month forecast.

Their results are reported separately because their evaluation procedure differs from the main walk-forward and rolling-origin experiments.

## 6. Evaluation Metrics

The models were evaluated using three standard regression metrics.

### Mean Absolute Error (MAE)

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

Measures the average absolute difference between actual and predicted values. Lower MAE indicates better average prediction accuracy.

### Root Mean Squared Error (RMSE)

\[
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
\]

Penalises larger prediction errors more heavily than MAE. Lower RMSE indicates fewer or smaller large errors.

### R-squared (R²)

\[
R^2 = 1-\frac{\sum(y_i-\hat{y}_i)^2}
{\sum(y_i-\bar{y})^2}
\]

Measures performance relative to predicting the mean of the evaluated observations.

- R² close to 1 indicates stronger predictive performance.
- R² equal to 0 indicates performance equivalent to the test-set mean reference.
- Negative R² indicates performance worse than that reference.

**Important:** R² is not the same as percentage accuracy.

## 7. Main Forecasting Results

The following results are from the 46-month complete-data evaluation.

### 7.1 Monthly expenditure forecasting

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| 12-Month Rolling Mean | 138,656 | 187,771 | -0.177 |
| Linear Regression | 142,480 | 183,319 | -0.122 |
| Random Forest | 144,252 | 188,887 | -0.191 |

The 12-month rolling mean achieved the lowest MAE among these principal models and baselines.

Linear Regression achieved the lowest RMSE and highest R² among the three listed approaches.

However, all three models had negative R² values, indicating that expenditure forecasting remained challenging.

### 7.2 Monthly claim-count forecasting

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 46.64 | 62.15 | 0.487 |
| 12-Month Rolling Mean | 52.67 | 79.46 | 0.162 |
| Naive Forecast | 53.96 | 70.80 | 0.335 |
| Random Forest | 65.14 | 88.37 | -0.037 |

Linear Regression achieved the best overall result among these listed approaches.

Its MAE of approximately 47 indicates that predictions differed from actual monthly active claim counts by around 47 claims on average.

Its R² of 0.487 indicates moderate predictive performance, not 48.7% accuracy.

## 8. Additional Experiments and Findings

### 8.1 Log-transformed expenditure forecasting

Log transformations and smearing correction were tested to address the skewness and large variations in expenditure.

Although some transformed models achieved competitive MAE values, they did not consistently improve overall forecasting performance.

### 8.2 XGBoost comparison

XGBoost was evaluated against Linear Regression, Random Forest and baseline approaches.

It did not consistently outperform the simpler approaches in the main 46-month evaluation.

### 8.3 SARIMA comparison

SARIMA and Log SARIMA were tested to identify seasonal patterns.

The statistical models did not consistently outperform the corresponding seasonal-naive reference in the fixed-origin experiment.

### 8.4 Growth-rate forecasting

Year-over-year growth modelling was explored as an alternative to predicting absolute expenditure.

However, reconstructing expenditure from predicted growth rates did not provide a consistent improvement.

### 8.5 Exponential smoothing

ETS and Holt-Winters approaches were included in rolling-origin backtesting to compare trend and seasonal smoothing methods against machine-learning models and simple baselines.

### 8.6 Partial-month sensitivity

The incomplete November 2021 observation was examined separately.

This experiment highlighted that incomplete monthly observations can influence evaluation metrics and that complete-month comparisons are more appropriate for the primary results.

## 9. Interpretation of Results

The experiments revealed an important difference between the two forecasting targets.

**Claim-count forecasting was more predictable.**

Monthly active claim counts showed more learnable historical patterns, allowing Linear Regression to achieve a positive R² of 0.487 in the main evaluation.

**Expenditure forecasting was more difficult.**

Monthly billed charges showed substantial fluctuations, making it difficult for the models to generalise to future observations.

A notable change in the expenditure series around December 2011 may reflect changes in synthetic-data coverage or generation rather than genuine healthcare expenditure growth.

This type of structural change can reduce forecasting reliability because historical patterns may no longer represent later observations.

The results also demonstrate that more complex models do not necessarily outperform simple baselines. Model selection should therefore be based on evaluation performance rather than algorithm complexity.

## 10. Limitations

The following limitations were identified:

1. **Synthetic data:** Synthea data may not fully represent real-world healthcare billing and utilisation patterns.
2. **Irregular expenditure:** Large fluctuations make expenditure difficult to predict.
3. **Structural changes:** Changes in synthetic-data generation or coverage can affect historical trends.
4. **Limited observations:** The monthly dataset contains a finite number of observations for learning long-term patterns.
5. **Forecast horizon:** Models that perform well one month ahead may not perform equally well for longer forecast horizons.
6. **Evaluation differences:** Fixed-origin, walk-forward and rolling-origin results should not be directly compared without accounting for their different forecasting procedures.
7. **Partial-month observations:** Incomplete months can distort monthly expenditure and claim-count comparisons.

## 11. Conclusion

This module implemented an end-to-end forecasting workflow for monthly healthcare expenditure and active claim counts.

Multiple baseline, regression, ensemble and statistical forecasting methods were explored. Models were evaluated across different test windows and forecast horizons using chronological validation techniques.

The experiments showed that Linear Regression was the strongest listed approach for claim-count forecasting, while expenditure forecasting remained difficult, with simple rolling averages and regression approaches providing competitive error metrics.

The main learning from this module is that reliable forecasting requires more than selecting a complex algorithm. Proper data preparation, leakage prevention, suitable evaluation strategies, baseline comparisons and honest interpretation of limitations are equally important.

**Dataset note:** All records used in this project are synthetic Synthea healthcare data. No real patient information is used.
