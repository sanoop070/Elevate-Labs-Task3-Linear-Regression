# Simple & Multiple Linear Regression — California Housing Dataset

**Elevate Labs AI & ML Internship — Task 3**  
**Tech Stack:** Python, Scikit-learn, Pandas, Matplotlib

---

## 1. Objective & Repository Structure

Implement, evaluate, and interpret **Simple Linear Regression** and **Multiple Linear Regression** on the **20,640-row California Housing dataset** using leak-free preprocessing (`StandardScaler` fit strictly on training data), held-out test metrics (**MAE**, **MSE**, **$R^2$**), visual diagnostics, and coefficient interpretation.

- `data/california_housing_raw.csv`: Raw dataset snapshot (20,640 rows x 9 columns, 0 missing values)
- `reports/model_metrics.csv`: Held-out test evaluation metrics (Intercept, MAE, MSE, R²) for both models
- `reports/coefficients.csv`: Standardized and raw-scale feature weights for Multiple Linear Regression
- `plots/simple_regression_fit.png`: Scatter plot and fitted regression line (`MedInc` -> `MedHouseVal`)
- `plots/multiple_regression_diagnostics.png`: Actual vs. Predicted parity plot, Residual homoscedasticity check, and Standardized Coefficient chart
- `linear_regression.py`: Reproducible CLI & logging regression pipeline
- `requirements.txt`: Project dependencies

---

## 2. Model Evaluation Summary (`reports/model_metrics.csv`)

Evaluated on an **80/20 train-test split** (`train = 16,512`, `test = 4,128`, `random_state = 42`):

| Model | Intercept ($\beta_0$) | MAE ($100k) | MSE | $R^2$ Score | Variance Explained |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Simple Linear Regression (`MedInc`)** | 0.4446 | 0.6299 | 0.7091 | **0.4589** | 45.89% |
| **Multiple Linear Regression (All 8 Features)** | 2.0719 | **0.5332** | **0.5559** | **0.5758** | **57.58%** |

* **Performance Gain:** Incorporating all 8 predictors reduces Mean Squared Error by **21.6%** (`0.7091` -> `0.5559`) and increases explained variance ($R^2$) by **+11.69 percentage points** over single-feature median income regression.

---

## 3. Coefficient Interpretation (`reports/coefficients.csv`)

Features were standardized ($\mu = 0, \sigma = 1$) on the training set so **Standardized Coefficients** directly measure relative feature importance per 1 standard deviation shift:

| Feature | Standardized Coef ($\beta_{\text{std}}$) | Raw-Scale Coef ($\beta_{\text{raw}}$) | Physical & Economic Interpretation |
| :--- | :---: | :---: | :--- |
| **`Latitude`** | **-0.8969** | -0.4198 | Moving north away from Southern California coastal hubs lowers predicted value by `$89,690` per 1 SD increase, holding other features constant. |
| **`Longitude`** | **-0.8698** | -0.4337 | Moving further west toward the Pacific coast (more negative longitude) significantly increases home prices. |
| **`MedInc`** | **+0.8544** | +0.4487 | Each +1 SD increase in district median income adds **`+$85,440`** to predicted median house value (`+$44,870` per `$10k` raw income). |
| **`AveBedrms`** | **+0.3393** | +0.7831 | Higher bedroom count per household correlates positively once total room count (`AveRooms`) is controlled. |
| **`AveRooms`** | **-0.2944** | -0.1233 | Negative partial weight reflects collinearity with `AveBedrms` (larger total rooms without extra bedrooms occur in lower-density inland tracts). |
| **`HouseAge`** | **+0.1225** | +0.0097 | Slightly higher values in established, mature urban neighborhoods (`+$970` per year of median age). |
| **`AveOccup`** | **-0.0408** | -0.0035 | Higher household occupancy density exerts slight downward pressure on district home prices. |
| **`Population`** | **-0.0023** | -0.0000 | Negligible direct linear impact once spatial location and income are accounted for. |

---

## 4. Visual Regression Diagnostics

### A. Simple Linear Regression Fit (`MedInc` vs. `MedHouseVal`)
![Simple Linear Regression Fit](plots/simple_regression_fit.png)

* **Positive Linear Trend & Ceiling Cap:** The fitted line ($y = 0.4193x + 0.4446$) captures the strong upward slope between median income and home value ($R^2 = 0.4589$), while also exposing a hard data-collection ceiling cap at `$500,000` (`MedHouseVal = 5.0`).

### B. Multiple Linear Regression Diagnostics
![Multiple Regression Diagnostics](plots/multiple_regression_diagnostics.png)

* **Actual vs. Predicted Parity:** Predictions align tightly along the $y = x$ diagonal up to `4.0`, with clipping visible at the `5.0` target cap.
* **Residual Check:** Residuals center symmetrically around `0`, though slight heteroscedasticity and diagonal boundary lines appear due to the `$500k` target cap.

---

## 5. How to Reproduce

1. Install dependencies: `pip install -r requirements.txt`
2. Run pipeline: `python linear_regression.py --test-size 0.2 --random-state 42`

---

## 6. Task 3 Interview Questions & Answers

1. **What assumptions does linear regression make?**  
   Linearity (linear relationship between predictors and target), Independence of observations/errors, Homoscedasticity (constant residual variance), Normality of residuals, and No severe multicollinearity among predictors.
2. **How do you interpret the coefficients?**  
   Each coefficient $\beta_j$ represents the expected change in the target variable $y$ for a one-unit increase in feature $x_j$, holding all other predictors constant (*ceteris paribus*).
3. **What is $R^2$ score and its significance?**  
   $R^2 = 1 - \frac{SS_{\text{res}}}{SS_{\text{tot}}}$ measures the proportion of total variance in the target explained by the model (`0.5758` = `57.58%` explained variance here), providing a scale-free goodness-of-fit metric.
4. **When would you prefer MSE over MAE?**  
   Prefer **MSE** when large prediction errors are disproportionately costly and should be penalized heavily (since errors are squared), and **MAE** when outliers should not dominate model evaluation or when errors must be interpreted in the exact original target units.
5. **How do you detect multicollinearity?**  
   Via pairwise Pearson correlation matrices ($|r| > 0.85$), Variance Inflation Factor ($\text{VIF} > 5$ or $10$), or unstable sign flips in coefficients when correlated features (like `AveRooms` and `AveBedrms`) are added together.
6. **What is the difference between simple and multiple regression?**  
   Simple linear regression models a target using a single predictor ($y = \beta_0 + \beta_1 x_1 + \epsilon$), whereas multiple linear regression models a target simultaneously across two or more predictors ($y = \beta_0 + \sum_{j=1}^{p} \beta_j x_j + \epsilon$).
7. **Can linear regression be used for classification?**  
   No—linear regression outputs unbounded continuous values $(-\infty, +\infty)$ rather than calibrated probabilities in $[0, 1]$, and its least-squares loss is sensitive to extreme points; Logistic Regression is used instead.
8. **What happens if you violate regression assumptions?**  
   Violating linearity causes systematic underfitting bias; heteroscedasticity invalidates standard errors and confidence intervals; multicollinearity inflates coefficient variance; and non-normal/outlier-heavy errors distort OLS parameter estimates.