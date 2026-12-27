# Diabetes Disease Progression Predictor (EDA & Model Comparison)

An end-to-end Python machine learning project that performs Exploratory Data Analysis (EDA) on real clinical patient data and compares **Linear Regression** against a tuned **Random Forest Regressor** to predict 1-year diabetes progression.

## What This Project Does

1. **Loads Real Clinical Data:** Uses Scikit-Learn's offline `load_diabetes` dataset (`442` patients, `10` baseline physiological and blood serum measurements) in unscaled, human-readable units (`scaled=False`).
2. **Exploratory Data Analysis (EDA):** Inspects dataset shape, checks for missing values, generates summary statistics (`mean`, quartiles, min/max), and ranks feature correlations against the target outcome.
3. **Train / Test Split:** Splits the patient records into **80% training** (`353` patients) and **20% unseen testing** (`89` patients).
4. **Model Showdown & Hyperparameter Tuning:** Trains and evaluates two models side-by-side using **Mean Absolute Error (MAE)** and **R² Score**:
   - **Linear Regression** (baseline linear model)
   - **Random Forest Regressor** (100 trees tuned with `max_depth=4` and `min_samples_leaf=10` to prevent overfitting on small tabular data)
5. **Feature Importance Analysis:** Extracts `feature_importances_` from the trained Random Forest to identify which medical markers (such as `bmi` and serum triglycerides `s5`) drive predictions most.
6. **Interactive Terminal Predictor:** Prompts a user to enter real-world clinical measurements (`Age`, `Sex`, `BMI`, `BP`, and blood markers `s1`–`s6`) and outputs an estimated 1-year disease progression score.

## Dataset Features (`X` and `y`)

| Feature | Description |
| :--- | :--- |
| `age` | Patient age in years (19–79) |
| `sex` | Biological sex (`1` = Female, `2` = Male) |
| `bmi` | Body Mass Index |
| `bp` | Average blood pressure (mmHg) |
| `s1` | Total serum cholesterol (`tc`) |
| `s2` | Low-density lipoproteins (`ldl`) |
| `s3` | High-density lipoproteins (`hdl`) |
| `s4` | Total cholesterol / HDL ratio (`tch`) |
| `s5` | Log of serum triglycerides level (`ltg`) |
| `s6` | Blood sugar level (`glu`) |
| **`target`** | **Quantitative measure of disease progression one year after baseline** |

## Tech Stack

- **Python 3.11**
- **Pandas** (Data manipulation & EDA)
- **Scikit-Learn** (`load_diabetes`, `train_test_split`, `LinearRegression`, `RandomForestRegressor`, `mean_absolute_error`, `r2_score`)

## How to Run

1. Install the required libraries:
   ```bash
   pip install pandas scikit-learn
   ```
2. Run the script:
   ```bash
   python eda_and_train.py
   ```
3. Review the EDA tables, model comparison metrics, and feature importances in the terminal, then enter custom patient values when prompted to generate a live prediction.
