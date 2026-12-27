import pandas as pd
from sklearn.datasets import load_diabetes

# 1. Load real-world patient data directly from your offline Python library
raw = load_diabetes(as_frame=True, scaled=False)
df = raw.frame  # Combines all 10 input features + 'target' into one Pandas table

# 2. Exploratory Data Analysis (EDA) - Inspecting the real data
print("--- First 5 Patients ---")
print(df.head())

print("\n--- Dataset Shape (Rows, Columns) ---")
print(df.shape)

print("\n--- Column Types & Missing Values ---")
print(df.info())

print("\n--- Summary Statistics ---")
print(df.describe())

print("\n--- Correlation with Disease Progression (target) ---")
print(df.corr()['target'].sort_values(ascending=False))
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 3. Split real patient data into 80% Training and 20% Testing
X = df.drop('target', axis=1)
y = df['target']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Model A: Linear Regression (Straight-line math)
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
lr_preds = lr_model.predict(X_test)

# 5. Model B: Random Forest (100 Decision Trees working together)
rf_model = RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=10, random_state=42)
rf_model.fit(X_train, y_train)
rf_preds = rf_model.predict(X_test)

# 6. Compare Both Models Side-by-Side
print("\n--- Model Showdown on 89 Unseen Patients ---")
print(f"Linear Regression Error (MAE): {mean_absolute_error(y_test, lr_preds):.2f} | R² Score: {r2_score(y_test, lr_preds):.3f}")
print(f"Random Forest Error (MAE):     {mean_absolute_error(y_test, rf_preds):.2f} | R² Score: {r2_score(y_test, rf_preds):.3f}")

# 7. See Which Medical Measurements Mattered Most to the Random Forest
print("\n--- Top Medical Clues Used by Random Forest ---")
importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
print(importances.round(3))
print("\n--- target Calculator ---")
user_age = float(input("Enter Age in years (19 to 79): "))
user_sex = float(input("Enter Sex (1 = Female, 2 = Male): "))
user_bmi = float(input("Enter BMI (e.g., 26.5): "))
user_bp  = float(input("Enter Average Blood Pressure (e.g., 95): "))
user_s1  = float(input("Enter Total Serum Cholesterol s1 (e.g., 189): "))
user_s2  = float(input("Enter Low-Density Lipoproteins s2 (e.g., 115): "))
user_s3  = float(input("Enter High-Density Lipoproteins s3 (e.g., 50): "))
user_s4  = float(input("Enter Total Cholesterol / HDL ratio s4 (e.g., 4.0): "))
user_s5  = float(input("Enter Log of Serum Triglycerides s5 (e.g., 4.6): "))
user_s6  = float(input("Enter Blood Sugar Level s6 (e.g., 91): "))

my_target = pd.DataFrame({
    'age': [user_age],
    'sex': [user_sex],
    'bmi': [user_bmi],
    'bp': [user_bp],
    's1':[user_s1],
    's2':[user_s2],
    's3':[user_s3],
    's4':[user_s4],
    's5':[user_s5],
    's6':[user_s6]
})

predicted_target = rf_model.predict(my_target)[0]
print(f"\nEstimated target: {predicted_target:,.2f}")