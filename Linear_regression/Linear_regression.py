import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import numpy as np

# Load the uploaded CSV file
file_name = 'cleaned_data2022.csv'

try:
    data = pd.read_csv(file_name)
    print(f"--- Successfully loaded data from '{file_name}' ---")
    
    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
    # 2. Define Features and Target
    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---

    target_column = 'HIPCOST'
    
    # We will use all relevant numeric/binary features
    # We EXCLUDE 'HIP1COST', 'HIP2COST' (leakage) and 'Unnamed: 0' (index)
    # We also EXCLUDE 'HIMILITE', 'HIMCAIDE', 'HIMCAREE' (empty columns)
    numeric_features = [
        'AGE', 'FAMKIDNO', 'HOURSWRK', 'BMICALC', 'HOSPNGHT', 'SAWMENT', 
        'DELAYCOST', 'ARTHGLUPEV', 'ASTHMAEV', 'CANCEREV', 'CHEARTDIEV', 
        'CHOLHIGHEV', 'DEMENTIAEV', 'DIABETICEV', 'HEARTATTEV', 'HYPERTENEV', 
        'STROKEV', 'HRAUSES'
    ]
    
    # We will use all relevant text-based categorical features
    categorical_features = [
        'REGION', 'SEX', 'MARSTCUR', 'RACENEW', 'CITIZEN', 'EDUC', 'EMPSTAT', 
        'GOTWELF', 'POVERTY', 'HEALTH', 'DVINT', 'ERYRNO', 'ALCANYTP', 
        'SMOKFREQNOW', 'LAMTWRK'
    ]
    
    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
    # 3. Preprocessing
    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
    
    all_needed_cols = numeric_features + categorical_features + [target_column]
    
    # Drop rows where *any* of our selected columns have missing data
    model_data_raw = data[all_needed_cols].dropna()
    print(f"\nOriginal rows: {len(data)}, Rows after dropping missing: {len(model_data_raw)}")

    y = model_data_raw[target_column]
    X_raw = model_data_raw.drop(columns=[target_column])

    # One-hot encode the categorical features
    X_processed_categoricals = pd.get_dummies(X_raw[categorical_features], 
                                              drop_first=True)
    
    # Combine our numeric features with the new one-hot encoded features
    X_final_features = pd.concat([X_raw[numeric_features], X_processed_categoricals], axis=1)

    final_feature_list = X_final_features.columns.tolist()
    
    print(f"Total features after one-hot encoding: {len(final_feature_list)}")

    # --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---

    # 4. Split Data, Train Model, Report Errors
    X_train, X_test, y_train, y_test = train_test_split(X_final_features, y, test_size=0.2, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print(f"\n--- Linear Regression Performance (All Features) ---")
    
    r2 = metrics.r2_score(y_test, y_pred)
    print(f'R-squared (R²): {r2:.3f}')
    print(f"   (This model explains {r2:.1%} of the variation in {target_column})")

    rmse = np.sqrt(metrics.mean_squared_error(y_test, y_pred))
    print(f'Root Mean Squared Error (RMSE): ${rmse:.2f}')
    
    mae = metrics.mean_absolute_error(y_test, y_pred)
    print(f'Mean Absolute Error (MAE): ${mae:.2f}')
    print("-" * 30)


except KeyError as e:
    print(f"\n--- !!! ERROR ---")
    print(f"A column name was not found: {e}")
except Exception as e:
    print(f"An error occurred: {e}")

import matplotlib.pyplot as plt
import pandas as pd

# Set a style for the plots
plt.style.use('ggplot')

# --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
# 1. Calculate variables needed for plotting
# --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---

# Calculate residuals (errors)
residuals = y_test - y_pred

# Get feature importances (coefficients)
coefficients = model.coef_
coef_series = pd.Series(coefficients, index=final_feature_list)

# Get the 10 largest positive and 10 largest negative coefficients
top_10 = coef_series.nlargest(10)
bottom_10 = coef_series.nsmallest(10)

# Combine, sort, and color them for the bar chart
top_bottom_20 = pd.concat([top_10, bottom_10])
sorted_coefs = top_bottom_20.sort_values()
colors = ['red' if c < 0 else 'green' for c in sorted_coefs.values]


# --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---
# 2. GENERATE VISUALIZATIONS
# --- --- --- --- --- --- --- --- --- --- --- --- --- --- ---

# Plot 1: Actual vs. Predicted
print("Generating 'actual_vs_predicted.png'...")
plt.figure(figsize=(10, 6))
# Use alpha=0.3 to see point density
plt.scatter(y_test, y_pred, alpha=0.3, color='blue')
# Add a 45-degree line representing a perfect prediction
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual HIPCOST')
plt.ylabel('Predicted HIPCOST')
plt.title('Actual vs. Predicted HIPCOST')
plt.legend()
plt.savefig('actual_vs_predicted.png')
plt.clf() # Clear the figure for the next plot

# Plot 2: Residuals Plot
print("Generating 'residuals_plot.png'...")
plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, alpha=0.3, color='green')
# Add a horizontal line at y=0 (no error)
plt.axhline(y=0, color='r', linestyle='--', lw=2, label='Zero Error')
plt.xlabel('Predicted HIPCOST')
plt.ylabel('Residuals (Actual - Predicted)')
plt.title('Residuals vs. Predicted Values')
plt.legend()
plt.savefig('residuals_plot.png')
plt.clf()

# Plot 3: Feature Importance (Top/Bottom 10)
print("Generating 'feature_importance.png'...")
plt.figure(figsize=(12, 9))
sorted_coefs.plot(kind='barh', color=colors)
plt.title('Top 10 Positive and Negative Feature Importances (Coefficients)')
plt.xlabel('Coefficient Value (Impact on HIPCOST)')
plt.ylabel('Feature')
# Use tight_layout to ensure labels are not cut off
plt.tight_layout()
plt.savefig('feature_importance.png')

print("\nSuccessfully generated 3 plot images.")    