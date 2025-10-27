import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Set plot style
sns.set(style="whitegrid")

# Load the dataframe
df = pd.read_csv('cleaned_data2022.csv')

# --- 1. Define Target and Features ---
# Target (Y): What we want to predict. 'HIPCOST' (health insurance premium) is a good choice.
target = 'HIPCOST'

# Features (X): What we use for the prediction.
# We'll pick a mix of numeric and categorical features that likely influence health costs.
numeric_features = ['AGE', 'BMICALC']
categorical_features = ['HEALTH']
# This feature is already 0/1, so we'll just pass it through without scaling.
passthrough_features = ['HYPERTENEV']

# List of all columns we need
all_features = numeric_features + categorical_features + passthrough_features
cols_to_use = [target] + all_features

# Create a subset of the dataframe
df_subset = df[cols_to_use]

# --- 2. Preprocessing ---
# Drop rows with missing values in our selected columns (there are only a few)
original_rows = len(df_subset)
df_clean = df_subset.dropna()
cleaned_rows = len(df_clean)
print(f"Original rows in subset: {original_rows}")
print(f"Rows after dropping missing values: {cleaned_rows}")
print(f"Dropped {original_rows - cleaned_rows} rows.")

# Define our features (X) and target (y)
y = df_clean[target]
X = df_clean[all_features]

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 3. Create a Preprocessing and Modeling Pipeline ---

# Create a transformer for numeric features: (Scale them)
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

# Create a transformer for categorical features: (One-Hot Encode them)
categorical_transformer = Pipeline(steps=[
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# Use ColumnTransformer to apply different transformers to different columns
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features),
        ('pass', 'passthrough', passthrough_features)
    ])

# Define the model
# RandomForestRegressor is excellent for capturing non-linear relationships.
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1, max_depth=10, min_samples_leaf=5)

# Create the full pipeline: 1. Preprocess, 2. Regress
full_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', model)
])

# --- 4. Train the Model ---
print("\nTraining the Random Forest Regressor...")
full_pipeline.fit(X_train, y_train)
print("Training complete.")

# --- 5. Evaluate the Model ---
y_pred = full_pipeline.predict(X_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print(f"\nModel Evaluation on Test Set:")
print(f"R-squared (R2): {r2:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")

# --- 6. Visualizations ---

# Visualization 1: Actual vs. Predicted
plt.figure(figsize=(10, 6))
# Create a scatter plot
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, s=50, label="Predictions")
# Add a 45-degree line (perfect prediction)
line_max = max(y_test.max(), y_pred.max())
line_min = min(y_test.min(), y_pred.min())
plt.plot([line_min, line_max], [line_min, line_max], 'r--', lw=2, label="Perfect Prediction")
plt.xlabel("Actual HIPCOST", fontsize=12)
plt.ylabel("Predicted HIPCOST", fontsize=12)
plt.title(f"Actual vs. Predicted HIPCOST (R2: {r2:.4f})", fontsize=16)
plt.legend()
plt.tight_layout()
plt.savefig('actual_vs_predicted.png')
print("\nSaved 'actual_vs_predicted.png'")

# Visualization 2: Feature Importance
# Get feature names after one-hot encoding
try:
    onehot_cols = full_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features)
except AttributeError:
    # Fallback for older scikit-learn versions
    onehot_cols = full_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out()

# Combine all feature names in the correct order
all_feature_names = numeric_features + list(onehot_cols) + passthrough_features

# Get importances from the trained model
importances = full_pipeline.named_steps['regressor'].feature_importances_

# Create a DataFrame for plotting
feat_imp_df = pd.DataFrame({
    'feature': all_feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

# Plot
plt.figure(figsize=(12, 8))
sns.barplot(x='importance', y='feature', data=feat_imp_df, hue='feature', palette='viridis', legend=False)
plt.xlabel("Importance", fontsize=12)
plt.ylabel("Feature", fontsize=12)
plt.title("Feature Importance from Random Forest", fontsize=16)
plt.tight_layout()
plt.savefig('feature_importance.png')
print("Saved 'feature_importance.png'")