import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Define the file path (assumes the CSV is in the same directory)
file_path = "cleaned_data2022.csv"

try:
    # --- Load Data ---
    df = pd.read_csv(file_path)

    # --- 1. Define Features (X) and Target (y) ---
    target = 'HEALTH'
    
    # Corrected column names based on our inspection
    categorical_features = ['REGION', 'SEX', 'MARSTCUR', 'CITIZEN', 'EDUC', 'EMPSTAT', 'POVERTY']
    numeric_features = ['AGE', 'FAMKIDNO', 'BMICALC']
    
    features = categorical_features + numeric_features
    
    # --- 2. Pre-processing ---
    
    # Create a clean dataframe and drop rows with missing values
    all_cols = features + [target]
    df_clean = df[all_cols].dropna()
    
    print(f"Original data had {len(df)} rows.")
    print(f"After dropping missing values, {len(df_clean)} rows remain for analysis.")
    
    # Separate features and target
    X = df_clean[features]
    y = df_clean[target]
    
    # Encode the categorical target variable (y)
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Get the original class names for later plotting
    class_names = le.classes_
    print(f"Target classes found: {class_names}")
    
    # Encode categorical features (X) using one-hot encoding
    X_encoded = pd.get_dummies(X, columns=categorical_features, drop_first=True)
    
    # Scale all features (X)
    # This is crucial for SVM performance
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)
    
    # --- 3. Split Data ---
    # Stratify=y_encoded ensures the class distribution is the same in train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, 
                                                        y_encoded, 
                                                        test_size=0.2, 
                                                        random_state=42, 
                                                        stratify=y_encoded)
    
    # --- 4. Train the SVM Model ---
    print("\nTraining the SVM model (this may take a moment)...")
    # Using a linear kernel as a baseline
    svm_model = SVC(kernel='linear', random_state=42)
    svm_model.fit(X_train, y_train)
    print("Model training complete.")
    
    # --- 5. Evaluate Performance ---
    y_pred = svm_model.predict(X_test)
    
    # Generate and print the performance metrics
    print("\n--- SVM Performance Evaluation ---")
    
    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Overall Accuracy: {accuracy:.4f}")
    
    # Classification Report (Precision, Recall, F1-Score)
    print("\nClassification Report:")
    report = classification_report(y_test, y_pred, target_names=class_names)
    print(report)
    
    # --- 6. Visualize Performance ---
    print("\nGenerating confusion matrix...")
    # Create a confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot the confusion matrix as a heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('SVM Confusion Matrix')
    plt.ylabel('Actual Health Status')
    plt.xlabel('Predicted Health Status')
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('svm_confusion_matrix.png')
    
    print("Confusion matrix heatmap saved as 'svm_confusion_matrix.png'")

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
    print("Please make sure 'cleaned_data2022.csv' is in the same folder as the script.")
except Exception as e:
    print(f"An error occurred: {e}")