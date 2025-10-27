import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt

# Define the file path
file_path = 'cleaned_data2022.csv'

try:
    # Load the dataset
    df = pd.read_csv(file_path)

    # --- 1. Preprocessing: Select Numerical Features ---
    
    # Get all numerical columns
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Define columns to drop:
    # 'Unnamed: 0' is an index
    # 'HIMILITE', 'HIMCAIDE', 'HIMCAREE' have too many or all missing values
    cols_to_drop_from_numerical = ['Unnamed: 0', 'HIMILITE', 'HIMCAIDE', 'HIMCAREE']
    
    # Filter the list of numerical columns
    features = [col for col in numerical_cols if col not in cols_to_drop_from_numerical]
    
    print(f"Selected {len(features)} numerical features for PCA:")
    print(features)
    
    # Create a new DataFrame with only these features
    df_numerical = df[features].copy()

    # --- 2. Preprocessing: Handle Missing Values ---
    
    # Use median imputation as a robust strategy
    imputer = SimpleImputer(strategy='median')
    df_imputed = imputer.fit_transform(df_numerical)

    # --- 3. Preprocessing: Standardize the Data ---
    
    # PCA is sensitive to scale, so standardization (mean=0, variance=1) is crucial.
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df_imputed)

    # --- 4. Apply PCA (Full) to Find Optimal Components ---
    
    # Fit PCA with all components to analyze the explained variance
    pca_full = PCA(n_components=None)
    pca_full.fit(df_scaled)

    # --- 5. Visualization: Plot Cumulative Explained Variance ---
    
    # Calculate the cumulative sum of explained variance ratios
    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
    
    # Find the number of components to explain 95% of the variance
    # np.argmax returns the index of the first True value
    n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
    
    print(f"\nNumber of components to explain 95% of variance: {n_components_95}")

    # Create the plot
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
    plt.title('Cumulative Explained Variance by PCA Components')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.grid(True)
    
    # Add a horizontal line for the 95% threshold
    plt.axhline(y=0.95, color='r', linestyle='-', label='95% Explained Variance')
    
    # Add a vertical line for the chosen number of components
    plt.axvline(x=n_components_95, color='r', linestyle=':', label=f'{n_components_95} Components')
    
    plt.legend(loc='best')
    plt.tight_layout()
    
    # Save the plot to a file
    plot_filename = 'cumulative_variance.png'
    plt.savefig(plot_filename)
    print(f"Cumulative variance plot saved as: {plot_filename}")
    
    # Optional: Display the plot if running locally (uncomment the line below)
    # plt.show()

    # --- 6. Apply PCA (Reduced) for Dimension Reduction ---
    
    # Now, perform PCA again, this time with the chosen number of components
    pca_reduced = PCA(n_components=n_components_95)
    principal_components = pca_reduced.fit_transform(df_scaled)
    
    # Create a DataFrame for the new principal components
    pc_columns = [f'PC{i+1}' for i in range(n_components_95)]
    df_pca = pd.DataFrame(data=principal_components, columns=pc_columns)
    
    print(f"\nOriginal data shape (numerical features): {df_scaled.shape}")
    print(f"Reduced data shape (principal components): {df_pca.shape}")
    
    # --- 7. Save the Transformed Data ---
    
    pca_csv_filename = 'pca_components.csv'
    df_pca.to_csv(pca_csv_filename, index=False)
    
    print(f"Transformed data with {n_components_95} principal components saved to: {pca_csv_filename}")

except FileNotFoundError:
    print(f"Error: The file '{file_path}' was not found.")
except Exception as e:
    print(f"An error occurred: {e}")