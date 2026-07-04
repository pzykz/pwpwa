"""
DLMDSPWP01 - Programming with Python Written Assignment: Entry Script
Automated Data Ingestion and Function Analysis Pipeline
"""

# Get necessary imports to start the program
import os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, Column, Float, Integer
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()

class CSVDataLoader:
    """
    A utility class to handle CSV data ingestion from a specified directory.
    """

    def __init__(self, directory_path):
        """
        Initializes the CSVDataLoader with a directory path where CSV files are stored.
        """
        self.directory = directory_path

    def load_csv(self, file_name):
        """
        Loads a CSV file from the specified directory and returns it as a pandas DataFrame.
        """
        full_path = os.path.join(self.directory, "data", file_name)

        if not os.path.exists(full_path):
            raise FileNotFoundError(
                f"Critical Error: Target file not found at {full_path}")

        # Read the CSV file into a DataFrame
        df = pd.read_csv(full_path)

        # Strip whitespace from column names to avoid potential issues in downstream processing
        df.columns = df.columns.str.strip()

        # --- DIFF: FORCE UPPERCASE HEADERS AUTOMATICALLY ---
        # This ensures that all column headers are standardized to uppercase, which can help prevent case-sensitivity issues in later stages of data processing.
        df.columns = df.columns.str.upper()

        print(f"[Success] Loaded '{file_name}' with shape {df.shape}")
        return df

class DatabaseManager:
    """
    A class to manage database interactions, including dynamic table creation and data insertion.
    """

    def __init__(self, connection_string: str):
        """
        Initializes the DatabaseManager with a connection string for the SQL database.
        """
        self.engine = create_engine(connection_string)
        self.Session = sessionmaker(bind=self.engine)

    def create_dynamic_table_model(self, table_name: str, dataframe: pd.DataFrame):
        """
        Dynamically creates a SQLAlchemy model class based on the structure of the provided DataFrame.
        """
        # Define the fields for the new table, starting with an auto-incrementing primary key
        fields = {
            '__tablename__': table_name,
            'id': Column(Integer, primary_key=True, autoincrement=True)
        }

        # Iterate over the DataFrame columns and create corresponding SQLAlchemy Column objects
        for col_name in dataframe.columns:
            fields[col_name] = Column(Float, nullable=False)

        # Dynamically create a new model class using the type function
        dynamic_model = type(table_name, (Base,), fields)
        return dynamic_model

    def save_dataframe(self, df: pd.DataFrame, table_name: str):
        """
        Saves a pandas DataFrame to the database, creating the table dynamically based on the DataFrame's structure.
        """
        # Create the dynamic table model based on the DataFrame's structure
        self.create_dynamic_table_model(table_name, df)
        Base.metadata.create_all(self.engine)

        # Use pandas' to_sql method to insert the DataFrame into the database, replacing any existing table with the same name
        df.to_sql(table_name, con=self.engine,
                  if_exists='replace', index=False)
        print(
            f"[Database] Successfully populated table '{table_name}' inside the schema.")


class LeastSquaresOptimizer:
    """
    A class to perform Least-Squares optimization to find the best-fitting ideal function for each training dataset.
    """

    def __init__(self, train_df, ideal_df):
        self.train_df = train_df
        self.ideal_df = ideal_df
        # Dictionary to store the best-fitting ideal function for each training dataset
        self.selected_functions = {}
        # Dictionary to store the maximum absolute deviation for each ideal function
        self.max_train_deviations = {}

    def analyze_fits(self) -> dict:
        """
        Analyzes the training datasets against the ideal functions to determine the best fit for each.
        """
        print("\n=== [DIAGNOSTIC] Starting Fitness Matrix Evaluation ===")

        # Checkpoint 1: Print the dimensions and columns of the training and ideal DataFrames for initial verification
        print(
            f"[Check 1] Training DataFrame Dimensions: {self.train_df.shape}")
        print(
            f"[Check 1] Training Columns Found: {list(self.train_df.columns)}")
        print(
            f"[Check 1] Ideal DataFrame Dimensions:    {self.ideal_df.shape}")

        # Checkpoint 2: Ensure that the 'X' coordinate axis is present in both DataFrames
        assert 'X' in self.train_df.columns, "Assertion Failed: 'X' missing from training data headers!"
        assert 'X' in self.ideal_df.columns, "Assertion Failed: 'X' missing from ideal data headers!"
        print("[Check 2] 'X' coordinate axis confirmed in both dataframes.")

        # Checkpoint 3: Verify that the 'X' coordinate axis is of the same data type in both DataFrames
        print(f"[Check 3] Training 'X' Dtype: {self.train_df['X'].dtype}")
        print(f"[Check 3] Ideal 'X' Dtype:    {self.ideal_df['X'].dtype}")

        # Checkpoint 4: Ensure that the number of rows in both DataFrames is equal, as this is critical for alignment
        if len(self.train_df) != len(self.ideal_df):
            print(f"[WARN] Length mismatch! Train rows: {len(self.train_df)}, Ideal rows: {len(self.ideal_df)}")

        # Explicitly verify if the coordinate values match up
        if not np.allclose(self.train_df['X'].values, self.ideal_df['X'].values, atol=1e-5):
            print("[CRITICAL] Coordinate Alignment Failure!")
            print(f"First 3 Train X: {self.train_df['X'].values[:3]} vs Ideal X: {self.ideal_df['X'].values[:3]}")
            raise ValueError("X-coordinate values are not aligned or sorted identically between files.")

        print("[Check 4] X-coordinate alignment verified successfully.")

        train_cols = [c for c in self.train_df.columns if c != 'X']
        ideal_cols = [c for c in self.ideal_df.columns if c != 'X']

        # Checkpoint 5: Verify we actually parsed columns to compare
        print(f"[Check 5] Target evaluation loop sizes: {len(train_cols)} Train vs {len(ideal_cols)} Ideal columns.")

        for t_col in train_cols:
            best_ideal_col = None
            min_sse = float('inf')
            t_values = self.train_df[t_col].values

            # Diagnostic check per training column
            print(f"\n---> Optimizing for target: {t_col} (Checking against all 50 functions...)")

            for i_col in ideal_cols:
                i_values = self.ideal_df[i_col].values

                # Core mathematical calculation
                sse = np.sum((t_values - i_values) ** 2)

                if sse < min_sse:
                    min_sse = sse
                    best_ideal_col = i_col

            self.selected_functions[t_col] = best_ideal_col

            # Map absolute deviations
            abs_deviations = np.abs(t_values - self.ideal_df[best_ideal_col].values)
            self.max_train_deviations[best_ideal_col] = np.max(abs_deviations)

            print(f"     [Matched] {t_col} -> {best_ideal_col} | Min SSE: {min_sse:.4f} | Max Dev: {self.max_train_deviations[best_ideal_col]:.4f}")

        print("\n=== [DIAGNOSTIC] Optimization Matrix Complete ===")
        return self.selected_functions
    

# --- Initial Testing Execution Block ---
if __name__ == "__main__":
    # Define the directory where the CSV files are located. Adjust this path as necessary by changing the value of DATA_DIR.
    DATA_DIR = "."

    loader = CSVDataLoader(directory_path=DATA_DIR)

    print("--- Testing Ingestion Phase ---")
    # Load the CSV files into DataFrames and handle any exceptions that may arise during the loading process.
    try:
        # Load the CSV files into DataFrames
        train_df = loader.load_csv("train.csv")
        ideal_df = loader.load_csv("ideal.csv")
        test_df = loader.load_csv("test.csv")

        print("\nStep 1 Ingestion verification complete. Proceeding with database structures.")

    # Handle any exceptions that occur during the CSV loading process and provide a clear error message.
    except Exception as e:
        print(f"\n[Execution Failure] Ingestion halted: {e}")

    # ─── CONNECTION STRING CONFIGURATION ──────────────────────────────────────
    # The connection string is set to use SQLite for local database storage. 
    CONNECTION_URI = "sqlite:///pwpwa_data.db"
    # ──────────────────────────────────────────────────────────────────────────
    
    try:
        # 1. Initialize the DatabaseManager with the connection string
        db_manager = DatabaseManager(connection_string=CONNECTION_URI)

        print("\n--- Starting Database Ingestion Phase ---")
        # 2. Save the DataFrames to the database, creating tables dynamically based on their structure
        db_manager.save_dataframe(train_df, "training_data")
        db_manager.save_dataframe(ideal_df, "ideal_functions")

        print("\nStep 2 Completed Successfully. Structural data is safely stored in SQL.")

    except Exception as e:
        print(f"\n[Execution Failure] Database phase halted: {e}")
    
    try:
        # 3. Perform Least-Squares optimization to find the best-fitting ideal functions for each training dataset
        print("\n--- Starting Optimization Phase ---")
        optimizer = LeastSquaresOptimizer(train_df=train_df, ideal_df=ideal_df)
        chosen_functions = optimizer.analyze_fits()

        print(f"\nChosen Ideal Functions Mapping: {chosen_functions}")
        print("\nStep 3 Completed Successfully. Ideal functions are chosen and margins calculated.")
        
    except Exception as e:
        print(f"\n[Execution Failure] Optimization phase halted: {e}")
    
