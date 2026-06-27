"""
DLMDSPWP01 - Programming with Python Written Assignment: Entry Script
Automated Data Ingestion and Function Analysis Pipeline
"""

# Get necessities to start the programm
import os
import pandas as pd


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

        print(f"[Success] Loaded '{file_name}' with shape {df.shape}")
        return df


# --- Initial Testing Execution Block ---
if __name__ == "__main__":
    # Define the directory where the CSV files are located. Adjust this path as necessary by changing the value of DATA_DIR.
    DATA_DIR = "."

    loader = CSVDataLoader(directory_path=DATA_DIR)

    print("--- Testing Ingestion Phase ---")
    # The following block attempts to load the CSV files and will raise an error if any file is missing or cannot be read.
    try:
        # Load the CSV files into DataFrames
        train_df = loader.load_csv("train.csv")
        ideal_df = loader.load_csv("ideal.csv")
        test_df = loader.load_csv("test.csv")

        print("\nIngestion verification complete. Ready for database structures.")

    # Handle any exceptions that occur during the loading process and provide a clear error message.
    except Exception as e:
        print(f"\n[Execution Failure] Ingestion halted: {e}")
