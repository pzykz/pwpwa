"""
DLMDSPWP01 - Programming with Python Written Assignment: Entry Script
Automated Data Ingestion and Function Analysis Pipeline
"""

# Get necessary imports to start the program
import os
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

        print("\nStep 1 Ingestion verification complete. Proceeding with database structures.")

    # Handle any exceptions that occur during the loading process and provide a clear error message.
    except Exception as e:
        print(f"\n[Execution Failure] Ingestion halted: {e}")

    # ─── CONNECTION STRING CONFIGURATION ──────────────────────────────────────
    # The following connection string is configured for SQLite.
    CONNECTION_URI = "sqlite:///assignment_data.db"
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
    
