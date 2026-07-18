"""
This module provides utility classes for handling CSV data ingestion and database management.
It includes the CSVDataLoader for reading and normalizing CSV files, and the DatabaseManager for
managing database interactions.
"""

import os
import pandas as pd
from sqlalchemy import create_engine
# Import the Base class from models.py to ensure that the database tables are created before writing data
from models import Base


class CSVDataLoader:
    """
    A utility class to handle CSV data ingestion and header normalization.

    Ensures that CSV files are read into pandas DataFrames with consistent formatting, including
    whitespace stripping and uppercase column headers.

    Args:
        directory_path (str): The directory path where the CSV files are located.
    """

    def __init__(self, directory_path):
        self.directory = directory_path

    def load_csv(self, file_name):
        """
        Loads a CSV file into a pandas DataFrame with normalized headers.

        Args:
            file_name (str): The name of the CSV file to be loaded, relative to the specified directory.

        Returns:
            pd.DataFrame: A DataFrame containing the loaded CSV data with stripped whitespace and uppercase column headers.

        Raises:
            FileNotFoundError: If the specified CSV file does not exist in the given directory.
        """
        full_path = os.path.join(self.directory, 
                                "data", # Ensures that the 'data' subdirectory is included in the path
                                file_name)

        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Critical Error: Target file not found at {full_path}")

        # Read the CSV file into a DataFrame and normalize the headers
        df = pd.read_csv(full_path)
        df.columns = df.columns.str.strip().str.upper()

        print(f"[Reading] Successfully loaded '{file_name}' with shape {df.shape}")
        return df


class DatabaseManager:
    """
    A utility class to manage database interactions using SQLAlchemy.

    Utilizes the declarative Base from models.py to ensure that the database schema is created before
    writing data. Provides methods to save pandas DataFrames to the database.

    Args:
        connection_string (str): The SQLAlchemy connection string for the target database.
    """

    def __init__(self, connection_string):
        self.engine = create_engine(connection_string)

    def save_dataframe(self, df, table_name):
        """
        Saves a pandas DataFrame to the specified database table.

        Triggers the creation of database tables based on the imported Base metadata before persisting the DataFrame.

        Args:
            df (pd.DataFrame): The data matrix to persist.
            table_name (str):  The target physical table name in the database.
        """
        # Ensure that the database tables are created before saving the DataFrame
        Base.metadata.create_all(self.engine)

        # Persist the DataFrame to the database, replacing any existing data in the specified table
        df.to_sql(table_name, con=self.engine, if_exists='replace', index=False)
        print(f"[Database] Successfully populated table '{table_name}' inside the schema.")
