"""
DLMDSPWP01 - Programming with Python Written Assignment: Main
Automated Data Ingestion and Function Analysis Pipeline
"""

# Get necessary imports to start the program
import os
import numpy as np
import pandas as pd
from sqlalchemy import String, create_engine, Column, Float, Integer
from sqlalchemy.orm import declarative_base, sessionmaker
# --- DIFF: ADDED BOKEH INTERACTIVE VISUALIZATION COMPONENT ---
from bokeh.plotting import figure, output_file, save
from bokeh.layouts import gridplot

Base = declarative_base()

# ─── 1. DATABASE CLASSES
class BaseTable(Base):
    """
    An abstract base class for SQLAlchemy ORM models, providing a common structure for all tables. 
    It includes an auto-incrementing primary key and a float column 'X' that is required for all inheriting tables.
    """
    __abstract__ = True
    id = Column(Integer, primary_key=True, autoincrement=True)
    X = Column(Float, nullable=False)

class TrainingDataTable(BaseTable):
    """Inherits from BaseTable. Represents Table 1 structure."""
    __tablename__ = "training_data"
    Y1 = Column(Float, nullable=False)
    Y2 = Column(Float, nullable=False)
    Y3 = Column(Float, nullable=False)
    Y4 = Column(Float, nullable=False)

class TestDataMappingsTable(BaseTable):
    """Inherits from BaseTable. Represents Table 3 structure."""
    __tablename__ = "test_data_mappings"
    Y = Column(Float, nullable=False)
    Delta_Y = Column(Float, nullable=False)
    No_of_ideal_func = Column(String, nullable=False)

# ─── 2. DATA INGESTION & STORAGE CLASSES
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
            raise FileNotFoundError(f"Critical Error: Target file not found at {full_path}")

        # Read the CSV file into a DataFrame
        df = pd.read_csv(full_path)

        # Strip whitespace from column names to avoid potential issues in downstream processing
        df.columns = df.columns.str.strip()

        # --- DIFF: FORCE UPPERCASE HEADERS AUTOMATICALLY ---
        # This ensures that all column headers are standardized to uppercase, which can help prevent case-sensitivity issues in later stages of data processing.
        df.columns = df.columns.str.upper()

        print(f"[Reading] Successfully loaded '{file_name}' with shape {df.shape}")
        return df

class DatabaseManager:
    """
    A class to manage database interactions, including dynamic table creation and data insertion.
    """
    def __init__(self, connection_string):
        """
        Initializes the DatabaseManager with a connection string for the SQL database.
        """
        self.engine = create_engine(connection_string)
        # self.Session = sessionmaker(bind=self.engine)

    # def create_dynamic_table_model(self, table_name, dataframe):
    #     """
    #     Dynamically creates a SQLAlchemy model class based on the structure of the provided DataFrame.
    #     """
    #     # Define the fields for the new table, starting with an auto-incrementing primary key
    #     fields = {'__tablename__': table_name, 'id': Column(Integer, primary_key=True, autoincrement=True)}

    #     # Iterate over the DataFrame columns and create corresponding SQLAlchemy Column objects
    #     for col_name in dataframe.columns:
    #         fields[col_name] = Column(Float, nullable=False)

    #     # Dynamically create a new model class using the type function
    #     dynamic_model = type(table_name, (Base,), fields)
    #     return dynamic_model

    def save_dataframe(self, df, table_name):
        """
        Saves a pandas DataFrame to the database, creating the table dynamically based on the DataFrame's structure.
        """
        # Create the dynamic table model based on the DataFrame's structure
        # self.create_dynamic_table_model(table_name, df)
        Base.metadata.create_all(self.engine)

        # Use pandas' to_sql method to insert the DataFrame into the database, replacing any existing table with the same name
        df.to_sql(table_name, con=self.engine, if_exists='replace', index=False)
        print(f"[Database] Successfully populated table '{table_name}' inside the schema.")

# ─── 3. MATHEMATICAL CLASSES (Least-Squares)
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

    def analyze_fits(self):
        """
        Analyzes the training datasets against the ideal functions to determine the best fit for each.
        """
        print("\n=== [DIAGNOSTIC] Starting Fitness Matrix Evaluation ===")

        # Checkpoint 1: Print the dimensions and columns of the training and ideal DataFrames for initial verification
        print(f"[Check 1] Training DataFrame Dimensions: {self.train_df.shape}")
        print(f"[Check 1] Training Columns Found: {list(self.train_df.columns)}")
        print(f"[Check 1] Ideal DataFrame Dimensions:    {self.ideal_df.shape}")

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

        # # Explicitly verify if the coordinate values match up
        # if not np.allclose(self.train_df['X'].values, self.ideal_df['X'].values, atol=1e-5):
        #     print("[CRITICAL] Coordinate Alignment Failure!")
        #     print(f"First 3 Train X: {self.train_df['X'].values[:3]} vs Ideal X: {self.ideal_df['X'].values[:3]}")
        #     raise ValueError("X-coordinate values are not aligned or sorted identically between files.")

        # print("[Check 4] X-coordinate alignment verified successfully.")

        train_cols = [c for c in self.train_df.columns if c != 'X']
        ideal_cols = [c for c in self.ideal_df.columns if c != 'X']

        # Checkpoint 5: Print the number of training columns versus ideal columns to ensure that the optimization loop will run correctly
        print(f"[Check 5] Target evaluation loop sizes: {len(train_cols)} Train vs {len(ideal_cols)} Ideal columns.")

        for t_col in train_cols:
            best_ideal_col = None
            min_sse = float('inf')
            t_values = self.train_df[t_col].values

            # Diagnostic check per training column
            print(f"\n---> Optimizing for target: {t_col} (Checking against all 50 functions)")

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

# ─── 4. EVALUATION & EXCEPTION CLASSES
class DataValidationError(Exception):
    """Raised when incoming test rows violate structural expectations."""
    pass

class MappingThresholdExceeded(Exception):
    """Raised when a test point falls outside the allowed deviation threshold."""
    pass

class TestDataEvaluator:
    """
    Evaluates the performance of the selected ideal functions against the test dataset.
    """
    def __init__(self, test_df, ideal_df, selected_funcs, max_train_deviations):
        self.test_df = test_df
        self.ideal_df = ideal_df
        self.selected_funcs = selected_funcs  # Format: {'Y1': 'Y35', ...}
        self.max_train_deviations = max_train_deviations  # Format: {'Y35': 0.123, ...}
        self.mapped_results = []

    def evaluate_pipeline(self):
        """
        Evaluates the selected ideal functions against the test dataset.
        """
        print("\n=== Starting Test Data Streaming & Evaluation ===")
        sqrt_2 = np.sqrt(2)

        # Iterate over each row in the test DataFrame
        for idx, row in self.test_df.iterrows():
            x_val = row['X']
            y_val = row['Y']

            # Find the corresponding row in the ideal DataFrame based on the X-coordinate
            ideal_row = self.ideal_df[self.ideal_df['X'] == x_val]            
            if ideal_row.empty:
                # Raise an error if the X-coordinate is not found in the ideal DataFrame
                raise DataValidationError(f"Missing X-coordinate mapping in reference data for X={x_val}")

            best_match_func = None
            min_deviation = float('inf')

            # Evaluate each selected ideal function
            for train_col, ideal_col in self.selected_funcs.items():
                ideal_y = ideal_row[ideal_col].values[0]
                current_dev = np.abs(y_val - ideal_y)
                
                # Calculate the maximum allowed deviation based on the training data's maximum deviation for this ideal function
                max_allowed_dev = self.max_train_deviations[ideal_col] * sqrt_2

                if current_dev <= max_allowed_dev:
                    # Update the best match if this function has a smaller deviation
                    if current_dev < min_deviation:
                        min_deviation = current_dev
                        best_match_func = ideal_col

            # Append the result if a matching ideal function was found
            if best_match_func is not None:
                self.mapped_results.append({
                    'X (test func)': x_val,
                    'Y (test func)': y_val,
                    'Delta Y (test func)': min_deviation,
                    'No. of ideal func': best_match_func})
            else:
                # If no ideal function matched within the allowed deviation, pass and continue to the next test point. IF WISHED, a warning could be logged here for further analysis.
                # print(f"[WARN] Test point at X={x_val} with Y={y_val} exceeded all deviation thresholds. No ideal function matched.")
                pass

        # Convert the mapped results into a DataFrame for easier analysis and return it
        results_df = pd.DataFrame(self.mapped_results)
        print(f"[Mapping] Stream processing finished. Mapped {len(results_df)} out of {len(self.test_df)} test entries.")
        return results_df

# ─── 5. VISUALIZATION VIA BOKEH
class BokehVisualizer:
    """
    A visualizer for generating interactive Bokeh plots to compare training data, ideal functions, and test point mappings.
    """
    def __init__(self, train_df, ideal_df, results_df, chosen_funcs):
        self.train_df = train_df
        self.ideal_df = ideal_df
        self.results_df = results_df
        # Format: {'Y1': 'Y24', 'Y2': 'Y40', ...}
        self.chosen_funcs = chosen_funcs

    def generate_plots(self, output_filename = "pwpwa_visualization.html"):
        """ Generates an interactive Bokeh visualization comparing training datasets, ideal functions, and mapped test points. The output is saved as an HTML file.
        """
        output_file(output_filename)
        plots_list = []

        # Define a color palette for the training datasets to ensure visual distinction
        colors = ['blue', 'brown', 'gray', 'olive']

        # Iterate over the chosen functions to create individual plots for each training dataset and its corresponding ideal function
        for idx, (train_col, ideal_col) in enumerate(self.chosen_funcs.items()):

            # Create a new Bokeh figure for the current training dataset and ideal function
            p = figure(
                title=f"Regression Analysis: {train_col} matched to Ideal Function {ideal_col}",
                x_axis_label="X",
                y_axis_label="Y",
                width=550,
                height=400,
                tools="pan,box_zoom,reset,save"
            )

            # 1. Plot the Ideal Function Line
            p.line(
                self.ideal_df['X'],
                self.ideal_df[ideal_col],
                legend_label=f"Ideal: {ideal_col}",
                line_width=2.5,
                color="black"
            )

            # 2. Plot the Training Dataset Points
            p.scatter(
                self.train_df['X'],
                self.train_df[train_col],
                legend_label=f"Train: {train_col}",
                size=5,
                color=colors[idx],
                alpha=0.6
            )

            # 3. Plot the Mapped Test Points that correspond to the current ideal function
            matched_subset = self.results_df[self.results_df['No. of ideal func'] == ideal_col]

            if not matched_subset.empty:
                p.scatter(
                    matched_subset['X (test func)'],
                    matched_subset['Y (test func)'],
                    legend_label=f"Mapped Test Points ({len(matched_subset)})",
                    size=8,
                    marker="triangle",
                    color="red",
                    alpha=0.8
                )

            # Configure the legend to be interactive and positioned at the top left of the plot
            p.legend.location = "top_left"
            # Allow users to click on legend items to hide/show corresponding plot elements for better clarity
            p.legend.click_policy = "hide"
            plots_list.append(p)

        # Arrange the individual plots in a grid layout with 2 columns and save the interactive dashboard as an HTML file
        grid = gridplot(plots_list, ncols=2)
        save(grid)
        print(f"[Visualization] Interactive dashboard compiled and saved to '{output_filename}'")


# --- Initial Testing Execution Block ---
if __name__ == "__main__":
    print("\n=== Data Pipeline Execution ===\n")

    # Define the directory where the CSV files are located. Adjust this path as necessary by changing the value of DATA_DIR.
    DATA_DIR = "."

    loader = CSVDataLoader(directory_path=DATA_DIR)
    
    print("--- Ingestion Phase ---")
    # Load the CSV files into DataFrames and handle any exceptions that may arise during the loading process.
    try:
        train_df = loader.load_csv("train.csv")
        ideal_df = loader.load_csv("ideal.csv")
        test_df = loader.load_csv("test.csv")

        print("\nStep 1 Completed Successfully. All CSV files are loaded into DataFrames.")

    except Exception as e:
        print(f"\n[Execution Failure] Ingestion halted: {e}")

    # ─── CONNECTION STRING CONFIGURATION ──────────────────────────────────
    # The connection string is set to use SQLite for local database storage. 
    CONNECTION_URI = "sqlite:///pwpwa_data.db"
    # ──────────────────────────────────────────────────────────────────────
    
    print("\n--- Starting Database Ingestion Phase ---")
    try:
        # 1. Initialize the DatabaseManager with the connection string
        db_manager = DatabaseManager(connection_string=CONNECTION_URI)

        # 2. Save the DataFrames to the database, creating tables dynamically based on their structure
        db_manager.save_dataframe(train_df, "training_data")
        db_manager.save_dataframe(ideal_df, "ideal_functions")

        print("\nStep 2 Completed Successfully. Structural data is safely stored in SQL.")
    except Exception as e:
        print(f"\n[Execution Failure] Database phase halted: {e}")
    
    print("\n--- Starting Optimization Phase ---")
    try:
        # 3. Perform Least-Squares optimization to find the best-fitting ideal functions for each training dataset
        optimizer = LeastSquaresOptimizer(train_df=train_df, ideal_df=ideal_df)
        chosen_functions = optimizer.analyze_fits()

        print(f"\nChosen Ideal Functions Mapping: {chosen_functions}")
        print("\nStep 3 Completed Successfully. Ideal functions are chosen and margins calculated.")
    except Exception as e:
        print(f"\n[Execution Failure] Optimization phase halted: {e}")
    
    print("\n--- Starting Test Evaluation Phase ---")
    try:
        # 4. Evaluate the test dataset against the selected ideal functions and their maximum deviations
        evaluator = TestDataEvaluator(test_df=test_df, ideal_df=ideal_df,
                                      selected_funcs=chosen_functions,
                                      max_train_deviations=optimizer.max_train_deviations)
        results_df = evaluator.evaluate_pipeline()

        print(f"\nMapped Results DataFrame:\n{results_df.head()}")
        print("\nStep 4 Completed Successfully. Test data evaluation finished.")
    except Exception as e:
        print(f"\n[Execution Failure] Test evaluation phase halted: {e}")

    print("\n--- Saving Evaluation Results to Database ---")
    try:
        # 5. Save the evaluation results to the database for further analysis or reporting
        db_manager.save_dataframe(results_df, "evaluation_results")

        print("\nStep 5 Completed Successfully. Evaluation results are stored in SQL.")
    except Exception as e:
        print(f"\n[Execution Failure] Saving evaluation results halted: {e}")
    
    print("\n--- Starting Visualization Gathering Phase ---")
    try:
        # 6. Generate interactive visualizations to compare training datasets, ideal functions, and mapped test points
        visualizer = BokehVisualizer(
            train_df=train_df,
            ideal_df=ideal_df,
            results_df=results_df,
            chosen_funcs=chosen_functions
        )
        visualizer.generate_plots()

        print("\nStep 6 Completed Successfully. Visualizations generated.")
    except Exception as e:
        print(f"\n[Execution Failure] Visualization phase halted: {e}")

    print("\n=== All Phases Completed. Pipeline Execution Finished ===")