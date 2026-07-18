"""
DLMDSPWP01 - Programming with Python Written Assignment: Main
Automated Data Ingestion and Function Analysis Pipeline
"""

# Import necessary libraries for data manipulation, database interaction, and visualization
from sqlalchemy import create_engine
from models import Base, TrainingDataTable, TestDataMappingsTable
from data_handler import CSVDataLoader, DatabaseManager
from analytics import LeastSquaresOptimizer, TestDataEvaluator
from visualization import BokehVisualizer


# --- Initial Testing Execution Block ---
if __name__ == "__main__":
    print("\n=== Data Pipeline Execution ===\n")

    # Define the directory where the CSV files are located. This can be adjusted as needed to point to the correct data source.
    DATA_DIR = "."

    loader = CSVDataLoader(directory_path=DATA_DIR)

    try:
        print("--- Ingestion Phase ---")
        # Load the training, ideal, and test datasets from their respective CSV files into pandas DataFrames. If any file is missing or cannot be read, an exception will be raised and logged.
        train_df = loader.load_csv("train.csv")
        ideal_df = loader.load_csv("ideal.csv")
        test_df = loader.load_csv("test.csv")

        print("\nStep 1 Completed Successfully. All CSV files are loaded into DataFrames.")

        # ─── CONNECTION STRING CONFIGURATION ──────────────────────────────────
        # The connection string is set to use SQLite for local database storage. 
        CONNECTION_URI = "sqlite:///pwpwa_data.db"
        # ──────────────────────────────────────────────────────────────────────
    
        print("\n--- Starting Database Ingestion Phase ---")
        # 1. Initialize the DatabaseManager with the specified connection string to handle database interactions
        db_manager = DatabaseManager(connection_string=CONNECTION_URI)

        # 2. Save the training and ideal DataFrames to the database. If the tables do not exist, they will be created automatically. Any existing data in these tables will be replaced.
        db_manager.save_dataframe(train_df, "training_data")
        db_manager.save_dataframe(ideal_df, "ideal_functions")

        print("\nStep 2 Completed Successfully. Structural data is safely stored in SQL.")
    
        print("\n--- Starting Optimization Phase ---")
        # 3. Perform least-squares optimization to determine the best-fitting ideal functions for each training dataset and calculate the maximum deviations for later use in test data evaluation
        optimizer = LeastSquaresOptimizer(train_df=train_df, ideal_df=ideal_df)
        chosen_functions = optimizer.analyze_fits()

        print(f"\nChosen Ideal Functions Mapping: {chosen_functions}")
        print("\nStep 3 Completed Successfully. Ideal functions are chosen and margins calculated.")
    
        print("\n--- Starting Test Evaluation Phase ---")
        # 4. Evaluate the test dataset against the selected ideal functions, using the maximum deviations calculated from the training datasets to determine if each test point is a valid match or exceeds the allowed threshold
        evaluator = TestDataEvaluator(test_df=test_df, ideal_df=ideal_df, 
                                      selected_funcs=chosen_functions,
                                      max_train_deviations=optimizer.max_train_deviations)
        results_df = evaluator.evaluate_pipeline()

        print(f"\nMapped Results DataFrame:\n{results_df.head()}")
        print("\nStep 4 Completed Successfully. Test data evaluation finished.")

        print("\n--- Saving Evaluation Results to Database ---")
        # 5. Save the evaluation results DataFrame to the database for future analysis and visualization. If the table does not exist, it will be created automatically. Any existing data in this table will be replaced.
        db_manager.save_dataframe(results_df, "evaluation_results")

        print("\nStep 5 Completed Successfully. Evaluation results are stored in SQL.")
    
        print("\n--- Starting Visualization Gathering Phase ---")
        # 6. Generate interactive visualizations using Bokeh to compare the training datasets, ideal functions, and mapped test points. The visualizations will be saved as an HTML file for easy sharing and analysis.
        visualizer = BokehVisualizer(
            train_df=train_df,
            ideal_df=ideal_df,
            results_df=results_df,
            chosen_funcs=chosen_functions
        )
        visualizer.generate_plots()

        print("\nStep 6 Completed Successfully. Visualizations generated.")

        print("\n=== All Phases Completed. Pipeline Execution Finished ===")

    except Exception as e:
        print(f"\n[Execution Failure] Pipeline execution halted: {e}")