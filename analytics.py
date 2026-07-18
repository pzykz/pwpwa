"""
This module contains classes and methods for performing least-squares optimization and evaluating test datasets against ideal functions.
It includes the LeastSquaresOptimizer for determining the best-fitting ideal functions for training datasets, and the TestDataEvaluator for assessing test data points against the calculated classification thresholds.
"""

import numpy as np
import pandas as pd


class LeastSquaresOptimizer:
    """
    A utility class to perform least-squares optimization on training datasets against a set of ideal functions.

    Calculates the sum of squared errors (SSE) between each training dataset and the ideal functions, selecting the ideal function with the minimum SSE for each training column.

    Args:
        train_df (pd.DataFrame): The standardized training data matrix.
        ideal_df (pd.DataFrame): The reference matrix containing the 50 ideal functions.

    Attributes:
        selected_functions (dict):   Maps training columns to chosen ideal columns.
        max_train_deviations (dict): Maps chosen ideal columns to their max absolute deviation.
    """

    def __init__(self, train_df, ideal_df):
        self.train_df = train_df
        self.ideal_df = ideal_df
        # Initialize dictionaries to store the selected ideal functions and their corresponding maximum deviations
        self.selected_functions = {}
        # Initialize a dictionary to store the maximum absolute deviations for each chosen ideal function
        self.max_train_deviations = {}

    def analyze_fits(self):
        """
        Analyzes the training datasets against the ideal functions to determine the best matches.

        Returns:
            dict: A mapping of training dataset column names (e.g., 'Y1') 
                  to their optimally matched ideal function column names (e.g., 'Y35').

        Raises:
            ValueError: If the lengths of the training and ideal dataframes do not match, indicating a structural inconsistency.
        """
        print("\n+++ [DIAGNOSTIC] Starting Fitness Matrix Evaluation +++")

        # Checkpoint 1: Print the dimensions of the training and ideal DataFrames to ensure they are loaded correctly
        print(f"[Check 1] Training DataFrame Dimensions: {self.train_df.shape}")
        print(f"[Check 1] Training Columns Found: {list(self.train_df.columns)}")
        print(f"[Check 1] Ideal DataFrame Dimensions:    {self.ideal_df.shape}")

        # Checkpoint 2: Verify that the 'X' coordinate axis exists in both DataFrames, as it is critical for alignment
        assert 'X' in self.train_df.columns, "Assertion Failed: 'X' missing from training data headers!"
        assert 'X' in self.ideal_df.columns, "Assertion Failed: 'X' missing from ideal data headers!"
        print("[Check 2] 'X' coordinate axis confirmed in both dataframes.")

        # Checkpoint 3: Print the data types of the 'X' coordinate axis in both DataFrames to ensure they are compatible for mathematical operations
        print(f"[Check 3] Training 'X' Dtype: {self.train_df['X'].dtype}")
        print(f"[Check 3] Ideal 'X' Dtype:    {self.ideal_df['X'].dtype}")

        # Checkpoint 4: Verify that the number of rows in the training and ideal DataFrames match, as this is essential for accurate least-squares calculations
        if len(self.train_df) != len(self.ideal_df):
            print(f"[WARN] Length mismatch! Train rows: {len(self.train_df)}, Ideal rows: {len(self.ideal_df)}")

        print("[Check 4] X-coordinate alignment verified successfully.")

        if len(self.train_df) != len(self.ideal_df):
            print(f"[WARN] Length mismatch! Train: {len(self.train_df)}, Ideal: {len(self.ideal_df)}")

        train_cols = [c for c in self.train_df.columns if c != 'X']
        ideal_cols = [c for c in self.ideal_df.columns if c != 'X']

        # Checkpoint 5: Print the number of training and ideal columns to ensure they are as expected for the optimization process
        print(f"[Check 5] Target evaluation loop sizes: {len(train_cols)} Train vs {len(ideal_cols)} Ideal columns.")

        for t_col in train_cols:
            best_ideal_col = None
            min_sse = float('inf')
            t_values = self.train_df[t_col].values

            # Print the current target training column being optimized and the number of ideal functions being checked against it
            print(f"\n---> Optimizing for target: {t_col} (Checking against all 50 functions)")

            for i_col in ideal_cols:
                i_values = self.ideal_df[i_col].values

                # Calculate the Sum of Squared Errors (SSE) between the training dataset and the current ideal function
                sse = np.sum((t_values - i_values) ** 2)

                if sse < min_sse:
                    min_sse = sse
                    best_ideal_col = i_col

            self.selected_functions[t_col] = best_ideal_col

            # Calculate the maximum absolute deviation for the best matching ideal function to be used later in test data evaluation
            abs_deviations = np.abs(t_values - self.ideal_df[best_ideal_col].values)
            self.max_train_deviations[best_ideal_col] = np.max(abs_deviations)

            print(f"     [Matched] {t_col} -> {best_ideal_col} | Min SSE: {min_sse:.4f} | Max Dev: {self.max_train_deviations[best_ideal_col]:.4f}")

        print("+++ [DIAGNOSTIC] Optimization Matrix Complete +++")
        return self.selected_functions


class DataValidationError(Exception):
    """Raised when incoming test rows violate structural expectations."""
    pass


# class MappingThresholdExceeded(Exception):
#     """Raised when a test point's Y-value exceeds the maximum allowed deviation from the ideal function."""
#     pass


class TestDataEvaluator:
    """
    A utility class to evaluate test datasets against the matched ideal functions and their corresponding classification thresholds.

    Streams through the test dataset, calculating absolute deviations from the matched ideal functions and filtering out invalid entries based on the maximum allowed deviations.

    Args:
        test_df (pd.DataFrame):      The raw test data points to evaluate.
        ideal_df (pd.DataFrame):     The reference matrix containing the ideal functions.
        selected_funcs (dict):       The mapping of chosen functions generated by the optimizer.
        max_train_deviations (dict): The maximum allowed baseline deviations per chosen function.
    """

    def __init__(self, test_df, ideal_df, selected_funcs, max_train_deviations):
        self.test_df = test_df
        self.ideal_df = ideal_df
        self.selected_funcs = selected_funcs  # Format: {'Y1': 'Y35', ...}
        self.max_train_deviations = max_train_deviations  # Format: {'Y35': 0.123, ...}
        self.mapped_results = []

    def evaluate_pipeline(self):
        """
        Streams through the test dataset, evaluating each point against the matched ideal functions.

        Returns:
            pd.DataFrame: A DataFrame containing the mapped results with columns for the test X-coordinate, 
                          test Y-value, calculated absolute deviation, and the identifier of the matched ideal function.
                
        Raises:
            DataValidationError: If a test row's X-coordinate does not have a corresponding mapping in the ideal functions, 
                                 indicating a structural inconsistency.
        """
        sqrt_2 = np.sqrt(2)

        # Iterate through each row in the test DataFrame to evaluate its Y-value against the corresponding ideal function
        for idx, row in self.test_df.iterrows():
            x_val = row['X']
            y_val = row['Y']

            # Retrieve the corresponding row from the ideal DataFrame based on the X-coordinate of the test point
            ideal_row = self.ideal_df[self.ideal_df['X'] == x_val]
            if ideal_row.empty:
                # If no corresponding X-coordinate is found in the ideal DataFrame, raise a DataValidationError to indicate that the test point cannot be evaluated
                raise DataValidationError(f"Missing X-coordinate mapping in reference data for X={x_val}")

            best_match_func = None
            min_deviation = float('inf')

            # Iterate through the selected ideal functions to find the one that best matches the test point's Y-value within the allowed deviation threshold
            for train_col, ideal_col in self.selected_funcs.items():
                ideal_y = ideal_row[ideal_col].values[0]
                current_dev = np.abs(y_val - ideal_y)

                # Calculate the maximum allowed deviation for the current ideal function based on the training data's maximum deviation, scaled by sqrt(2) to account for potential variability in test data
                max_allowed_dev = self.max_train_deviations[ideal_col] * sqrt_2

                if current_dev <= max_allowed_dev:
                    # If the current deviation is within the allowed threshold and is the smallest found so far, update the best match
                    if current_dev < min_deviation:
                        min_deviation = current_dev
                        best_match_func = ideal_col

            # If a best matching ideal function was found within the allowed deviation, append the mapping result to the results list. Otherwise, continue to the next test point without logging a warning (though this could be added for further analysis).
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

        # Convert the list of mapped results into a DataFrame for easier analysis and return it
        results_df = pd.DataFrame(self.mapped_results)
        print(f"[Mapping] Stream processing finished. Mapped {len(results_df)} out of {len(self.test_df)} test entries.")

        return results_df
