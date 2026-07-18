"""
Unit tests for the analytics module, specifically focusing on the LeastSquaresOptimizer and TestDataEvaluator classes. 
These tests validate the correctness of the regression matrix math and the classification boundary threshold logic, ensuring that the implemented algorithms behave as expected under controlled conditions.
The tests include scenarios for selecting the closest ideal function based on least-squares fitting, calculating maximum deviations, and evaluating test data points against defined thresholds. 
Additionally, the tests check for proper exception handling when structural data expectations are violated.
"""

from analytics import LeastSquaresOptimizer, TestDataEvaluator, DataValidationError
import numpy as np
import unittest
import pandas as pd


class TestLeastSquaresOptimizer(unittest.TestCase):
    """
    Test suite for the LeastSquaresOptimizer regression fitting logic.

    Validates that the optimizer correctly identifies the closest ideal function based on least-squares fitting and accurately computes the maximum deviation for each training dataset.
    """

    def setUp(self):
        """
        Synthesizes training and ideal datasets for regression testing.

        The training dataset consists of a single linear function, while the ideal dataset contains two functions: 
        one that closely matches the training data and another that is significantly deviated.
        """
        # Create a simple training DataFrame with one linear function
        self.train_df = pd.DataFrame({
            'X': [1.0, 2.0, 3.0],
            'Y1': [2.0, 4.0, 6.0]
        })

        # Create a simple ideal DataFrame with two functions: one that closely matches the training data and another that is significantly deviated
        self.ideal_df = pd.DataFrame({
            'X': [1.0, 2.0, 3.0],
            'Y_A': [2.1, 4.1, 6.1],
            'Y_B': [10.0, 20.0, 30.0]
        })

    def test_optimizer_selection(self):
        """
        Validates that the optimizer selects the ideal function with the least deviation.

        After running the optimization, the chosen ideal function for 'Y1' should be 'Y_A', which has the least deviation from the training data.
        The test asserts that the mapping returned by the optimizer matches the expected ideal function.
        """
        # Run the optimizer on the synthesized training and ideal datasets
        optimizer = LeastSquaresOptimizer(self.train_df, self.ideal_df)
        chosen = optimizer.analyze_fits()

        # Assert that the chosen ideal function for 'Y1' is 'Y_A', which has the least deviation from the training data.
        self.assertEqual(chosen['Y1'], 'Y_A')

    def test_maximum_deviation_calculation(self):
        """
        Validates that the optimizer correctly computes the maximum deviation for the selected ideal function.

        After running the optimization, the maximum deviation for 'Y_A' should be calculated and stored in the optimizer's max_train_deviations attribute.
        The test asserts that this value is within an acceptable range, confirming the accuracy of the deviation calculation logic.
        """
        # Run the optimizer on the synthesized training and ideal datasets
        optimizer = LeastSquaresOptimizer(self.train_df, self.ideal_df)
        optimizer.analyze_fits()

        # Assert that the maximum deviation for 'Y_A' is calculated correctly and is within an acceptable range.
        max_dev = optimizer.max_train_deviations['Y_A']
        self.assertAlmostEqual(max_dev, 0.1, places=5)


class TestTestDataEvaluator(unittest.TestCase):
    """
    Test suite for the TestDataEvaluator classification logic.

    Validates that the evaluator correctly classifies test data points based on the selected ideal functions and their corresponding maximum deviations.
    The tests include scenarios for valid point mapping within the threshold and exception handling for malformed data that does not meet the structural expectations of the ideal dataset.
    """

    def setUp(self):
        """
        Synthesizes ideal functions and selected mappings for test evaluation.
        """
        # Create a simple ideal DataFrame with one ideal function and a corresponding maximum deviation
        self.ideal_df = pd.DataFrame({'X': [1.0, 2.0], 'Y_A': [2.0, 4.0]})
        self.selected_funcs = {'Y1': 'Y_A'}
        self.max_dev = {'Y_A': 0.5}

    def test_valid_point_mapping(self):
        """
        Validates that the evaluator correctly maps a test point within the maximum deviation threshold.

        The test creates a test DataFrame with a single point that is within the maximum deviation of the selected ideal function.
        The evaluator should classify this point as a valid match, and the test asserts that the mapping is correctly reflected in the results DataFrame.
        """
        # Create a test DataFrame with a single point that is within the maximum deviation of the selected ideal function
        test_df = pd.DataFrame({'X': [1.0], 'Y': [2.5]})

        # Run the evaluator on the synthesized test DataFrame, ideal DataFrame, selected functions, and maximum deviations
        evaluator = TestDataEvaluator(
            test_df, self.ideal_df, self.selected_funcs, self.max_dev)
        results = evaluator.evaluate_pipeline()

        # Assert that the results DataFrame contains the expected mapping for the test point, indicating that it is within the allowed deviation threshold.
        self.assertEqual(len(results), 1)
        self.assertEqual(results.iloc[0]['No. of ideal func'], 'Y_A')

    def test_missing_x_coordinate_exception(self):
        """
        Validates that the evaluator raises a DataValidationError when a test point contains an X-coordinate that does not exist in the reference ideal DataFrame.

        The test creates a test DataFrame with a point that has an X-coordinate not present in the ideal DataFrame, which should trigger the exception.
        The test asserts that the DataValidationError is raised, confirming that the evaluator correctly enforces structural data expectations and handles malformed input appropriately.

        Raises:
            AssertionError: If the DataValidationError is not raised when expected, indicating a failure in the evaluator's validation logic.
        """
        # Create a test DataFrame with a point that has an X-coordinate not present in the ideal DataFrame
        bad_test_df = pd.DataFrame({'X': [99.0], 'Y': [5.0]})

        # Run the evaluator on the malformed test DataFrame, expecting a DataValidationError to be raised due to the missing X-coordinate in the ideal DataFrame
        evaluator = TestDataEvaluator(
            bad_test_df, self.ideal_df, self.selected_funcs, self.max_dev)

        # Assert that a DataValidationError is raised when evaluating the malformed test DataFrame, confirming that the evaluator correctly identifies and handles structural data violations.
        with self.assertRaises(DataValidationError):
            evaluator.evaluate_pipeline()


if __name__ == '__main__':
    unittest.main()
