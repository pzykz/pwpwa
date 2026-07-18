"""
Bokeh Visualizer for Interactive Data Visualization
"""

import pandas as pd
from bokeh.plotting import figure, output_file, save
from bokeh.layouts import gridplot


class BokehVisualizer:
    """
    A utility class to generate interactive visualizations using Bokeh.

    Compares training datasets against their matched ideal functions and visualizes the results in an HTML dashboard.

    Args:
        train_df (pd.DataFrame):   The raw training data matrix.
        ideal_df (pd.DataFrame):   The reference matrix containing the ideal functions.
        results_df (pd.DataFrame): The evaluated test dataset containing mapped points.
        chosen_funcs (dict):       The mapping dictionary linking training columns to ideal columns.
    """

    def __init__(self, train_df, ideal_df, results_df, chosen_funcs):
        self.train_df = train_df
        self.ideal_df = ideal_df
        self.results_df = results_df
        # Format: {'Y1': 'Y24', 'Y2': 'Y40', ...}
        self.chosen_funcs = chosen_funcs

    def generate_plots(self, output_filename = "pwpwa_visualization.html"):
        """
        Generates an interactive Bokeh dashboard comparing training datasets with their matched ideal functions.

        Args:
            output_filename (str, optional): The target filename for the compiled HTML dashboard. Defaults to "pwpwa_visualization.html".
        """
        output_file(output_filename)
        plots_list = []

        # Define a color palette to differentiate between the training datasets in the plots
        colors = ['blue', 'brown', 'gray', 'olive']

        # Iterate through the chosen training datasets and their corresponding ideal functions to create individual plots for each pair
        for idx, (train_col, ideal_col) in enumerate(self.chosen_funcs.items()):
            # Create a new Bokeh figure for the current training dataset and its matched ideal function, setting titles, axis labels, dimensions, and interactive tools
            p = figure(
                title=f"Regression Analysis: {train_col} matched to {ideal_col}",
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

            # 2. Plot the Training Data Points
            p.scatter(
                self.train_df['X'],
                self.train_df[train_col],
                legend_label=f"Train: {train_col}",
                size=5,
                color=colors[idx],
                alpha=0.6
            )

            # 3. Plot the Mapped Test Points that correspond to the current ideal function, if any exist. 
            # This is done by filtering the results DataFrame for entries that match the current ideal function.
            matched_subset = self.results_df[self.results_df['No. of ideal func'] == ideal_col]

            # If there are matched test points, plot them as red triangles to highlight their positions relative to the training and ideal data.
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

            # Configure the legend to be positioned at the top left of the plot and allow users to click on legend items to hide/show corresponding plot elements for better clarity
            p.legend.location = "top_left"
            # Set the click policy for the legend to "hide" so that clicking on a legend item will toggle the visibility of the corresponding glyphs in the plot
            p.legend.click_policy = "hide"
            plots_list.append(p)

        # Arrange the individual plots into a grid layout with 2 columns and save the resulting interactive dashboard to an HTML file
        grid = gridplot(plots_list, ncols=2)
        save(grid)
        print(f"[Visualization] Interactive dashboard compiled and saved to '{output_filename}'")
