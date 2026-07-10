import subprocess
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent


def run_script(filename):
    """Run one pipeline stage and stop immediately if that stage fails."""
    subprocess.run(
        [sys.executable, str(SCRIPT_DIR / filename)],
        cwd=SCRIPT_DIR,
        check=True,
    )

def main():
    # 1. Scrape the data
    print("Running data scraper...", flush=True)
    run_script("advanced_stats_scraper.py")

    # 2. ELO calculations
    print("Running ELO calculations...", flush=True)
    run_script("elo_calculator.py")

    # 3. Transform fighter data
    print("Transforming fighter data...", flush=True)
    run_script("fighter_data_transformation.py")

    # 4. Compile fighter data
    print("Compiling fighter data...", flush=True)
    run_script("compiler.py")

    # 5. Run first logistic regression
    print("Running basic logistic regression based on performance metrics...", flush=True)
    print("Creating logistic_master_data.csv...", flush=True)
    run_script("base_logistic.py")

    # 6. Training Classifier 
    # Skip this if classifier has been trained recently to save time
    print("Training neural network to classify fighter styles...", flush=True)
    run_script("train_style_classifier.py")

    # 7. Applying Classifier
    print("Assigning style to each fighter...", flush=True)
    run_script("style_classifier.py")

    # 8. Run Regression on Fight Styles
    print("Performing logistic regression on styles...", flush=True)
    run_script("style_matchup.py")
    
    # 9. Add style matchup scores
    print("Adding style score to logistic_master_data.csv...", flush=True)
    run_script("style_score.py")

    run_script("style_visualizer.py")

    # 10. Create moving avearges and add them to csv
    print("Using logistic regression to create moving average scores...", flush=True)
    print("Adding moving average scores to logistic_master_data.csv...", flush=True)
    run_script("moving_average_logistic.py")
    
    # 11. Calculate and add Gradient Boosting scores
    print("Calculating gradient boosting scores and adding to logistic_master_data.csv...", flush=True)
    run_script("gradient_boosting.py")

    print("Adding multi layer perceptron scores to logistic_master_data.csv...", flush=True)
    run_script("multi_layer_perceptron.py")

    # 12. Get betting odds for each fight
    print("Scraping internet for betting odds...", flush=True)
    run_script("odds_scraper.py")

    # 13. Combine the datasets for my predictions and for betting market predictions
    print("Merging odds data with master data", flush=True)
    run_script("merge_datasets.py")

    # 14. Fetch upcoming UFC cards and generate all prediction output files.
    # gradient_predictions.py uses the same UFCStats browser-challenge handling
    # as the historical scraper, so a normal `python3 master.py` run includes
    # both the data refresh and upcoming-fight predictions.
    print("Fetching upcoming fights and generating actionable insights...", flush=True)
    run_script("gradient_predictions.py")

    print("Finished", flush=True)

if __name__ == "__main__":
    main()
