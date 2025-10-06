import os

def main():
    # 1. Scrape the data
    print("Running data scraper...")
    os.system("python advanced_stats_scraper.py")

    # 2. ELO calculations
    print("Running ELO calculations...")
    os.system("python elo_calculator.py")

    # 3. Transform fighter data
    print("Transforming fighter data...")
    os.system("python fighter_data_transformation.py")

    # 4. Compile fighter data
    print("Compiling fighter data...")
    os.system("python compiler.py")

    # 5. Run first logistic regression
    print("Running basic logistic regression based on performance metrics...")
    print("Creating logistic_master_data.csv...")
    #os.system("python base_logistic.py")

    # 6. Training Classifier 
    # Skip this if classifier has been trained recently to save time
    print("Training neural network to classify fighter styles...")
    os.system("python train_style_classifier.py")

    # 7. Applying Classifier
    print("Assigning style to each fighter...")
    os.system("python style_classifier.py")

    # 8. Run Regression on Fight Styles
    print("Performing logistic regression on styles...")
    os.system("python style_matchup.py")
    
    # 9. Add style matchup scores
    print("Adding style score to logistic_master_data.csv...")
    os.system("python style_score.py")

    # 10. Create moving avearges and add them to csv
    print("Using logistic regression to create moving average scores...")
    print("Adding moving average scores to logistic_master_data.csv...")
    os.system("python moving_average_logistic.py")
    
    # 11. Calculate and add Gradient Boosting scores
    print("Calculating gradient boosting scores and adding to logistic_master_data.csv...")
    os.system("python gradient_boosting.py")

    print("Adding multi layer perceptron scores to logistic_master_data.csv...")
    os.system("python multi_layer_perceptron.py")

    # 12. Get betting odds for each fight
    print("Scraping internet for betting odds...")
    os.system("python odds_scraper.py")

    # 13. Combine the datasets for my predictions and for betting market predictions
    print("Merging odds data with master data")
    os.system("python merge_datasets.py")

    # 14. Generate output files based on data
    print("Generating actionable insights from data...")
    os.system("python gradient_predictions.py")

    print("Finished")

if __name__ == "__main__":
    main()