import os

def main():

    # 1. Run first logistic regression
    print("Running basic logistic regression based on performance metrics...")
    print("Creating logistic_master_data.csv...")
    os.system("python base_logistic.py")

    # 2. Training Classifier 
    # Skip this if classifier has been trained recently to save time
    #print("Training neural network to classify fighter styles...")
    #os.system("python train_style_classifier.py")

    # 3. Applying Classifier
    print("Assigning style to each fighter...")
    os.system("python style_classifier.py")

    # 4. Run Regression on Fight Styles
    print("Performing logistic regression on styles...")
    os.system("python style_matchup.py")
    
    # 5. Run Regression on Fight Styles
    print("Adding style score to logistic_master_data.csv...")
    os.system("python style_score.py")

    # 6. Run Regression on Fight Styles
    print("Using logistic regression to create moving average scores...")
    print("Adding moving average scores to logistic_master_data.csv...")
    os.system("python moving_average_logistic.py")
    
    # 7. Calculate and add Gradient Boosting scores
    print("Adding gradient boosting scores to logistic_master_data.csv...")
    os.system("python gradient_boosting.py")

    # 8. Calculate and add Gradient Boosting scores
    print("Adding multi layer perceptron scores to logistic_master_data.csv...")
    os.system("python multi_layer_perceptron.py")

    # 9. Perform Master Logistic Regression
    print("Adding moving average scores to logistic_master_data.csv...")
    os.system("python master_logistic.py")


    print("Finished")

if __name__ == "__main__":
    main()