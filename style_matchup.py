import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score

def main():
    # Read data from cumulative_style.csv
    df = pd.read_csv('cumulative_style.csv')

    # Ensure winner is binary (0/1). If winner is 'True'/'False' strings, convert them:
    if df['winner'].dtype == 'object':
        df['winner'] = df['winner'].map({True: 1, 'True': 1, False: 0, 'False': 0})
    else:
        # If it's boolean, convert to int
        if df['winner'].dtype == 'bool':
            df['winner'] = df['winner'].astype(int)

    # Check for required columns
    if 'style' not in df.columns or 'opponent_style' not in df.columns or 'winner' not in df.columns:
        raise ValueError("The input file must contain 'style', 'opponent_style', and 'winner' columns.")

    # Prepare data for style matchup model
    X = df[['style', 'opponent_style']]
    y = df['winner']

    # One-hot encode style columns
    X_encoded = pd.get_dummies(X, columns=['style', 'opponent_style'], drop_first=False)

    # Split data to evaluate performance for style-only model
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, random_state=42, stratify=y)

    # Train logistic regression model for style matchup
    model = LogisticRegression(solver='lbfgs', max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluate performance
    y_prob_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob_test)
    y_pred_test = (y_prob_test >= 0.5).astype(int)
    acc = accuracy_score(y_test, y_pred_test)

    print("Style-only Logistic Regression Model Results:")
    print(f"AUC: {auc:.4f}")
    print(f"Accuracy: {acc:.4f}")

    # Predict probabilities for all rows to create style_matchup
    y_prob = model.predict_proba(X_encoded)[:, 1]
    df['style_matchup'] = y_prob

    # Compute additional difference columns if the base and opponent columns are available
    diff_specs = [
        ('significant_strikes_attempted_per_sec', 'opponent_significant_strikes_attempted_per_sec', 'diff_significant_strikes_attempted_per_sec'),
        ('takedown_attempted_per_sec', 'opponent_takedown_attempted_per_sec', 'diff_takedown_attempted_per_sec'),
        ('takedown_landed_per_sec', 'opponent_takedown_landed_per_sec', 'diff_takedown_landed_per_sec'),
        ('strike_landed_to_head_per_sec', 'opponent_strike_landed_to_head_per_sec', 'diff_strike_landed_to_head_per_sec'),
        ('strike_landed_to_leg_per_sec', 'opponent_strike_landed_to_leg_per_sec', 'diff_strike_landed_to_leg_per_sec'),
        ('submission_attempt_per_sec', 'opponent_submission_attempt_per_sec', 'diff_submission_attempt_per_sec'),
    ]

    for base_col, opp_col, diff_col in diff_specs:
        if base_col in df.columns and opp_col in df.columns:
            df[diff_col] = df[base_col] - df[opp_col]
        else:
            print(f"Warning: Could not find both '{base_col}' and '{opp_col}' to compute {diff_col}.")

    # Insert style_matchup between opponent_style and winner
    cols = list(df.columns)
    if 'opponent_style' not in cols or 'winner' not in cols:
        raise ValueError("Columns 'opponent_style' or 'winner' are missing.")

    # Remove 'style_matchup' if already there, just in case
    if 'style_matchup' in cols:
        cols.remove('style_matchup')

    # Remove 'winner' to reinsert later
    cols.remove('winner')
    opp_index = cols.index('opponent_style')
    # Insert style_matchup after opponent_style
    cols.insert(opp_index+1, 'style_matchup')
    # Add winner at the end
    cols.append('winner')

    df_final = df[cols]

    # Save to cumulative_style_matchup.csv
    df_final.to_csv('cumulative_style_matchup.csv', index=False)
    print("cumulative_style_matchup.csv has been created with the style_matchup column added and difference columns computed.")

if __name__ == '__main__':
    main()