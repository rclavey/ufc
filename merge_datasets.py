#!/usr/bin/env python3
"""
merge_datasets.py

Merges logistic_master_data_test.csv with cumulative_odds.csv, creating master_data.csv.

1) Read logistic_master_data_test.csv
2) Read cumulative_odds.csv, focusing on: fighter, date, opponent,
   opening_probability, opponent_opening_probability
3) Convert fighter/date/opponent to lowercase + strip spaces in both dataframes
4) Perform an INNER JOIN on (fighter, date, opponent)
5) Write the merged result to master_data.csv

Requirements:
  - Python 3.x
  - pandas library
"""

import pandas as pd

def main():
    # 1) Read the baseline logistic_master_data_test.csv
    logistic_df = pd.read_csv("logistic_master_data_test.csv")
    
    # 2) Read cumulative_odds.csv
    odds_df = pd.read_csv("cumulative_odds.csv")
    
    # Keep only the columns we need from odds_df
    columns_needed = [
        "fighter",
        "date",
        "opponent",
        "opening_probability",
        "opponent_opening_probability"
    ]
    odds_df = odds_df[columns_needed]

    # 3) Standardize fighter/date/opponent in BOTH dataframes (lowercase, strip spaces)
    for col in ["fighter", "date", "opponent"]:
        logistic_df[col] = logistic_df[col].astype(str).str.lower().str.strip()
        odds_df[col] = odds_df[col].astype(str).str.lower().str.strip()

    # 4) INNER JOIN: only keep rows that appear in both dataframes
    merged_df = pd.merge(
        logistic_df,
        odds_df,
        on=["fighter", "date", "opponent"],
        how="inner"
    )

    # 5) Write to master_data.csv
    merged_df.to_csv("master_data.csv", index=False)
    print(f"Merging complete! {len(merged_df)} matching rows found and saved to 'master_data.csv'.")

if __name__ == "__main__":
    main()
