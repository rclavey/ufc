import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, accuracy_score
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import os

def remove_multicollinearity(X, threshold=10.0):
    """
    Iteratively remove features with high VIF until all VIFs are below 'threshold'.
    Returns the reduced DataFrame and the list of remaining columns.
    """
    # Start with all columns
    cols = list(X.columns)
    while True:
        vif = pd.DataFrame()
        vif["feature"] = cols
        vif["VIF"] = [
            variance_inflation_factor(X[cols].values, i) 
            for i in range(len(cols))
        ]
        
        max_vif = vif["VIF"].max()
        if max_vif > threshold:
            # Identify feature with highest VIF
            max_vif_feature = vif.loc[vif["VIF"].idxmax(), "feature"]
            if max_vif_feature == "const":
                # Don't remove the intercept. Break to avoid losing intercept.
                break
            # Remove the feature with the highest VIF
            cols.remove(max_vif_feature)
        else:
            break
    return X[cols], cols

def main(prediction=False, fights_to_predict=None):
    #####################################
    # Modified base_logistic.py
    #
    # This code can run in two modes:
    # 1. Training mode (prediction=False): 
    #    - Reads cumulative.csv and produces logistic_master_data.csv as before.
    #    - Uses previous fight data (the fight strictly before the current fight date) to compute differences.
    #
    # 2. Prediction mode (prediction=True):
    #    - In addition to the normal rows (those that exist in cumulative.csv),
    #      it also creates rows for the fights given in fights_to_predict (a list of dicts with keys: fighter, opponent, date).
    #    - For these new prediction fights, we do not have a future fight, but we create a row by taking:
    #      - The last known fight of the fighter and opponent from cumulative.csv (the most recent fight they had),
    #        and use that to compute differences similarly.
    #      - The elo_before scores for the predicted fight are taken from the last fight's elo_after of that fighter/opponent.
    #    - The winner for these prediction rows is set to 0 (unknown).
    #    - The output file in prediction mode is called predictions_data.csv instead of logistic_master_data.csv.
    #
    # In both modes, the logic for computing differences, encoding, and fitting the logistic model is the same.
    #
    # Required CSV: cumulative.csv
    #
    # Output files:
    # - If prediction=False: 
    #     - logistic_master_data.csv
    #     - model_data/base_logistic.txt
    # - If prediction=True:
    #     - predictions_data.csv
    #     - model_data/base_logistic.txt (re-written but same model, as logic is the same)
    #
    # The difference: In prediction mode, we append new rows for the fights_to_predict at the end of processing.
    #####################################

    os.makedirs("model_data", exist_ok=True)
    df = pd.read_csv("cumulative.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by=['fighter', 'date']).reset_index(drop=True)

    # Columns to exclude for difference calculation
    cols_to_exclude = [c for c in df.columns if "elo_after" in c or c == "time_in_fight"]
    exclude_cols = set([
        'fighter', 'date', 'opponent', 'winner', 'win_type', 'fighter_stance',
        'opponent_stance','matching_stance'
    ] + cols_to_exclude)

    numeric_cols = [
        c for c in df.columns 
        if c not in exclude_cols 
        and df[c].dtype in [np.float64, np.int64, np.int32, np.float32]
    ]

    # Determine eligibility (as original code)
    fighter_fight_counts = df['fighter'].value_counts()
    eligible_fighters = fighter_fight_counts[fighter_fight_counts >= 3].index
    opponent_fight_counts = df['opponent'].value_counts()
    eligible_opponents = opponent_fight_counts[opponent_fight_counts >= 3].index

    def get_previous_fight_stats_by_date(fighter_name, fight_date):
        prev_fights = df[(df['fighter'] == fighter_name) & (df['date'] < fight_date)]
        if len(prev_fights) == 0:
            return None
        return prev_fights.iloc[-1]

    def get_last_fight_stats(fighter_name):
        # Get the most recent fight for that fighter in the entire dataset
        f_sub = df[df['fighter'] == fighter_name]
        if f_sub.empty:
            return None
        return f_sub.iloc[-1]

    # Build model rows for existing fights in cumulative.csv
    model_rows = []
    for idx, row in df.iterrows():
        fighter_name = row['fighter']
        opp_name = row['opponent']
        fight_date = row['date']
        winner = row['winner']

        # Attempt to get previous stats (normal mode)
        prev_fighter_stats = get_previous_fight_stats_by_date(fighter_name, fight_date)
        prev_opp_stats = get_previous_fight_stats_by_date(opp_name, fight_date)

        if (
            fighter_name not in eligible_fighters 
            or opp_name not in eligible_fighters
            or prev_fighter_stats is None
            or prev_opp_stats is None
        ):
            # Mark NEF
            new_row = {
                'fighter': fighter_name,
                'date': fight_date,
                'opponent': opp_name,
                'winner': 1 if winner else 0,
                'base_logistic_score': 'nef'
            }
            model_rows.append(new_row)
            continue

        # Compute differences
        diff_data = {}
        for col in numeric_cols:
            f_val = prev_fighter_stats[col]
            o_val = prev_opp_stats[col]
            diff_data[col + "_difference"] = f_val - o_val

        # Use the current fight's fighter_elo_before and opponent_elo_before as given
        f_elo_before = row['fighter_elo_before']
        o_elo_before = row['opponent_elo_before']
        diff_data['fighter_elo_before'] = f_elo_before
        diff_data['opponent_elo_before'] = o_elo_before

        stance_combo = f"{row['fighter_stance']}_{row['opponent_stance']}"
        diff_data['stance_combo'] = stance_combo

        diff_data['winner'] = 1 if winner else 0
        diff_data['fighter'] = fighter_name
        diff_data['date'] = fight_date
        diff_data['opponent'] = opp_name

        model_rows.append(diff_data)

    # If prediction mode, we append new fights
    if prediction and fights_to_predict is not None:
        # fights_to_predict: list of dict with keys: fighter, opponent, date (datetime or string)
        for fight_info in fights_to_predict:
            f_name = fight_info['fighter']
            o_name = fight_info['opponent']
            f_date = pd.to_datetime(fight_info['date'])

            # Find last known fights for fighter and opponent
            f_last = get_last_fight_stats(f_name)
            o_last = get_last_fight_stats(o_name)

            if f_last is None or o_last is None:
                # No data to base differences on
                new_row = {
                    'fighter': f_name,
                    'date': f_date,
                    'opponent': o_name,
                    'winner': 0,  # unknown
                    'base_logistic_score': 'nef'
                }
                model_rows.append(new_row)
                continue

            # Compute differences from last known fight stats
            diff_data = {}
            for col in numeric_cols:
                f_val = f_last[col]
                o_val = o_last[col]
                # Mirror training-time features: compare each fighter's most recent
                # completed bout (no future data involved) against their opponent's.
                diff_data[col + "_difference"] = f_val - o_val

            # fighter_elo_before = fighter_elo_after from last fight
            # opponent_elo_before = opponent_elo_after from last fight
            f_fighter_elo_before = f_last['fighter_elo_after']
            o_fighter_elo_before = o_last['fighter_elo_after']
            diff_data['fighter_elo_before'] = f_fighter_elo_before
            diff_data['opponent_elo_before'] = o_fighter_elo_before

            f_stance = f_last['fighter_stance']
            o_stance = o_last['fighter_stance']
            stance_combo = f"{f_stance}_{o_stance}"

            diff_data['stance_combo'] = stance_combo
            diff_data['winner'] = 0  # unknown
            diff_data['fighter'] = f_name
            diff_data['date'] = f_date
            diff_data['opponent'] = o_name

            model_rows.append(diff_data)

    final_df = pd.DataFrame(model_rows)

    # Split into model_data (no NEF) and nef_data
    nef_mask = final_df['base_logistic_score'] == 'nef'
    model_data = final_df[~nef_mask].copy()
    nef_data = final_df[nef_mask].copy()

    # Drop rows missing difference columns
    diff_cols = [c for c in model_data.columns if c.endswith('_difference')]
    model_data = model_data.dropna(subset=diff_cols)

    # Encode stance
    if 'stance_combo' in model_data.columns:
        encoder = OneHotEncoder(drop='first', sparse_output=False)
        stance_matrix = encoder.fit_transform(model_data[['stance_combo']])
        stance_cols = encoder.get_feature_names_out(['stance_combo'])
        stance_df = pd.DataFrame(stance_matrix, columns=stance_cols, index=model_data.index)
        model_data = pd.concat([model_data.drop(columns=['stance_combo']), stance_df], axis=1)
    else:
        stance_cols = []

    feature_cols = [
        c for c in model_data.columns 
        if c.endswith("_difference") or c.startswith("stance_combo_")
           or c in ['fighter_elo_before', 'opponent_elo_before']
    ]

    X = model_data[feature_cols].copy()
    y = model_data['winner'].copy()

    X = X.apply(pd.to_numeric, errors='coerce')
    y = pd.to_numeric(y, errors='coerce')

    # Train / Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    y_train = y_train.astype(float)
    y_test = y_test.astype(float)

    # ---------------------------------------------------------
    # 1. Remove zero-variance columns in X_train
    # ---------------------------------------------------------
    zero_var_cols = [col for col in X_train.columns if X_train[col].nunique() <= 1]
    if zero_var_cols:
        X_train.drop(columns=zero_var_cols, inplace=True)
    # Make sure to remove the same columns in X_test
    X_test.drop(columns=[c for c in zero_var_cols if c in X_test.columns], inplace=True)

    # ---------------------------------------------------------
    # 2. Add a constant for VIF, remove high-VIF columns
    # ---------------------------------------------------------
    X_train_const = sm.add_constant(X_train).astype(float)
    X_train_reduced, final_cols = remove_multicollinearity(X_train_const, threshold=10.0)

    # ---------------------------------------------------------
    # 3. Fit the logistic model; if singular matrix occurs,
    #    fall back to a regularized fit to handle perfect sep.
    # ---------------------------------------------------------
    logit_model = sm.Logit(y_train, X_train_reduced)
    try:
        result = logit_model.fit(disp=False)
    except np.linalg.LinAlgError:
        # Fall back to a regularized fit
        print("Singular matrix detected; falling back to regularized fit...")
        result = logit_model.fit_regularized(method='l1', alpha=0.1, disp=False)

    # Apply the same columns (final_cols) to X_test
    # We need to add_constant first, then select final_cols
    X_test_const = sm.add_constant(X_test, has_constant='add').astype(float)
    # Some final_cols might not exist if they were dropped from X_test for zero variance
    # or because the data in the test set differs. Fill them with 0 if missing.
    missing_in_test = set(final_cols) - set(X_test_const.columns)
    for mc in missing_in_test:
        X_test_const[mc] = 0.0
    # Re-order columns to match final_cols
    X_test_reduced = X_test_const[final_cols]

    y_pred_prob = result.predict(X_test_reduced)
    if len(y_test.unique()) > 1:
        auc_score = roc_auc_score(y_test, y_pred_prob)
    else:
        auc_score = 0.5
    acc_score = accuracy_score(y_test, (y_pred_prob >= 0.5).astype(int))

    # Write summary to file
    with open("model_data/base_logistic.txt", "w") as f:
        f.write("Logistic Regression Model Summary\n\n")
        f.write(str(result.summary()) + "\n\n")
        f.write(f"AUC: {auc_score}\n")
        f.write(f"Accuracy: {acc_score}\n")

    # ---------------------------------------------------------
    # Predict on the full dataset using final columns
    # ---------------------------------------------------------
    if not model_data.empty:
        X_all_const = sm.add_constant(model_data[feature_cols], has_constant='add').astype(float)
        
        # Drop any zero-variance columns found in training
        for zc in zero_var_cols:
            if zc in X_all_const.columns:
                X_all_const.drop(columns=[zc], inplace=True)

        # Keep only the columns from final_cols
        existing_cols = [c for c in final_cols if c in X_all_const.columns]
        X_all_reduced = X_all_const.copy()
        missing_cols = set(final_cols) - set(X_all_reduced.columns)
        # Fill missing with 0
        for mc in missing_cols:
            X_all_reduced[mc] = 0.0
        
        # Re-order to final_cols
        X_all_reduced = X_all_reduced[final_cols]
        
        model_data['base_logistic_score'] = result.predict(X_all_reduced)
    else:
        model_data['base_logistic_score'] = np.nan

    combined_df = pd.concat([model_data, nef_data], ignore_index=True, sort=False)
    combined_df['date'] = pd.to_datetime(combined_df['date'])

    # Final output columns
    final_output_cols = ['fighter', 'date', 'opponent', 'winner', 'base_logistic_score']
    for c in final_output_cols:
        if c not in combined_df.columns:
            combined_df[c] = np.nan

    final_output = combined_df[final_output_cols].copy()
    final_output['date'] = final_output['date'].dt.strftime("%Y-%m-%d")

    # Output
    if prediction:
        final_output.to_csv("predictions_data.csv", index=False)
        print("Base Logistic Regression Prediction data generation complete. File: predictions_data.csv")
    else:
        final_output.to_csv("logistic_master_data_test.csv", index=False)
        print("Base Logistic Regression Model building and data generation complete. File: logistic_master_data_test.csv")

if __name__ == "__main__":
    main()  # By default runs in training mode with no predictions.
