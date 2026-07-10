import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
import joblib

def main(predictions=False, fights_to_predict=None, hidden_layer_sizes=(639,12,11,1), activation='identity'):
    """
    Mirrors gradient_boosting.py's behavior:
      1) Always train the MLP model & write a .txt summary.
      2) If predictions=True, update predictions_data.csv;
         else, update logistic_master_data_test.csv.
    """
    # If gradient_boosting sees (predictions=True, fights_to_predict=None) it returns,
    # so we keep the same check here:
    if predictions and fights_to_predict is None:
        return

    os.makedirs("model_data", exist_ok=True)

    # Load cumulative data
    cumulative_path = "cumulative.csv"
    df = pd.read_csv(cumulative_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by=['fighter', 'date']).reset_index(drop=True)

    # Identify numeric columns
    cols_to_exclude = [c for c in df.columns if "elo_after" in c or c == "time_in_fight"]
    exclude_cols = set(['fighter','date','opponent','winner','win_type',
                        'fighter_stance','opponent_stance','matching_stance'] + cols_to_exclude)
    numeric_cols = [
        c for c in df.columns
        if c not in exclude_cols and df[c].dtype in [np.float64, np.float32, np.int64, np.int32]
    ]

    # Determine eligibility
    fighter_fight_counts = df['fighter'].value_counts()
    eligible_fighters = fighter_fight_counts[fighter_fight_counts >= 3].index
    opponent_fight_counts = df['opponent'].value_counts()
    eligible_opponents = opponent_fight_counts[opponent_fight_counts >= 3].index

    def get_previous_fight_stats(fighter_name, fight_date):
        prev_fights = df[(df['fighter'] == fighter_name) & (df['date'] < fight_date)]
        if len(prev_fights) == 0:
            return None
        return prev_fights.iloc[-1]

    def get_last_fight_stats(fighter_name):
        f_sub = df[df['fighter'] == fighter_name]
        if f_sub.empty:
            return None
        return f_sub.iloc[-1]

    # ---------------------------
    # Build training data
    # ---------------------------
    model_rows = []
    for idx, row in df.iterrows():
        fighter_name = row['fighter']
        opp_name = row['opponent']
        fight_date = row['date']
        winner = row['winner']

        # Check eligibility
        if (fighter_name not in eligible_fighters) or (opp_name not in eligible_fighters):
            model_rows.append({
                'fighter': fighter_name, 'date': fight_date,
                'opponent': opp_name, 'winner': winner,
                'base_logistic_score': 'nef'
            })
            continue

        prev_f_stats = get_previous_fight_stats(fighter_name, fight_date)
        prev_o_stats = get_previous_fight_stats(opp_name, fight_date)
        if prev_f_stats is None or prev_o_stats is None:
            model_rows.append({
                'fighter': fighter_name, 'date': fight_date,
                'opponent': opp_name, 'winner': winner,
                'base_logistic_score': 'nef'
            })
            continue

        diff_data = {}
        for col in numeric_cols:
            diff_data[col+"_difference"] = prev_f_stats[col] - prev_o_stats[col]

        # Check for fighter_elo_before, opponent_elo_before
        if 'fighter_elo_before' not in row or 'opponent_elo_before' not in row:
            diff_data = None
        else:
            diff_data['fighter_elo_before'] = row['fighter_elo_before']
            diff_data['opponent_elo_before'] = row['opponent_elo_before']
            st_combo = f"{row['fighter_stance']}_{row['opponent_stance']}"
            diff_data['stance_combo'] = st_combo
            diff_data['winner'] = 1 if winner else 0
            diff_data['fighter'] = fighter_name
            diff_data['date'] = fight_date
            diff_data['opponent'] = opp_name

        if diff_data is None:
            model_rows.append({
                'fighter': fighter_name, 'date': fight_date,
                'opponent': opp_name, 'winner': winner,
                'base_logistic_score': 'nef'
            })
        else:
            model_rows.append(diff_data)

    final_df = pd.DataFrame(model_rows)
    nef_mask = final_df['base_logistic_score'] == 'nef'
    model_data = final_df[~nef_mask].copy()

    # Must have difference columns
    diff_cols = [c for c in model_data.columns if c.endswith('_difference')]
    model_data = model_data.dropna(subset=diff_cols)

    # Encode stance
    model_data['stance_combo'] = model_data['stance_combo'].fillna('Missing_Stance')
    encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
    stance_matrix = encoder.fit_transform(model_data[['stance_combo']])
    stance_cols = encoder.get_feature_names_out(['stance_combo'])
    stance_df = pd.DataFrame(stance_matrix, columns=stance_cols, index=model_data.index)
    model_data = pd.concat([model_data.drop(columns=['stance_combo']), stance_df], axis=1)

    feature_cols = [
        c for c in model_data.columns
        if c.endswith("_difference") or c.startswith("stance_combo_")
        or c in ['fighter_elo_before', 'opponent_elo_before']
    ]

    X = model_data[feature_cols].copy()
    y = model_data['winner'].copy()
    X = X.apply(pd.to_numeric, errors='coerce')
    y = pd.to_numeric(y, errors='coerce')

    # ---------------------------
    # Train MLP (unconditional)
    # ---------------------------
    model_path = "models/multi_layer_perceptron_model_test.pkl"
    txt_path = "model_data/multi_layer_perceptron_test.txt"

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation, solver='adam',
        max_iter=10_000, random_state=42
    )
    mlp.fit(X_train.values, y_train.values)

    y_pred_prob = mlp.predict_proba(X_test.values)[:, 1]
    auc_score = roc_auc_score(y_test, y_pred_prob)
    acc_score = accuracy_score(y_test, (y_pred_prob >= 0.5).astype(int))

    # Write out a summary file (mirror gradient_boosting's .txt logging)
    os.makedirs("models", exist_ok=True)
    with open(txt_path, "w") as f:
        f.write("Multi-Layer Perceptron Model Summary\n\n")
        f.write(f"AUC: {auc_score}\n")
        f.write(f"Accuracy: {acc_score}\n\n")
        f.write("Note: MLP does not provide direct feature importances.\n")

    joblib.dump((mlp, encoder, feature_cols, stance_cols), model_path)

    # ---------------------------
    # Inference logic
    # ---------------------------
    def get_previous_fight_stats_for_inference(fighter_name, fight_date):
        prev_fights = df[(df['fighter'] == fighter_name) & (df['date'] < fight_date)]
        if len(prev_fights) == 0:
            return None
        return prev_fights.iloc[-1]

    def compute_differences_for_original_fight(fighter_name, opp_name, fight_date):
        if (fighter_name not in eligible_fighters) or (opp_name not in eligible_fighters):
            return None
        prev_f_stats = get_previous_fight_stats_for_inference(fighter_name, fight_date)
        prev_o_stats = get_previous_fight_stats_for_inference(opp_name, fight_date)
        if prev_f_stats is None or prev_o_stats is None:
            return None
        diff_vals = {}
        for col in numeric_cols:
            diff_vals[col+"_difference"] = prev_f_stats[col] - prev_o_stats[col]
        return diff_vals

    def compute_differences_for_predicted_fight(f_name, o_name):
        """Mirror training features using the most recent completed fight.

        Training rows compare each fighter's latest *prior* bout to their
        opponent's latest *prior* bout. For a future matchup we use the last
        recorded fight (the most recent historical data) for both athletes. That
        keeps the features current while ensuring no future information leaks in
        because the upcoming fight itself obviously has no stats yet."""
        f_last = get_last_fight_stats(f_name)
        o_last = get_last_fight_stats(o_name)
        if f_last is None or o_last is None:
            return None

        diff_values = {}
        for col in numeric_cols:
            # Use the latest completed bout for both fighters, matching training-time logic.
            diff_values[col+"_difference"] = f_last[col] - o_last[col]

        st_combo = f"{f_last['fighter_stance']}_{o_last['opponent_stance']}"
        diff_values['stance_combo'] = st_combo
        diff_values['fighter_elo_before'] = f_last['fighter_elo_after']
        diff_values['opponent_elo_before'] = o_last['fighter_elo_after']
        return diff_values

    def encode_and_predict(diff_values):
        if diff_values is None:
            return 'nef'
        for k,v in diff_values.items():
            if k.endswith('_difference') and pd.isna(v):
                return 'nef'
        if 'fighter_elo_before' not in diff_values or pd.isna(diff_values['fighter_elo_before']):
            return 'nef'
        if 'opponent_elo_before' not in diff_values or pd.isna(diff_values['opponent_elo_before']):
            return 'nef'
        if 'stance_combo' not in diff_values or pd.isna(diff_values['stance_combo']):
            diff_values['stance_combo'] = 'Missing_Stance'

        row_df = pd.DataFrame([diff_values])
        cat = encoder.transform(row_df[['stance_combo']])
        cat_df = pd.DataFrame(
            cat, columns=encoder.get_feature_names_out(['stance_combo'])
        )
        row_df = pd.concat([row_df.drop(columns=['stance_combo']), cat_df], axis=1)

        for c in feature_cols:
            if c not in row_df.columns:
                row_df[c] = np.nan
        if row_df[feature_cols].isna().any().any():
            return 'nef'

        X_val = row_df[feature_cols].astype(float).values
        pred_prob = mlp.predict_proba(X_val)[:,1][0]
        return pred_prob

    # If predictions=True => update predictions_data.csv
    # else => update logistic_master_data_test.csv
    if predictions:
        pred_data = pd.read_csv("predictions_data.csv")
        pred_data['date'] = pd.to_datetime(pred_data['date'], errors='coerce')

        if 'multi_layer_perceptron_score' in pred_data.columns:
            pred_data.drop(columns=['multi_layer_perceptron_score'], inplace=True)
        pred_data['multi_layer_perceptron_score'] = 'nef'

        df_key = set(
            (r['fighter'], r['date'].strftime("%Y-%m-%d"), r['opponent'])
            for _,r in df.iterrows()
        )
        pred_data['date_str'] = pred_data['date'].dt.strftime("%Y-%m-%d")
        pred_data['is_predicted_fight'] = ~pred_data.apply(
            lambda r: (r['fighter'], r['date_str'], r['opponent']) in df_key, axis=1
        )

        for idx, row in pred_data.iterrows():
            f_name = row['fighter']
            o_name = row['opponent']
            fight_date = row['date']
            if pd.isna(fight_date):
                continue

            if row['is_predicted_fight']:
                diff_values = compute_differences_for_predicted_fight(f_name, o_name)
            else:
                diff_values = compute_differences_for_original_fight(f_name, o_name, fight_date)
                if diff_values is not None:
                    if 'fighter_elo_before' in pred_data.columns and 'opponent_elo_before' in pred_data.columns:
                        if pd.isna(row['fighter_elo_before']) or pd.isna(row['opponent_elo_before']):
                            diff_values = None
                        else:
                            diff_values['fighter_elo_before'] = row['fighter_elo_before']
                            diff_values['opponent_elo_before'] = row['opponent_elo_before']
                    else:
                        diff_values = None
                    if diff_values is not None:
                        if 'fighter_stance' in pred_data.columns and 'opponent_stance' in pred_data.columns:
                            st_combo = f"{row['fighter_stance']}_{row['opponent_stance']}"
                            diff_values['stance_combo'] = st_combo
                        else:
                            diff_values['stance_combo'] = 'Missing_Stance'

            mlp_score = encode_and_predict(diff_values) if diff_values is not None else 'nef'
            pred_data.at[idx, 'multi_layer_perceptron_score'] = mlp_score

        pred_data['multi_layer_perceptron_score'] = pred_data['multi_layer_perceptron_score'].fillna('nef')
        pred_data['date'] = pred_data['date'].dt.strftime("%Y-%m-%d")

        final_cols = [
            'fighter','date','opponent','winner','base_logistic_score','style_matchup_score',
            'moving_avg_3_score','moving_avg_5_score','moving_avg_7_score','moving_avg_10_score',
            'gradient_boost_score','multi_layer_perceptron_score'
        ]
        for c in final_cols:
            if c not in pred_data.columns:
                pred_data[c] = np.nan
        pred_data = pred_data[final_cols]

        pred_data.to_csv("predictions_data.csv", index=False)
        print("Updated predictions_data.csv with multi_layer_perceptron_score.")
    else:
        logistic_master_path = "logistic_master_data_test.csv"
        logistic_master_df = pd.read_csv(logistic_master_path)
        if logistic_master_df['date'].dtype == 'object':
            logistic_master_df['date'] = pd.to_datetime(logistic_master_df['date'])

        # Merge with df
        inference_df = pd.merge(
            logistic_master_df, df, on=['fighter','date','opponent'],
            how='left', suffixes=('', '_cumulative')
        )

        def compute_differences_inference(row):
            fighter_name = row['fighter']
            opp_name = row['opponent']
            fight_date = row['date']

            if (fighter_name not in eligible_fighters) or (opp_name not in eligible_opponents):
                return row

            prev_f_stats = get_previous_fight_stats(fighter_name, fight_date)
            prev_o_stats = get_previous_fight_stats(opp_name, fight_date)
            if prev_f_stats is None or prev_o_stats is None:
                return row

            for col in numeric_cols:
                row[col + "_difference"] = prev_f_stats[col] - prev_o_stats[col]

            if 'fighter_stance' in row and 'opponent_stance' in row:
                st_combo = f"{row['fighter_stance']}_{row['opponent_stance']}"
            else:
                st_combo = 'Missing_Stance'
            row['stance_combo'] = st_combo
            return row

        inference_df = inference_df.apply(compute_differences_inference, axis=1)

        def encode_and_predict_row(row):
            diff_values = {}
            for col in numeric_cols:
                dcol = col+"_difference"
                if dcol in row and pd.notna(row[dcol]):
                    diff_values[dcol] = row[dcol]
                else:
                    diff_values[dcol] = np.nan

            if 'fighter_elo_before' not in row or pd.isna(row['fighter_elo_before']):
                return 'nef'
            if 'opponent_elo_before' not in row or pd.isna(row['opponent_elo_before']):
                return 'nef'
            diff_values['fighter_elo_before'] = row['fighter_elo_before']
            diff_values['opponent_elo_before'] = row['opponent_elo_before']

            if 'stance_combo' in row and pd.notna(row['stance_combo']):
                diff_values['stance_combo'] = row['stance_combo']
            else:
                diff_values['stance_combo'] = 'Missing_Stance'

            for k,v in diff_values.items():
                if k.endswith("_difference") and pd.isna(v):
                    return 'nef'

            rdf = pd.DataFrame([diff_values])
            rdf['stance_combo'] = rdf['stance_combo'].fillna('Missing_Stance')
            cat = encoder.transform(rdf[['stance_combo']])
            cat_df = pd.DataFrame(cat, columns=encoder.get_feature_names_out(['stance_combo']))
            rdf = pd.concat([rdf.drop(columns=['stance_combo']), cat_df], axis=1)

            for c in feature_cols:
                if c not in rdf.columns:
                    rdf[c] = np.nan
            if rdf[feature_cols].isna().any().any():
                return 'nef'

            X_val = rdf[feature_cols].astype(float).values
            pred_prob = mlp.predict_proba(X_val)[:,1][0]
            return pred_prob

        if 'multi_layer_perceptron_score' in inference_df.columns:
            inference_df.drop(columns=['multi_layer_perceptron_score'], inplace=True)

        inference_df['multi_layer_perceptron_score'] = inference_df.apply(encode_and_predict_row, axis=1)
        inference_df['date'] = inference_df['date'].dt.strftime("%Y-%m-%d")

        final_cols = [
            'fighter','date','opponent','winner','base_logistic_score','style_matchup_score',
            'moving_avg_3_score','moving_avg_5_score','moving_avg_7_score','moving_avg_10_score',
            'gradient_boost_score','multi_layer_perceptron_score'
        ]
        for c in final_cols:
            if c not in inference_df.columns:
                inference_df[c] = np.nan
        inference_df = inference_df[final_cols]

        inference_df.to_csv(logistic_master_path, index=False)
        print("multi_layer_perceptron_score added successfully, results saved to logistic_master_data_test.csv.")

    # No explicit return, just like gradient_boosting
    # (If you want, you can return auc_score, acc_score, but gradient_boosting doesn't.)
    # Done!


if __name__ == "__main__":
    main()
