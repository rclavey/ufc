import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, accuracy_score
import statsmodels.api as sm
from sklearn.model_selection import train_test_split

def main(predictions=False, fights_to_predict=None):
    # If predictions=True but no fights_to_predict, do nothing
    if predictions and fights_to_predict is None:
        return

    os.makedirs("model_data", exist_ok=True)

    df = pd.read_csv("cumulative_style.csv")
    if 'winner' in df.columns:
        if df['winner'].dtype == bool:
            df['winner'] = df['winner'].astype(int)
        else:
            df['winner'] = pd.to_numeric(df['winner'], errors='coerce').fillna(0).astype(int)
    else:
        df['winner'] = 0

    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.sort_values(by=['fighter','date']).reset_index(drop=True)

    df = df.dropna(subset=['winner'])

    df['style_interaction'] = df['style'] + "_" + df['opponent_style']

    encoder = OneHotEncoder(drop='first', sparse_output=False)
    style_matrix = encoder.fit_transform(df[['style_interaction']])
    style_cols = encoder.get_feature_names_out(['style_interaction'])
    style_df = pd.DataFrame(style_matrix, columns=style_cols, index=df.index)

    X = style_df.copy()
    y = df['winner'].copy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    X_train_sm = sm.add_constant(X_train)
    logit_model = sm.Logit(y_train, X_train_sm)
    result = logit_model.fit(disp=False)

    X_test_sm = sm.add_constant(X_test, has_constant='add')
    y_pred_prob = result.predict(X_test_sm)
    auc_score = roc_auc_score(y_test, y_pred_prob) if len(y_test.unique())>1 else 0.5
    acc_score = accuracy_score(y_test, (y_pred_prob>=0.5).astype(int))

    with open("model_data/style_matchup_logistic.txt", "w") as f:
        f.write("Style Matchup Logistic Regression Model Summary\n\n")
        f.write(str(result.summary())+"\n\n")
        f.write(f"AUC: {auc_score}\n")
        f.write(f"Accuracy: {acc_score}\n")

    X_all_sm = sm.add_constant(X, has_constant='add')
    df['style_matchup_score'] = result.predict(X_all_sm)

    # Determine each fighter's earliest known style
    fighter_styles = {}
    for idx, row in df.iterrows():
        f = row['fighter']
        s = row['style']
        if f not in fighter_styles and pd.notna(s):
            fighter_styles[f] = s

    # Also consider opponent style if missing
    for idx, row in df.iterrows():
        o = row['opponent']
        s = row['opponent_style']
        if o not in fighter_styles and pd.notna(s):
            fighter_styles[o] = s

    if predictions:
        # Predictions mode:
        # Load predictions_data.csv (produced by base_logistic.py) which contains original+predicted fights and base_logistic_score
        pred_data = pd.read_csv("predictions_data.csv")

        # Drop existing style_matchup_score if any
        if 'style_matchup_score' in pred_data.columns:
            pred_data.drop(columns=['style_matchup_score'], inplace=True)

        # Now, for each row in pred_data:
        # If it's an original fight present in df (cumulative_style), we can merge style_matchup_score from df.
        # If it's a predicted fight not found in df, we compute style_matchup_score from fighter_styles.

        # Convert date in pred_data to datetime for merging
        pred_data['date'] = pd.to_datetime(pred_data['date'], errors='coerce')

        # Prepare a df_merge from df for original fights
        df_merge = df[['fighter','date','opponent','style_matchup_score']].copy()

        # Merge style_matchup_score for original fights
        merged = pd.merge(pred_data, df_merge, on=['fighter','date','opponent'], how='left')

        # For rows still without style_matchup_score (NaN), these are predicted fights
        # Compute style_matchup_score for them using earliest known styles if possible
        mask = merged['style_matchup_score'].isna()
        predicted_fights_rows = merged[mask].copy()
        for idx, row in predicted_fights_rows.iterrows():
            f_name = row['fighter']
            o_name = row['opponent']
            f_date = row['date']

            f_style = fighter_styles.get(f_name, None)
            o_style = fighter_styles.get(o_name, None)

            if f_style is None or o_style is None:
                # style_matchup_score='nef'
                merged.at[idx, 'style_matchup_score'] = 'nef'
            else:
                # Compute style_matchup_score from predicted style_interaction
                style_interaction_pred = f_style + "_" + o_style
                single_val = pd.DataFrame([[style_interaction_pred]], columns=['style_interaction'])
                single_enc = encoder.transform(single_val).astype(float)
                single_enc_df = pd.DataFrame(single_enc, columns=style_cols)
                X_pred_sm = sm.add_constant(single_enc_df, has_constant='add')
                style_matchup_pred = result.predict(X_pred_sm)[0]
                merged.at[idx, 'style_matchup_score'] = style_matchup_pred

        # Fill any remaining NaN with 'nef'
        merged['style_matchup_score'] = merged['style_matchup_score'].fillna('nef')

        # Convert date back to string
        merged['date'] = merged['date'].dt.strftime("%Y-%m-%d")

        # Save updated predictions_data.csv
        merged.to_csv("predictions_data.csv", index=False)
        print("Style Matchup Score generated and added to predictions_data.csv.")
    else:
        # Normal mode: just merge onto logistic_master_data_test.csv as originally
        master_file = "logistic_master_data_test.csv"
        master_data = pd.read_csv(master_file)
        df_merge = df[['fighter','date','opponent','style_matchup_score']].copy()
        df_merge['date'] = df_merge['date'].dt.strftime("%Y-%m-%d")
        master_data['date'] = pd.to_datetime(master_data['date'], errors='coerce').dt.strftime("%Y-%m-%d")

        if 'style_matchup_score' in master_data.columns:
            master_data.drop(columns=['style_matchup_score'], inplace=True)

        merged = pd.merge(master_data, df_merge, on=['fighter','date','opponent'], how='left')
        if 'style_matchup_score' not in merged.columns:
            merged['style_matchup_score'] = 'nef'
        else:
            merged['style_matchup_score'] = merged['style_matchup_score'].fillna('nef')

        merged.to_csv("logistic_master_data_test.csv", index=False)
        print("Style Matchup Score generated and added to logistic_master_data_test.csv.")



if __name__ == "__main__":
    main()