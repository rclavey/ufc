import pandas as pd
import numpy as np
import os
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score, accuracy_score

def main(predictions=False, fights_to_predict=None):
    if predictions and fights_to_predict is None:
        return

    os.makedirs("model_data", exist_ok=True)

    cumulative_path = "cumulative.csv"
    df = pd.read_csv(cumulative_path)
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.sort_values(by=['fighter', 'date']).reset_index(drop=True)

    performance_metrics = [
        'knockdowns_per_sec', 'significant_strikes_landed_per_sec',
        'significant_strikes_attempted_per_sec', 'takedown_attempted_per_sec',
        'takedown_landed_per_sec', 'strike_landed_to_head_per_sec',
        'strike_landed_to_body_per_sec', 'strike_landed_to_leg_per_sec',
        'submission_attempt_per_sec', 'control_per_sec', 'knocked_down_per_sec',
        'opponent_significant_strikes_landed_per_sec', 'opponent_significant_strikes_attempted_per_sec',
        'opponent_takedown_attempted_per_sec', 'opponent_takedown_landed_per_sec',
        'opponent_strike_landed_to_head_per_sec', 'opponent_strike_landed_to_body_per_sec',
        'opponent_strike_landed_to_leg_per_sec', 'opponent_submission_attempt_per_sec',
        'opponent_control_per_sec'
    ]

    opponent_df = df.rename(columns={'fighter':'opponent_fighter','opponent':'opponent_of_opponent'})
    merged = pd.merge(
        df,
        opponent_df,
        left_on=['date','opponent'],
        right_on=['date','opponent_fighter'],
        suffixes=('', '_opp'),
        how='inner'
    )

    def add_moving_avg_diff_for_all_metrics(merged_df, n):
        merged_df = merged_df.sort_values(by=['fighter', 'date'])
        for m in performance_metrics:
            merged_df[f'{m}_n_back'] = merged_df.groupby('fighter')[m].shift(n)
        
        merged_df = merged_df.sort_values(by=['opponent_fighter', 'date'])
        for m in performance_metrics:
            merged_df[f'{m}_opp_n_back'] = merged_df.groupby('opponent_fighter')[m+'_opp'].shift(n)
        
        for m in performance_metrics:
            diff_col = f"moving_avg_{n}_{m}_diff"
            def compute_metric_diff(row):
                if pd.isna(row[m + '_n_back']) or pd.isna(row[m + '_opp_n_back']):
                    return "nef"
                fighter_diff = row[m] - row[m + '_n_back']
                opp_diff = row[m + '_opp'] - row[m + '_opp_n_back']
                return fighter_diff - opp_diff
            
            merged_df[diff_col] = merged_df.apply(compute_metric_diff, axis=1)
        
        drop_cols = [m+'_n_back' for m in performance_metrics] + [m+'_opp_n_back' for m in performance_metrics]
        merged_df.drop(columns=drop_cols, inplace=True)
        
        return merged_df

    lookbacks = [3,5,7,10]
    final_merged = merged.copy()
    for lb in lookbacks:
        final_merged = add_moving_avg_diff_for_all_metrics(final_merged, lb)

    diff_cols = [c for c in final_merged.columns if c.startswith('moving_avg_') and c.endswith('_diff')]

    scenarios = [
        ([3], "moving_avg_3"),
        ([3,5], "moving_avg_5"),
        ([3,5,7], "moving_avg_7"),
        ([3,5,7,10], "moving_avg_10")
    ]

    def get_scenario_columns(scenario):
        scenario_cols = []
        for lb in scenario:
            prefix = f"moving_avg_{lb}_"
            these_cols = [c for c in diff_cols if c.startswith(prefix)]
            scenario_cols.extend(these_cols)
        return scenario_cols

    def run_logit_and_save(original_df, scenario, max_lb_name):
        sub_df = original_df.copy()
        scenario_cols = get_scenario_columns(scenario)
        score_col = f"{max_lb_name}_score"
        
        original_values = {}
        for c in scenario_cols:
            original_values[c] = sub_df[c].copy()
            sub_df[c] = sub_df[c].replace("nef", np.nan)
            
        needed_cols = ['winner'] + scenario_cols
        calc_df = sub_df.dropna(subset=needed_cols)
        
        if calc_df.empty:
            for c in original_values:
                sub_df[c] = original_values[c]
            with open(os.path.join("model_data", f"{max_lb_name}.txt"), 'w') as f:
                f.write("Logistic Regression Model Summary\n\n")
                f.write("No data available after filtering. No model run.\n")
            return None, None, score_col

        y = calc_df['winner'].astype(float)
        X = calc_df[scenario_cols].astype(float)
        X = sm.add_constant(X, has_constant='add')

        try:
            model = sm.Logit(y, X).fit(disp=0)
        except:
            for c in original_values:
                sub_df[c] = original_values[c]
            with open(os.path.join("model_data", f"{max_lb_name}.txt"), 'w') as f:
                f.write("Logistic Regression Model Summary\n\n")
                f.write("Model could not be fit.\n")
            return None, None, score_col

        preds = model.predict(X)
        auc = roc_auc_score(y, preds)
        acc = accuracy_score(y, np.round(preds))

        with open(os.path.join("model_data", f"{max_lb_name}.txt"), 'w') as f:
            f.write("Logistic Regression Model Summary\n\n")
            f.write(str(model.summary())+"\n\n")
            f.write("AUC: "+str(auc)+"\n")
            f.write("Accuracy: "+str(acc)+"\n")

        merge_key = ['fighter','date','opponent']
        calc_key_df = calc_df[merge_key].copy()
        calc_key_df['score_pred'] = preds

        sub_df = pd.merge(sub_df, calc_key_df, on=merge_key, how='left')
        mask = sub_df['score_pred'].notna()
        sub_df.loc[mask, score_col] = sub_df.loc[mask, 'score_pred']
        sub_df.drop(columns=['score_pred'], inplace=True)

        for c in original_values:
            sub_df[c] = original_values[c]

        original_df.update(sub_df)
        return model, scenario_cols, score_col

    if predictions:
        # predictions=True
        pred_data = pd.read_csv("predictions_data.csv")
        pred_data['date'] = pd.to_datetime(pred_data['date'], errors='coerce')

        # Remove scenario score columns if they exist
        for _, max_lb_name in scenarios:
            score_col = f"{max_lb_name}_score"
            if score_col in pred_data.columns:
                pred_data.drop(columns=[score_col], inplace=True)

        merge_cols = ['fighter','date','opponent'] + diff_cols
        diff_df = final_merged[merge_cols].drop_duplicates(subset=['fighter','date','opponent'])
        diff_df['date'] = diff_df['date'].dt.strftime("%Y-%m-%d")
        pred_data['date'] = pred_data['date'].dt.strftime("%Y-%m-%d")

        pred_data_merged = pd.merge(pred_data, diff_df, on=['fighter','date','opponent'], how='left')

        for lb in lookbacks:
            score_col = f"moving_avg_{lb}_score"
            if score_col not in pred_data_merged.columns:
                pred_data_merged[score_col] = "nef"

        pred_data_merged['winner'] = pd.to_numeric(pred_data_merged['winner'], errors='coerce')

        df_key = set((r['fighter'], r['date'].strftime("%Y-%m-%d"), r['opponent']) for _,r in df.iterrows())
        pred_data_merged['is_predicted_fight'] = ~pred_data_merged.apply(lambda r: (r['fighter'], r['date'], r['opponent']) in df_key, axis=1)

        scenario_models = {}
        for scenario, max_lb_name in scenarios:
            model_info = run_logit_and_save(pred_data_merged[~pred_data_merged['is_predicted_fight']], scenario, max_lb_name)
            scenario_models[max_lb_name] = model_info

        # Compute scenario scores for predicted fights
        for scenario, max_lb_name in scenarios:
            model_info = scenario_models[max_lb_name]
            if model_info is None:
                continue
            model, scenario_cols, score_col = model_info
            if model is None:
                continue

            pred_fights_mask = pred_data_merged['is_predicted_fight'] & (pred_data_merged[scenario_cols].isna().any(axis=1))
            predicted_fights_to_compute = pred_data_merged[pred_fights_mask].copy()

            # We'll identify the four fighters from fights_to_predict:
            if fights_to_predict is not None:
                predict_fighters = set()
                for fi in fights_to_predict:
                    predict_fighters.add(fi['fighter'])
                    predict_fighters.add(fi['opponent'])

                for fighter_name in predict_fighters:
                    f_sub = df[df['fighter']==fighter_name]

            def get_last_n_fight_stats(fighter_name, n):
                f_sub = df[df['fighter'] == fighter_name]
                if len(f_sub) < n:
                    return None
                return f_sub.iloc[-n:]

            scenario_lb = []
            for lb in [3,5,7,10]:
                if any(c.startswith(f"moving_avg_{lb}_") for c in scenario_cols):
                    scenario_lb.append(lb)

            for idx, row in predicted_fights_to_compute.iterrows():
                f_name = row['fighter']
                o_name = row['opponent']
                f_sub = df[df['fighter']==f_name]
                o_sub = df[df['fighter']==o_name]


                all_good = True
                temp_values = {}
                if f_sub.empty or o_sub.empty:
                    all_good = False
                else:
                    f_current = f_sub.iloc[-1] if not f_sub.empty else None
                    o_current = o_sub.iloc[-1] if not o_sub.empty else None
                    if f_current is None or o_current is None:
                        all_good = False
                    else:
                        for lb in scenario_lb:
                            if len(f_sub) < lb+1 or len(o_sub) < lb+1:
                                all_good = False
                                break
                            f_n_back = f_sub.iloc[-(lb+1)]
                            o_n_back = o_sub.iloc[-(lb+1)]

                            for m in performance_metrics:
                                diff_col = f"moving_avg_{lb}_{m}_diff"
                                if diff_col in scenario_cols:
                                    if (pd.isna(f_current[m]) or pd.isna(f_n_back[m]) or pd.isna(o_current[m]) or pd.isna(o_n_back[m])):
                                        all_good = False
                                        break
                                    fighter_diff = f_current[m] - f_n_back[m]
                                    opp_diff = o_current[m] - o_n_back[m]
                                    temp_values[diff_col] = fighter_diff - opp_diff
                            if not all_good:
                                break

                if not all_good:
                    for c in scenario_cols:
                        pred_data_merged.at[idx, c] = 'nef'
                else:
                    for c in scenario_cols:
                        if c in temp_values:
                            pred_data_merged.at[idx, c] = temp_values[c]
                        elif pd.isna(pred_data_merged.at[idx, c]):
                            pred_data_merged.at[idx, c] = 'nef'

            sub_df = pred_data_merged.copy()
            original_values = {}
            for c in scenario_cols:
                original_values[c] = sub_df[c].copy()
                sub_df[c] = sub_df[c].replace("nef", np.nan)

            needed_cols = ['winner'] + scenario_cols
            calc_df = sub_df.dropna(subset=needed_cols)
            if not calc_df.empty:
                y = calc_df['winner'].astype(float)
                X = calc_df[scenario_cols].astype(float)
                X = sm.add_constant(X, has_constant='add')
                preds = model.predict(X)
                merge_key = ['fighter','date','opponent']
                calc_key_df = calc_df[merge_key].copy()
                calc_key_df['score_pred'] = preds

                sub_df = pd.merge(sub_df, calc_key_df, on=merge_key, how='left')
                mask = sub_df['score_pred'].notna()
                sub_df.loc[mask, score_col] = sub_df.loc[mask, 'score_pred']
                sub_df.drop(columns=['score_pred'], inplace=True)

            for c in original_values:
                sub_df[c] = original_values[c]

            pred_data_merged.update(sub_df)

        # Fill scenario scores with 'nef' if missing
        for lb in [3,5,7,10]:
            score_col = f"moving_avg_{lb}_score"
            pred_data_merged[score_col] = pred_data_merged[score_col].fillna('nef')

        keep_cols = ['fighter','date','opponent','winner','base_logistic_score','style_matchup_score',
                     'moving_avg_3_score','moving_avg_5_score','moving_avg_7_score','moving_avg_10_score']
        for c in keep_cols:
            if c not in pred_data_merged.columns:
                pred_data_merged[c] = np.nan
        pred_data_merged = pred_data_merged[keep_cols]

        pred_data_merged.to_csv("predictions_data.csv", index=False)
        print("Moving Average Scores calculated and sent to predictions_data.csv.")
    else:
        # predictions=False
        original_master_path = "logistic_master_data_test.csv"
        logistic_master_df = pd.read_csv(original_master_path)
        if logistic_master_df['date'].dtype == 'object':
            logistic_master_df['date'] = pd.to_datetime(logistic_master_df['date'], errors='coerce')
        logistic_master_df['winner'] = pd.to_numeric(logistic_master_df['winner'], errors='coerce')

        diff_cols = [c for c in final_merged.columns if c.startswith('moving_avg_') and c.endswith('_diff')]
        merge_cols = ['fighter','date','opponent'] + diff_cols
        diff_df = final_merged[merge_cols].drop_duplicates(subset=['fighter','date','opponent'])

        if diff_df['date'].dtype != logistic_master_df['date'].dtype:
            diff_df['date'] = pd.to_datetime(diff_df['date'])

        logistic_master_df = pd.merge(
            logistic_master_df,
            diff_df,
            on=['fighter','date','opponent'],
            how='left'
        )

        for lb in [3,5,7,10]:
            score_col = f"moving_avg_{lb}_score"
            if score_col not in logistic_master_df.columns:
                logistic_master_df[score_col] = "nef"

        scenarios = [
            ([3], "moving_avg_3"),
            ([3,5], "moving_avg_5"),
            ([3,5,7], "moving_avg_7"),
            ([3,5,7,10], "moving_avg_10")
        ]

        def run_logit_and_save_normal(original_df, scenario, max_lb_name):
            scenario_cols = get_scenario_columns(scenario)
            score_col = f"{max_lb_name}_score"

            sub_df = original_df.copy()
            original_values = {}
            for c in scenario_cols:
                original_values[c] = sub_df[c].copy()
                sub_df[c] = sub_df[c].replace("nef", np.nan)
            
            needed_cols = ['winner'] + scenario_cols
            calc_df = sub_df.dropna(subset=needed_cols)
            
            if calc_df.empty:
                for c in original_values:
                    sub_df[c] = original_values[c]
                with open(os.path.join("model_data", f"{max_lb_name}.txt"), 'w') as f:
                    f.write("Logistic Regression Model Summary\n\n")
                    f.write("No data available after filtering. No model run.\n")
                original_df.update(sub_df)
                return

            y = calc_df['winner'].astype(float)
            X = calc_df[scenario_cols].astype(float)
            X = sm.add_constant(X, has_constant='add')

            try:
                model = sm.Logit(y, X).fit(disp=0)
            except:
                for c in original_values:
                    sub_df[c] = original_values[c]
                with open(os.path.join("model_data", f"{max_lb_name}.txt"), 'w') as f:
                    f.write("Logistic Regression Model Summary\n\n")
                    f.write("Model could not be fit.\n")
                original_df.update(sub_df)
                return

            preds = model.predict(X)
            auc = roc_auc_score(y, preds)
            acc = accuracy_score(y, np.round(preds))

            with open(os.path.join("model_data", f"{max_lb_name}.txt"), 'w') as f:
                f.write("Logistic Regression Model Summary\n\n")
                f.write(str(model.summary())+"\n\n")
                f.write("AUC: "+str(auc)+"\n")
                f.write("Accuracy: "+str(acc)+"\n")

            merge_key = ['fighter','date','opponent']
            calc_key_df = calc_df[merge_key].copy()
            calc_key_df['score_pred'] = preds

            sub_df = pd.merge(sub_df, calc_key_df, on=merge_key, how='left')
            mask = sub_df['score_pred'].notna()
            sub_df.loc[mask, score_col] = sub_df.loc[mask, 'score_pred']
            sub_df.drop(columns=['score_pred'], inplace=True)

            for c in original_values:
                sub_df[c] = original_values[c]

            original_df.update(sub_df)

        for scenario, max_lb_name in scenarios:
            run_logit_and_save_normal(logistic_master_df, scenario, max_lb_name)

        keep_cols = ['fighter','date','opponent','winner','base_logistic_score','style_matchup_score',
                     'moving_avg_3_score','moving_avg_5_score','moving_avg_7_score','moving_avg_10_score']
        for c in keep_cols:
            if c not in logistic_master_df.columns:
                logistic_master_df[c] = np.nan
        logistic_master_df = logistic_master_df[keep_cols]

        logistic_master_df['date'] = logistic_master_df['date'].dt.strftime("%Y-%m-%d")
        logistic_master_df.to_csv("logistic_master_data_test.csv", index=False)
        print("Moving Average Scores calculated and sent to logistic_master_data_test.csv.")

if __name__ == "__main__":
    main()