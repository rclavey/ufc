# gradient_master.py

import pandas as pd
import numpy as np
import os
import pickle
import matplotlib.pyplot as plt

from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    roc_curve
)
from sklearn.ensemble import GradientBoostingClassifier


def main(
    n_estimators=100, 
    learning_rate=0.1, 
    max_depth=3, 
    finetuning=False
):
    """
    Builds gradient boosting models for UFC fights data across four scenarios (3to5, 5to7, 7to10, over10),
    then aggregates them into a master model. The script references 'master_data.csv' in the local 
    directory. Importantly, we do a SINGLE train/test split on the entire dataset first, then we train 
    each scenario model on the scenario-relevant subset of the TRAINING set and evaluate on the 
    scenario-relevant subset of the TEST set.

    The master model is then evaluated on both the test set subset (master test) and 
    the entire dataset (master full) for final results.

    When finetuning=True, we additionally return 'distribution_test' and 'distribution_full' 
    in the output dictionary. Each is a list of bins, e.g.:
      [
        { "low": 0.0, "high": 0.1, "count": 42, "wins": 12, "win_rate": 0.2857 },
        ...
        { "std_of_probs": 0.176  }  # appended at the end with stdev
      ]
    so that your finetuning script can incorporate distribution-based scoring.

    We also return 'models' (scenario_models) when finetuning=True, so external scripts can call
    each scenario's .predict_proba() for aggregator logic.
    """

    # ------------------------------------------------
    # 1) INITIAL SETUP
    # ------------------------------------------------
    data_file = "master_data.csv"
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Data file '{data_file}' not found in the current directory.")

    os.makedirs("model_data", exist_ok=True)

    # Load data
    df = pd.read_csv(data_file)

    # Convert 'date' to datetime if it exists and is a string
    if 'date' in df.columns and df['date'].dtype == 'object':
        df['date'] = pd.to_datetime(df['date'], errors='coerce')

    # Convert winner from bool or object into int if necessary
    if 'winner' in df.columns:
        if df['winner'].dtype == bool:
            df['winner'] = df['winner'].astype(int)
        elif df['winner'].dtype == object:
            df['winner'] = df['winner'].map({True: 1, False: 0})
    else:
        raise ValueError("No 'winner' column found in the data.")

    # Replace 'nef' with NaN
    df.replace('nef', np.nan, inplace=True)

    # Keep an original copy (for scenario-based usage/plots)
    original_df = df.copy()

    # ------------------------------------------------
    # 2) SINGLE TRAIN/TEST SPLIT (on entire data)
    # ------------------------------------------------
    # We only keep rows that have at least one valid moving_avg_X_score. 
    # If a row has all NaN for moving_avg_3_score, 5_score, 7_score, 10_score,
    # we discard it (no scenario can be applied).
    df['valid_moving_avgs'] = df[['moving_avg_3_score',
                                  'moving_avg_5_score',
                                  'moving_avg_7_score',
                                  'moving_avg_10_score']].isna().all(axis=1)
    df = df[~df['valid_moving_avgs']]
    df.drop(columns=['valid_moving_avgs'], inplace=True)

    # Drop any row missing 'winner'
    df = df.dropna(subset=['winner'])
    if df.empty:
        raise ValueError("All rows are invalid (no scenario possible).")

    # Split the entire dataset: 70% train, 30% test
    df_train, df_test = train_test_split(df, test_size=0.3, random_state=42)
    df_train = df_train.copy().reset_index(drop=True)
    df_test = df_test.copy().reset_index(drop=True)

    # ------------------------------------------------
    # 3) FUNCTIONS TO TRAIN AND EVALUATE
    # ------------------------------------------------
    def train_scenario_model(scenario_df_train, scenario_name):
        """
        Train a GradientBoosting model on the scenario-specific training subset.
        Returns (model, cols_used, metrics).
        If <2 rows, returns (None, None, None).
        """
        if scenario_df_train.empty or scenario_df_train.shape[0] < 2:
            print(f"[{scenario_name}] Not enough data to train (<2).")
            return None, None, None

        y_train = scenario_df_train['winner']
        X_train = scenario_df_train.drop(
            columns=['fighter','date','opponent','winner'], 
            errors='ignore'
        )
        if X_train.empty:
            print(f"[{scenario_name}] No features to train on.")
            return None, None, None

        X_train = X_train.astype(float)
        if X_train.shape[0] < 2:
            print(f"[{scenario_name}] Less than 2 rows after dropping.")
            return None, None, None

        model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42
        )
        model.fit(X_train, y_train)

        # Evaluate on training
        y_pred_prob_train = model.predict_proba(X_train)[:,1]
        if len(y_train.unique()) > 1:
            auc_train = roc_auc_score(y_train, y_pred_prob_train)
        else:
            auc_train = 0.5
        acc_train = accuracy_score(y_train, (y_pred_prob_train >= 0.5).astype(int))

        # Feature importances
        importances = model.feature_importances_
        feat_imp_str = ""
        for col_name, imp_val in zip(X_train.columns, importances):
            feat_imp_str += f"{col_name}: {imp_val:.5f}\n"

        metrics = {
            "auc_full_train": auc_train,
            "acc_full_train": acc_train,
            "feature_importances": feat_imp_str
        }
        return model, X_train.columns.tolist(), metrics

    def evaluate_scenario_model(model, cols_used, scenario_df_test, scenario_name):
        """
        Evaluate the scenario model on scenario_df_test. Return dict with 'auc_test', 'acc_test', 'test_size'.
        If invalid or no data, return None.
        """
        if model is None or scenario_df_test is None or scenario_df_test.empty:
            return None

        y_test = scenario_df_test['winner']
        X_test = scenario_df_test.drop(
            columns=['fighter','date','opponent','winner'], 
            errors='ignore'
        )
        if X_test.empty:
            return None

        X_test = X_test.astype(float)
        if X_test.shape[0] < 1:
            return None

        y_pred_prob_test = model.predict_proba(X_test)[:,1]
        if len(y_test.unique()) > 1:
            auc_test = roc_auc_score(y_test, y_pred_prob_test)
        else:
            auc_test = 0.5
        acc_test = accuracy_score(y_test, (y_pred_prob_test >= 0.5).astype(int))

        return {
            "auc_test": auc_test,
            "acc_test": acc_test,
            "test_size": len(X_test)
        }

    # ------------------------------------------------
    # 4) SCENARIO LOGIC
    # ------------------------------------------------
    def filter_scenario_rows(dataframe, scenario_name):
        """
        For each scenario, keep only rows that have the relevant moving_avg_X_score, 
        dropping the columns for deeper scenarios.
        """
        scenario_df = dataframe.copy()

        if scenario_name == '3to5':
            scenario_df = scenario_df[scenario_df['moving_avg_3_score'].notna()]
            for c in ['moving_avg_5_score','moving_avg_7_score','moving_avg_10_score']:
                if c in scenario_df.columns:
                    scenario_df.drop(columns=[c], inplace=True)

        elif scenario_name == '5to7':
            scenario_df = scenario_df[scenario_df['moving_avg_5_score'].notna()]
            for c in ['moving_avg_7_score','moving_avg_10_score']:
                if c in scenario_df.columns:
                    scenario_df.drop(columns=[c], inplace=True)

        elif scenario_name == '7to10':
            scenario_df = scenario_df[scenario_df['moving_avg_7_score'].notna()]
            if 'moving_avg_10_score' in scenario_df.columns:
                scenario_df.drop(columns=['moving_avg_10_score'], inplace=True)

        elif scenario_name == 'over10':
            scenario_df = scenario_df[scenario_df['moving_avg_10_score'].notna()]

        else:
            return None

        return scenario_df

    scenario_models = {}
    scenario_train_metrics = {}
    scenario_test_metrics = {}

    for scenario_name in ['3to5','5to7','7to10','over10']:
        scenario_df_train = filter_scenario_rows(df_train, scenario_name)
        model, cols_used, train_metrics = train_scenario_model(scenario_df_train, scenario_name)
        scenario_models[scenario_name] = (model, cols_used)

        if model is None:
            scenario_train_metrics[scenario_name] = None
            scenario_test_metrics[scenario_name] = None
            continue

        # Evaluate on test
        scenario_df_test = filter_scenario_rows(df_test, scenario_name)
        test_eval = evaluate_scenario_model(model, cols_used, scenario_df_test, scenario_name)

        scenario_train_metrics[scenario_name] = train_metrics
        scenario_test_metrics[scenario_name] = test_eval

    # ------------------------------------------------
    # 5) SCENARIO OUTPUTS (if finetuning=False)
    # ------------------------------------------------
    def save_scenario_results(scenario_name, model, cols, train_metrics, test_metrics):
        """
        If not finetuning, write scenario-level txt & produce a scenario-level ROC plot on full data.
        """
        if finetuning or model is None or train_metrics is None:
            return

        txt_file = f"model_data/gradient_master_{scenario_name}.txt"
        png_file = f"model_data/gradient_master_{scenario_name}.png"

        # --- Write the text file ---
        with open(txt_file, "w") as f:
            f.write(f"Gradient Boosting Model Summary ({scenario_name})\n\n")

            # TRAIN
            f.write("TRAIN SET RESULTS:\n")
            f.write(f"AUC (train/full): {train_metrics['auc_full_train']}\n")
            f.write(f"Accuracy (train/full): {train_metrics['acc_full_train']}\n\n")

            # TEST
            if test_metrics is None:
                f.write("TEST SET RESULTS:\nNo test data available.\n\n")
            else:
                f.write("TEST SET RESULTS:\n")
                f.write(f"AUC (test): {test_metrics['auc_test']}\n")
                f.write(f"Accuracy (test): {test_metrics['acc_test']}\n")
                f.write(f"Test set size: {test_metrics['test_size']}\n\n")

            # Feature Importances
            f.write("Feature Importances:\n")
            f.write(train_metrics['feature_importances'])

        # --- Plot ROC using FULL dataset for scenario ---
        scenario_df_full = filter_scenario_rows(original_df, scenario_name)
        if scenario_df_full is None or scenario_df_full.empty:
            plt.figure()
            plt.text(0.5, 0.5, f"No data for scenario {scenario_name}", ha='center', va='center')
            plt.savefig(png_file)
            plt.close()
            return

        scenario_df_full.dropna(axis=0, subset=cols, inplace=True)
        if scenario_df_full.empty:
            plt.figure()
            plt.text(0.5, 0.5, f"No data after dropping NaN for {scenario_name}", ha='center', va='center')
            plt.savefig(png_file)
            plt.close()
            return

        X_scenario_full = scenario_df_full.drop(columns=['fighter','date','opponent','winner'], errors='ignore')
        X_scenario_full = X_scenario_full.astype(float)
        y_scenario_full = scenario_df_full['winner']

        if len(X_scenario_full) == 0:
            plt.figure()
            plt.text(0.5, 0.5, f"No features for scenario {scenario_name}", ha='center', va='center')
            plt.savefig(png_file)
            plt.close()
            return

        try:
            y_pred_full = model.predict_proba(X_scenario_full)[:,1]
        except Exception as e:
            plt.figure()
            plt.text(0.5, 0.5, f"Could not generate predictions ({e})", ha='center', va='center')
            plt.savefig(png_file)
            plt.close()
            return

        if len(y_scenario_full.unique()) > 1:
            fpr, tpr, _ = roc_curve(y_scenario_full, y_pred_full)
            auc_val = roc_auc_score(y_scenario_full, y_pred_full)
        else:
            fpr, tpr, _ = [0,1], [0,1], [0]
            auc_val = 0.5

        plt.figure()
        plt.plot(fpr, tpr, label=f'{scenario_name} (AUC={auc_val:.3f})')
        plt.plot([0,1],[0,1],'--', color='gray')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {scenario_name}')
        plt.legend(loc='lower right')
        plt.savefig(png_file)
        plt.close()

    # If not finetuning, save scenario artifacts
    if not finetuning:
        for sn in ['3to5','5to7','7to10','over10']:
            model, cols_used = scenario_models[sn]
            tr_m = scenario_train_metrics[sn]
            te_m = scenario_test_metrics[sn]
            save_scenario_results(sn, model, cols_used, tr_m, te_m)

    # ------------------------------------------------
    # 6) MASTER MODEL EVALUATION
    # ------------------------------------------------
    def aggregator_predictions(dataframe):
        y_true_list = []
        y_pred_list = []

        for idx, row in dataframe.iterrows():
            if pd.notna(row.get('moving_avg_10_score')):
                scenario_name = 'over10'
            elif pd.notna(row.get('moving_avg_7_score')):
                scenario_name = '7to10'
            elif pd.notna(row.get('moving_avg_5_score')):
                scenario_name = '5to7'
            elif pd.notna(row.get('moving_avg_3_score')):
                scenario_name = '3to5'
            else:
                continue

            model, cols_used = scenario_models[scenario_name]
            if model is None or not cols_used:
                continue

            row_values = []
            for c in cols_used:
                val = row.get(c, np.nan)
                if pd.isna(val):
                    break
                try:
                    val = float(val)
                except:
                    val = np.nan
                row_values.append(val)

            if len(row_values) < len(cols_used) or any(pd.isna(row_values)):
                continue

            X_row = np.array(row_values).reshape(1, -1)
            prob = model.predict_proba(X_row)[:,1][0]

            y_true_list.append(row['winner'])
            y_pred_list.append(prob)

        return np.array(y_true_list), np.array(y_pred_list)

    y_test_master_true, y_test_master_pred = aggregator_predictions(df_test)
    if len(y_test_master_true) > 0:
        if len(np.unique(y_test_master_true)) > 1:
            auc_master_test = roc_auc_score(y_test_master_true, y_test_master_pred)
        else:
            auc_master_test = 0.5
        acc_master_test = accuracy_score(y_test_master_true, (y_test_master_pred >= 0.5).astype(int))
    else:
        auc_master_test = None
        acc_master_test = None

    y_full_master_true, y_full_master_pred = aggregator_predictions(original_df)
    if len(y_full_master_true) > 0:
        if len(np.unique(y_full_master_true)) > 1:
            auc_master_full = roc_auc_score(y_full_master_true, y_full_master_pred)
        else:
            auc_master_full = 0.5
        acc_master_full = accuracy_score(y_full_master_true, (y_full_master_pred >= 0.5).astype(int))
    else:
        auc_master_full = None
        acc_master_full = None

    # ------------------------------------------------
    # 7) RETURN OR WRITE OUTPUT
    # ------------------------------------------------
    def build_distribution_info(y_true, y_pred):
        bins = np.arange(0.0, 1.1, 0.1)
        dist_list = []
        for i in range(len(bins) - 1):
            low = bins[i]
            high = bins[i+1]
            mask = (y_pred >= low) & (y_pred < high)
            count = mask.sum()
            if count == 0:
                dist_list.append({
                    'low': low, 'high': high,
                    'count': 0, 'wins': 0, 'win_rate': 0.0
                })
                continue
            wins = y_true[mask].sum()
            win_rate = float(wins) / float(count)
            dist_list.append({
                'low': low,
                'high': high,
                'count': int(count),
                'wins': int(wins),
                'win_rate': win_rate
            })
        std_of_probs = float(np.std(y_pred)) if len(y_pred) > 0 else 0.0
        dist_list.append({'std_of_probs': std_of_probs})
        return dist_list

    if finetuning:
        distribution_test = []
        distribution_full = []
        if auc_master_test is not None and acc_master_test is not None and len(y_test_master_pred) > 0:
            distribution_test = build_distribution_info(y_test_master_true, y_test_master_pred)
        if auc_master_full is not None and acc_master_full is not None and len(y_full_master_pred) > 0:
            distribution_full = build_distribution_info(y_full_master_true, y_full_master_pred)

        # ADD scenario_models to the return dictionary
        # This is what allows external scripts to call each scenario's .predict_proba().
        ret = {
            'scenarios': {
                sn: {
                    'train': scenario_train_metrics[sn],
                    'test': scenario_test_metrics[sn]
                }
                for sn in ['3to5','5to7','7to10','over10']
            },
            'master': {
                'auc_master_test': auc_master_test,
                'acc_master_test': acc_master_test,
                'auc_master_full': auc_master_full,
                'acc_master_full': acc_master_full,
                'distribution_test': distribution_test,
                'distribution_full': distribution_full
            },
            # IMPORTANT: Return the trained scenario_models
            'models': scenario_models
        }
        return ret
    else:
        txt_file_master = "model_data/gradient_master.txt"
        png_file_master_test = "model_data/gradient_master_test.png"
        png_file_master_full = "model_data/gradient_master_full.png"

        with open(txt_file_master, "w") as f:
            f.write("Gradient Master Model Summary\n\n")

            # MASTER TEST
            f.write("MASTER MODEL (TEST SET):\n")
            if auc_master_test is None or acc_master_test is None:
                f.write("No predictions on the test set.\n\n")
            else:
                f.write(f"AUC (test): {auc_master_test}\n")
                f.write(f"Accuracy (test): {acc_master_test}\n\n")

            # MASTER FULL
            f.write("MASTER MODEL (FULL DATA):\n")
            if auc_master_full is None or acc_master_full is None:
                f.write("No predictions on the full data.\n\n")
            else:
                f.write(f"AUC (full): {auc_master_full}\n")
                f.write(f"Accuracy (full): {acc_master_full}\n\n")

            # SCENARIO REPORT
            f.write("SCENARIO USAGE AND PERFORMANCE:\n")
            for scenario_name in ['3to5','5to7','7to10','over10']:
                mdl, _ = scenario_models[scenario_name]
                tr_m = scenario_train_metrics[scenario_name]
                te_m = scenario_test_metrics[scenario_name]
                f.write(f"\nScenario: {scenario_name}\n")
                if mdl is None:
                    f.write("No model (insufficient data).\n")
                    continue
                f.write(f"  AUC (train/full): {tr_m['auc_full_train']}\n")
                f.write(f"  Accuracy (train/full): {tr_m['acc_full_train']}\n")
                if te_m is None:
                    f.write("  No valid test data.\n")
                else:
                    f.write(f"  AUC (test): {te_m['auc_test']}\n")
                    f.write(f"  Accuracy (test): {te_m['acc_test']}\n")
                    f.write(f"  Test set size: {te_m['test_size']}\n")

            # Binning results (Master Test)
            if auc_master_test is not None and len(y_test_master_pred) > 0:
                f.write("\nBinning results (Master Model - TEST):\n")
                bins = np.arange(0.0, 1.1, 0.1)
                for i in range(len(bins) - 1):
                    low = bins[i]
                    high = bins[i+1]
                    mask = (y_test_master_pred >= low) & (y_test_master_pred < high)
                    total = mask.sum()
                    if total > 0:
                        wins = y_test_master_true[mask].sum()
                        perc = wins / total
                        f.write(f"Bin {low:.1f}-{high:.1f}: {perc * 100:.2f}% wins ({wins}/{total})\n")
                    else:
                        f.write(f"Bin {low:.1f}-{high:.1f}: No data\n")

            # Binning results (Master Full)
            if auc_master_full is not None and len(y_full_master_pred) > 0:
                f.write("\nBinning results (Master Model - FULL):\n")
                bins = np.arange(0.0, 1.1, 0.1)
                for i in range(len(bins) - 1):
                    low = bins[i]
                    high = bins[i+1]
                    mask = (y_full_master_pred >= low) & (y_full_master_pred < high)
                    total = mask.sum()
                    if total > 0:
                        wins = y_full_master_true[mask].sum()
                        perc = wins / total
                        f.write(f"Bin {low:.1f}-{high:.1f}: {perc * 100:.2f}% wins ({wins}/{total})\n")
                    else:
                        f.write(f"Bin {low:.1f}-{high:.1f}: No data\n")

        # MASTER ROC - TEST
        if auc_master_test is not None and len(y_test_master_true) > 0 and len(np.unique(y_test_master_true)) > 1:
            fpr_test, tpr_test, _ = roc_curve(y_test_master_true, y_test_master_pred)
            auc_test_val = roc_auc_score(y_test_master_true, y_test_master_pred)
        else:
            fpr_test, tpr_test = [0,1], [0,1]
            auc_test_val = 0.5

        plt.figure()
        plt.plot(fpr_test, tpr_test, label=f'Master Model TEST (AUC={auc_test_val:.3f})')
        plt.plot([0,1],[0,1],'--', color='gray')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Master (Test Set)')
        plt.legend(loc='lower right')
        plt.savefig(png_file_master_test)
        plt.close()

        # MASTER ROC - FULL
        if auc_master_full is not None and len(y_full_master_true) > 0 and len(np.unique(y_full_master_true)) > 1:
            fpr_full, tpr_full, _ = roc_curve(y_full_master_true, y_full_master_pred)
            auc_full_val = roc_auc_score(y_full_master_true, y_full_master_pred)
        else:
            fpr_full, tpr_full = [0,1], [0,1]
            auc_full_val = 0.5

        plt.figure()
        plt.plot(fpr_full, tpr_full, label=f'Master Model FULL (AUC={auc_full_val:.3f})')
        plt.plot([0,1],[0,1],'--', color='gray')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Master (Full Data)')
        plt.legend(loc='lower right')
        plt.savefig(png_file_master_full)
        plt.close()

        print("All scenario and master gradient boosting models completed successfully.")


if __name__ == "__main__":
    # Example hyperparams; adjust as needed.
    main(n_estimators=2023, learning_rate=0.0106715194206711, max_depth=1)
