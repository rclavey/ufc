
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
    then aggregates them into a master model. The script references 'logistic_master_data_test.csv' 
    in the local directory. Importantly, we do a SINGLE train/test split on the entire dataset first, 
    then we train each scenario model on the scenario-relevant subset of the TRAINING set 
    and evaluate on the scenario-relevant subset of the TEST set.
    
    The master model is then evaluated on both the test set subset (master test) and 
    the entire dataset (master full) for final results.

    Parameters
    ----------
    n_estimators : int
        Number of estimators (trees) in the GradientBoostingClassifier.
    learning_rate : float
        Learning rate (shrinkage) used in the GradientBoostingClassifier.
    max_depth : int
        Maximum depth of each estimator (tree) in the GradientBoostingClassifier.
    finetuning : bool
        If True, no figures or text files are produced; AUC/accuracy results are returned
        for usage in hyperparameter tuning. Otherwise, txt and png output files are generated.
    """

    # ------------------------------------------------
    # 1) INITIAL SETUP
    # ------------------------------------------------
    data_file = "logistic_master_data_test.csv"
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

    # Keep an original copy (for plotting scenario data, etc.)
    original_df = df.copy()

    # ------------------------------------------------
    # 2) SINGLE TRAIN/TEST SPLIT (on entire data)
    # ------------------------------------------------
    # We only keep rows that have at least one valid moving_avg_X_score. 
    # If a row has all NaN for moving_avg_3_score, 5_score, 7_score, 10_score, we must discard it.
    # Because there's no scenario to train or predict with.
    df['valid_moving_avgs'] = df[['moving_avg_3_score',
                                  'moving_avg_5_score',
                                  'moving_avg_7_score',
                                  'moving_avg_10_score']].isna().all(axis=1)
    df = df[~df['valid_moving_avgs']]  # remove rows with all NaNs in those columns
    df.drop(columns=['valid_moving_avgs'], inplace=True)

    # Also drop rows that are missing 'winner'
    df = df.dropna(subset=['winner'])
    if df.empty:
        raise ValueError("All rows are invalid (no scenario possible).")

    # We do a single 70/30 split for the entire dataset
    # We'll store train/test sets for scenario usage
    df_train, df_test = train_test_split(df, test_size=0.3, random_state=42)
    df_train = df_train.copy().reset_index(drop=True)
    df_test = df_test.copy().reset_index(drop=True)

    # ------------------------------------------------
    # 3) FUNCTION TO TRAIN AND EVALUATE A SINGLE SCENARIO
    # ------------------------------------------------
    def train_scenario_model(scenario_df_train, scenario_name):
        """
        Trains a gradient boosting model on the scenario's training subset (scenario_df_train).
        Returns (model, cols_used, training_metrics).
        If <2 rows, returns (None, None, None).
        """

        if scenario_df_train.empty or scenario_df_train.shape[0] < 2:
            print(f"[{scenario_name}] Not enough data to train (<2).")
            return None, None, None

        # Separate X, y
        y_train = scenario_df_train['winner']
        X_train = scenario_df_train.drop(columns=['fighter','date','opponent','winner'], errors='ignore')
        if X_train.empty:
            print(f"[{scenario_name}] No features to train on. Skipping.")
            return None, None, None

        X_train = X_train.astype(float)

        if len(X_train) < 2:
            print(f"[{scenario_name}] Less than 2 rows. Can't train properly.")
            return None, None, None

        model = GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            random_state=42
        )
        model.fit(X_train, y_train)

        # Evaluate on the training set (full)
        y_pred_prob_full = model.predict_proba(X_train)[:,1]
        auc_full = roc_auc_score(y_train, y_pred_prob_full) if len(y_train.unique()) > 1 else 0.5
        acc_full = accuracy_score(y_train, (y_pred_prob_full >= 0.5).astype(int))

        # Feature importances
        importances = model.feature_importances_
        feat_importance_str = ""
        for col_name, imp_val in zip(X_train.columns, importances):
            feat_importance_str += f"{col_name}: {imp_val:.5f}\n"

        metrics_train = {
            "auc_full_train": auc_full,
            "acc_full_train": acc_full,
            "feature_importances": feat_importance_str
        }
        return model, X_train.columns.tolist(), metrics_train

    def evaluate_scenario_model(model, cols_used, scenario_df_test, scenario_name):
        """
        Evaluates the scenario model on the scenario's test subset (scenario_df_test).
        Returns a dict with test AUC, test ACC, plus scenario_df_test size.
        If there's no data or the model is None, returns None.
        """
        if model is None or scenario_df_test is None or scenario_df_test.empty:
            return None

        y_test = scenario_df_test['winner']
        X_test = scenario_df_test.drop(columns=['fighter','date','opponent','winner'], errors='ignore')
        if X_test.empty:
            return None

        X_test = X_test.astype(float)

        # Model predictions on test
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
    # 4) PREPARE SCENARIO DATA (TRAIN/TEST) & TRAIN MODELS
    # ------------------------------------------------
    # For each scenario, we filter df_train to only those rows that match that scenario, dropping
    # the higher-level columns. Then we train the model. Then we also filter df_test to evaluate.

    def filter_scenario_rows(dataframe, scenario_name):
        """
        Based on scenario_name (3to5, 5to7, 7to10, over10), we keep rows that have the relevant 
        moving_avg_X_score column not null, and drop the higher-level columns.
        """
        scenario_df = dataframe.copy()
        if scenario_name == '3to5':
            # Must have moving_avg_3_score
            scenario_df = scenario_df[scenario_df['moving_avg_3_score'].notna()]
            # Drop columns 5,7,10
            for c in ['moving_avg_5_score','moving_avg_7_score','moving_avg_10_score']:
                if c in scenario_df.columns:
                    scenario_df.drop(columns=[c], inplace=True)
        elif scenario_name == '5to7':
            # Must have moving_avg_5_score
            scenario_df = scenario_df[scenario_df['moving_avg_5_score'].notna()]
            # Drop columns 7,10
            for c in ['moving_avg_7_score','moving_avg_10_score']:
                if c in scenario_df.columns:
                    scenario_df.drop(columns=[c], inplace=True)
        elif scenario_name == '7to10':
            # Must have moving_avg_7_score
            scenario_df = scenario_df[scenario_df['moving_avg_7_score'].notna()]
            # Drop column 10
            if 'moving_avg_10_score' in scenario_df.columns:
                scenario_df.drop(columns=['moving_avg_10_score'], inplace=True)
        elif scenario_name == 'over10':
            # Must have moving_avg_10_score
            scenario_df = scenario_df[scenario_df['moving_avg_10_score'].notna()]
        else:
            return None
        return scenario_df

    # Train each scenario on the scenario portion of df_train
    scenario_models = {}
    scenario_train_metrics = {}
    scenario_test_metrics = {}

    for scenario_name in ['3to5','5to7','7to10','over10']:
        # Filter for train
        scenario_df_train = filter_scenario_rows(df_train, scenario_name)
        model, cols_used, train_metrics = train_scenario_model(scenario_df_train, scenario_name)
        scenario_models[scenario_name] = (model, cols_used)

        if model is None:
            scenario_train_metrics[scenario_name] = None
            scenario_test_metrics[scenario_name] = None
            continue

        # Evaluate scenario model on the scenario portion of df_test
        scenario_df_test = filter_scenario_rows(df_test, scenario_name)
        test_eval = evaluate_scenario_model(model, cols_used, scenario_df_test, scenario_name)

        # Combine train/test metrics
        scenario_train_metrics[scenario_name] = train_metrics
        scenario_test_metrics[scenario_name] = test_eval

    # ------------------------------------------------
    # 5) SCENARIO OUTPUT FILES (if finetuning=False)
    # ------------------------------------------------
    # We'll produce scenario-specific txt/png for each scenario,
    # referencing the entire original_df for the ROC curve (full).
    # Also note: the scenario model test performance is from the scenario_df_test.

    def save_scenario_results(scenario_name, model, cols, train_metrics, test_metrics):
        if finetuning or model is None or train_metrics is None:
            return

        txt_file = f"model_data/gradient_master_{scenario_name}.txt"
        png_file = f"model_data/gradient_master_{scenario_name}.png"

        # --- Write TXT ---
        with open(txt_file, "w") as f:
            f.write(f"Gradient Boosting Model Summary ({scenario_name})\n\n")

            # Training set results
            f.write("TRAIN SET RESULTS:\n")
            f.write(f"AUC (train/full): {train_metrics['auc_full_train']}\n")
            f.write(f"Accuracy (train/full): {train_metrics['acc_full_train']}\n\n")

            # Test set results
            if test_metrics is None:
                f.write("TEST SET RESULTS:\nNo test data available or model invalid.\n\n")
            else:
                f.write("TEST SET RESULTS:\n")
                f.write(f"AUC (test): {test_metrics['auc_test']}\n")
                f.write(f"Accuracy (test): {test_metrics['acc_test']}\n")
                f.write(f"Test set size: {test_metrics['test_size']}\n\n")

            f.write("Feature Importances:\n")
            f.write(train_metrics['feature_importances'])

        # --- Plot ROC curve on *full data* for scenario ---
        scenario_df_full = filter_scenario_rows(original_df, scenario_name)
        if scenario_df_full is None or scenario_df_full.empty:
            plt.figure()
            plt.text(0.5, 0.5, f"No data for scenario {scenario_name}", ha='center', va='center')
            plt.savefig(png_file)
            plt.close()
            return

        # Drop rows with NaN in the scenario's columns
        # (We must drop them, because 'nef' was replaced with NaN)
        scenario_df_full.dropna(axis=0, subset=cols, inplace=True)
        if scenario_df_full.empty:
            plt.figure()
            plt.text(0.5, 0.5, f"No data after dropping NaN for {scenario_name}", ha='center', va='center')
            plt.savefig(png_file)
            plt.close()
            return

        # Prepare for predictions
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
            y_pred_scenario_full = model.predict_proba(X_scenario_full)[:,1]
        except:
            plt.figure()
            plt.text(0.5, 0.5, f"Could not generate predictions for {scenario_name}", ha='center', va='center')
            plt.savefig(png_file)
            plt.close()
            return

        if len(y_scenario_full.unique()) > 1:
            fpr, tpr, _ = roc_curve(y_scenario_full, y_pred_scenario_full)
            auc_val = roc_auc_score(y_scenario_full, y_pred_scenario_full)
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

    # Save scenario results if not finetuning
    if not finetuning:
        for scenario_name in ['3to5','5to7','7to10','over10']:
            model, cols_used = scenario_models[scenario_name]
            train_metrics = scenario_train_metrics[scenario_name]
            test_metrics = scenario_test_metrics[scenario_name]
            save_scenario_results(scenario_name, model, cols_used, train_metrics, test_metrics)

    # ------------------------------------------------
    # 6) MASTER / AGGREGATE MODEL EVALUATION
    # ------------------------------------------------
    # We build aggregator predictions in two ways:
    #  1) On the TEST set only (so we have test-based aggregator results).
    #  2) On the FULL dataset (for a "full" aggregator score).
    #
    # Scenario logic: 
    #   if row['moving_avg_10_score'] is not null => over10
    #   elif row['moving_avg_7_score'] is not null => 7to10
    #   elif row['moving_avg_5_score'] is not null => 5to7
    #   elif row['moving_avg_3_score'] is not null => 3to5
    #   else => skip row

    def aggregator_predictions(dataframe):
        """
        Takes a dataframe (df_test or original_df), goes row by row,
        picks scenario, calls scenario model, returns (y_true_list, y_pred_list).
        Rows that cannot be predicted (missing scenario or missing features) are skipped.
        """
        y_true_list = []
        y_pred_list = []

        for idx, row in dataframe.iterrows():
            # Determine scenario
            if pd.notna(row.get('moving_avg_10_score')):
                scenario_name = 'over10'
            elif pd.notna(row.get('moving_avg_7_score')):
                scenario_name = '7to10'
            elif pd.notna(row.get('moving_avg_5_score')):
                scenario_name = '5to7'
            elif pd.notna(row.get('moving_avg_3_score')):
                scenario_name = '3to5'
            else:
                continue  # skip row

            model, cols_used = scenario_models[scenario_name]
            if model is None or not cols_used:
                continue

            # Build X for this single row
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
                continue  # skip row if incomplete

            X_row = np.array(row_values).reshape(1, -1)
            prob = model.predict_proba(X_row)[:,1][0]

            y_true_list.append(row['winner'])
            y_pred_list.append(prob)

        return np.array(y_true_list), np.array(y_pred_list)

    # Master aggregator on TEST set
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

    # Master aggregator on FULL dataset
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
    # 7) FINAL OUTPUT (FILES OR RETURN)
    # ------------------------------------------------
    if finetuning:
        # Return dictionary with scenario train/test metrics + master test & full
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
                'acc_master_full': acc_master_full
            }
        }
        return ret
    else:
        txt_file_master = "model_data/gradient_master.txt"
        png_file_master_test = "model_data/gradient_master_test.png"
        png_file_master_full = "model_data/gradient_master_full.png"

        with open(txt_file_master, "w") as f:
            f.write("Gradient Master Model Summary\n\n")

            # --- MASTER TEST ---
            f.write("MASTER MODEL (TEST SET):\n")
            if auc_master_test is None or acc_master_test is None:
                f.write("No predictions could be made on the test set.\n\n")
            else:
                f.write(f"AUC (test): {auc_master_test}\n")
                f.write(f"Accuracy (test): {acc_master_test}\n\n")

            # --- MASTER FULL ---
            f.write("MASTER MODEL (FULL DATA):\n")
            if auc_master_full is None or acc_master_full is None:
                f.write("No predictions could be made on the full data.\n\n")
            else:
                f.write(f"AUC (full): {auc_master_full}\n")
                f.write(f"Accuracy (full): {acc_master_full}\n\n")

            # --- SCENARIO REPORTS ---
            f.write("SCENARIO USAGE AND PERFORMANCE:\n")
            for scenario_name in ['3to5','5to7','7to10','over10']:
                mdl, _ = scenario_models[scenario_name]
                tr_m = scenario_train_metrics[scenario_name]
                te_m = scenario_test_metrics[scenario_name]
                f.write(f"\nScenario: {scenario_name}\n")
                if mdl is None:
                    f.write("No model trained or insufficient data.\n")
                    continue

                # Train results
                f.write(f"  AUC (train/full): {tr_m['auc_full_train']}\n")
                f.write(f"  Accuracy (train/full): {tr_m['acc_full_train']}\n")

                # Test results
                if te_m is None:
                    f.write("  No valid test data.\n")
                else:
                    f.write(f"  AUC (test): {te_m['auc_test']}\n")
                    f.write(f"  Accuracy (test): {te_m['acc_test']}\n")
                    f.write(f"  Test set size: {te_m['test_size']}\n")

            # Binning for MASTER TEST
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

            # Binning for MASTER FULL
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

        # Plot MASTER ROC - TEST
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

        # Plot MASTER ROC - FULL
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
    # Just call main with default hyperparameters, no CLI arguments needed.
    main(n_estimators=3537, learning_rate=2.10897660323216e-05, max_depth=4)
