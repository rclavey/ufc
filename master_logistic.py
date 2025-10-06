import pandas as pd
import numpy as np
import os
from datetime import datetime
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve
from sklearn.model_selection import train_test_split
import statsmodels.api as sm
import matplotlib.pyplot as plt
import pickle

#####################################
#
# For each scenario model:
# - Filter rows based on which score column is not 'nef'.
# - Drop the higher-level columns as required.
# - Run logistic regression. Store model and exact column order.
#
# Master model:
# - Compute fighter_fight_count and opponent_fight_count from logistic_master_data.csv.
# - Use the minimum of these two counts to decide which scenario model to use:
#   min_fights = min(fighter_fight_count, opponent_fight_count)
#   if min_fights≥10: over10
#   elif min_fights≥7: 7to10
#   elif min_fights≥5: 5to7
#   elif min_fights≥3: 3to5
#   else: no model (skip the data)
#####################################

os.makedirs("model_data", exist_ok=True)

df = pd.read_csv("logistic_master_data_test.csv")
if 'date' in df.columns and df['date'].dtype == 'object':
    df['date'] = pd.to_datetime(df['date'])

# If winner not present, merge from cumulative
if 'winner' not in df.columns:
    cum = pd.read_csv("cumulative.csv")
    if 'date' in cum.columns and cum['date'].dtype == 'object':
        cum['date'] = pd.to_datetime(cum['date'])
    # Convert winner
    if cum['winner'].dtype == bool:
        cum['winner'] = cum['winner'].astype(int)
    elif cum['winner'].dtype == object:
        cum['winner'] = cum['winner'].map({True:1,False:0})
    df = pd.merge(df, cum[['fighter','date','opponent','winner']], on=['fighter','date','opponent'], how='left')

if 'winner' not in df.columns:
    raise ValueError("No winner column found after merging.")

# Convert winner if needed
if df['winner'].dtype == bool:
    df['winner'] = df['winner'].astype(int)
if df['winner'].dtype == object:
    df['winner'] = df['winner'].map({True:1,False:0})

df.replace('nef', np.nan, inplace=True)

def run_logistic_regression(data, scenario_name, txt_file, png_file):
    if data is None or data.empty:
        print(f"No data for {scenario_name}.")
        with open(txt_file,"w") as f:
            f.write("No data available.\n")
        plt.figure()
        plt.text(0.5,0.5,"No data available",ha='center',va='center')
        plt.savefig(png_file)
        plt.close()
        return None, None

    if data.shape[0]<2:
        print(f"No suitable data for {scenario_name} (need >=2 rows).")
        with open(txt_file,"w") as f:
            f.write("Logistic Regression Model Summary\n\nNo data available (<2 rows).\n")
        plt.figure()
        plt.text(0.5,0.5,"No data available",ha='center',va='center')
        plt.savefig(png_file)
        plt.close()
        return None, None

    y = data['winner']
    X = data.drop(columns=['fighter','date','opponent','winner'], errors='ignore')
    if X.empty:
        print(f"No usable features for {scenario_name}.")
        with open(txt_file,"w") as f:
            f.write("No data available (no usable columns).\n")
        plt.figure()
        plt.text(0.5,0.5,"No data available",ha='center',va='center')
        plt.savefig(png_file)
        plt.close()
        return None, None

    X = X.astype(float)

    if X.shape[0]<3:
        model = sm.Logit(y, sm.add_constant(X,has_constant='add')).fit(disp=False)
        y_pred_prob_full = model.predict(sm.add_constant(X,has_constant='add'))
        auc_full = roc_auc_score(y,y_pred_prob_full) if len(y.unique())>1 else 0.5
        acc_full = accuracy_score(y,(y_pred_prob_full>=0.5).astype(int))

        with open(txt_file,"w") as f:
            f.write("Logistic Regression Model Summary\n\n")
            f.write(str(model.summary())+"\n\n")
            f.write("No test split (fewer than 3 rows total).\n")
            f.write(f"AUC (full): {auc_full}\n")
            f.write(f"Accuracy (full): {acc_full}\n")

        final_cols = ['const'] + X.columns.tolist()

        fpr,tpr,_ = (roc_curve(y,y_pred_prob_full) if len(y.unique())>1 else ([0,1],[0,1],[0]))
        plt.figure()
        plt.plot(fpr,tpr,label=f'{scenario_name} (AUC={auc_full:.3f})')
        plt.plot([0,1],[0,1],'--',color='gray')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {scenario_name}')
        plt.legend(loc='lower right')
        plt.savefig(png_file)
        plt.close()

        return (model, final_cols)

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)
    if X_train.empty or X_test.empty or X_train.shape[0]<2:
        print(f"No suitable train/test split for {scenario_name}.")
        with open(txt_file,"w") as f:
            f.write("No data available after split.\n")
        plt.figure()
        plt.text(0.5,0.5,"No data available",ha='center',va='center')
        plt.savefig(png_file)
        plt.close()
        return None, None

    model = sm.Logit(y_train, sm.add_constant(X_train,has_constant='add')).fit(disp=False)
    y_pred_prob = model.predict(sm.add_constant(X_test,has_constant='add'))
    auc_test = roc_auc_score(y_test,y_pred_prob) if len(y_test.unique())>1 else 0.5
    acc_test = accuracy_score(y_test,(y_pred_prob>=0.5).astype(int))

    y_pred_prob_full = model.predict(sm.add_constant(X,has_constant='add'))
    auc_full = roc_auc_score(y,y_pred_prob_full) if len(y.unique())>1 else 0.5
    acc_full = accuracy_score(y,(y_pred_prob_full>=0.5).astype(int))

    with open(txt_file,"w") as f:
        f.write("Logistic Regression Model Summary\n\n")
        f.write(str(model.summary())+"\n\n")
        f.write(f"AUC (test): {auc_test}\n")
        f.write(f"Accuracy (test): {acc_test}\n")
        f.write(f"AUC (full): {auc_full}\n")
        f.write(f"Accuracy (full): {acc_full}\n")

    final_cols = ['const'] + X.columns.tolist()

    fpr,tpr,_ = (roc_curve(y_test,y_pred_prob) if len(y_test.unique())>1 else ([0,1],[0,1],[0]))
    plt.figure()
    plt.plot(fpr,tpr,label=f'{scenario_name} (AUC={auc_test:.3f})')
    plt.plot([0,1],[0,1],'--',color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {scenario_name}')
    plt.legend(loc='lower right')
    plt.savefig(png_file)
    plt.close()

    return (model, final_cols)

original_df = df.copy()

# Scenario 3to5
df_3to5 = original_df[original_df['moving_avg_3_score'].notna()].copy()
if not df_3to5.empty:
    drop_cols_3to5 = ['moving_avg_5_score','moving_avg_7_score','moving_avg_10_score']
    df_3to5.drop(columns=[c for c in drop_cols_3to5 if c in df_3to5.columns], inplace=True, errors='ignore')
model_3to5, cols_3to5 = run_logistic_regression(df_3to5, '3to5', "model_data/master_model_3to5.txt", "model_data/master_model_3to5.png")
if model_3to5 is not None:
    with open("models/master_3to5.pkl", "wb") as f:
        pickle.dump((model_3to5, cols_3to5), f)

# Scenario 5to7
df_5to7 = original_df[original_df['moving_avg_5_score'].notna()].copy()
if not df_5to7.empty:
    drop_cols_5to7 = ['moving_avg_7_score','moving_avg_10_score']
    df_5to7.drop(columns=[c for c in drop_cols_5to7 if c in df_5to7.columns], inplace=True, errors='ignore')
model_5to7, cols_5to7 = run_logistic_regression(df_5to7, '5to7', "model_data/master_model_5to7.txt", "model_data/master_model_5to7.png")
if model_5to7 is not None:
    with open("models/master_5to7.pkl", "wb") as f:
        pickle.dump((model_5to7, cols_5to7), f)

# Scenario 7to10
df_7to10 = original_df[original_df['moving_avg_7_score'].notna()].copy()
if not df_7to10.empty:
    drop_cols_7to10 = ['moving_avg_10_score']
    df_7to10.drop(columns=[c for c in drop_cols_7to10 if c in df_7to10.columns], inplace=True, errors='ignore')
model_7to10, cols_7to10 = run_logistic_regression(df_7to10, '7to10', "model_data/master_model_7to10.txt", "model_data/master_model_7to10.png")
if model_7to10 is not None:
    with open("models/master_7to10.pkl", "wb") as f:
        pickle.dump((model_7to10, cols_7to10), f)

# Scenario over10
df_over10 = original_df[original_df['moving_avg_10_score'].notna()].copy()
model_over10, cols_over10 = run_logistic_regression(df_over10, 'over10', "model_data/master_model_over10.txt", "model_data/master_model_over10.png")
if model_over10 is not None:
    with open("models/master_over10.pkl", "wb") as f:
        pickle.dump((model_over10, cols_over10), f)

# Now compute fighter_fight_count and opponent_fight_count
df_master = original_df.copy()
df_master = df_master.sort_values(by=['fighter','date']).reset_index(drop=True)
df_master['fighter_fight_count'] = df_master.groupby('fighter').cumcount()+1
opp_df = df_master[['fighter','date','opponent']].copy()
opp_df = opp_df.sort_values(by=['opponent','date','fighter']).reset_index(drop=True)
opp_df['opponent_fight_count'] = opp_df.groupby('opponent').cumcount()+1
df_master = pd.merge(df_master, opp_df[['fighter','date','opponent','opponent_fight_count']],
                     on=['fighter','date','opponent'], how='left')

# Filter out rows where min_fights < 3
df_master = df_master[df_master[['fighter_fight_count','opponent_fight_count']].min(axis=1) >= 3]

txt_file_master = "model_data/master_model.txt"
png_file_master = "model_data/master_model.png"

if df_master.empty:
    print("No data for master model after filtering")
    with open(txt_file_master,"w") as f:
        f.write("Master Model Summary\n\nNo data available after filtering.\n")
    plt.figure()
    plt.text(0.5,0.5,"No data available",ha='center',va='center')
    plt.savefig(png_file_master)
    plt.close()
    exit()

y_master = df_master['winner']
y_master_pred_prob = []

# Track usage and performance per scenario
scenario_usage = {
    'over10': {'count': 0, 'y_true': [], 'y_pred': []},
    '7to10': {'count': 0, 'y_true': [], 'y_pred': []},
    '5to7': {'count': 0, 'y_true': [], 'y_pred': []},
    '3to5': {'count': 0, 'y_true': [], 'y_pred': []}
}

for idx,row in df_master.iterrows():
    ff = row['fighter_fight_count']
    of = row['opponent_fight_count']
    min_fights = min(ff, of)

    if min_fights >= 10 and model_over10 is not None:
        scenario_model = model_over10
        scenario_cols = cols_over10
        scenario_key = 'over10'
    elif min_fights >= 7 and model_7to10 is not None:
        scenario_model = model_7to10
        scenario_cols = cols_7to10
        scenario_key = '7to10'
    elif min_fights >= 5 and model_5to7 is not None:
        scenario_model = model_5to7
        scenario_cols = cols_5to7
        scenario_key = '5to7'
    elif min_fights >= 3 and model_3to5 is not None:
        scenario_model = model_3to5
        scenario_cols = cols_3to5
        scenario_key = '3to5'
    else:
        continue

    row_values = []
    for c in scenario_cols:
        if c=='const':
            continue
        val = row.get(c, np.nan)
        if pd.isna(val):
            val = np.nan
        else:
            try:
                val = float(val)
            except:
                val = np.nan
        row_values.append(val)

    if any(pd.isna(row_values)):
        p = 0.5
    else:
        rowX = pd.DataFrame([row_values], index=[idx], columns=[c for c in scenario_cols if c!='const'])
        rowX = rowX.astype(float, errors='ignore')
        rowX = sm.add_constant(rowX, has_constant='add')
        pred = scenario_model.predict(rowX)
        p = pred.iloc[0]

    y_master_pred_prob.append(p)
    scenario_usage[scenario_key]['count'] += 1
    scenario_usage[scenario_key]['y_true'].append(row['winner'])
    scenario_usage[scenario_key]['y_pred'].append(p)

y_master = y_master.loc[y_master.index.intersection(pd.Index([i for i in df_master.index]))]
y_master_pred_prob = np.array(y_master_pred_prob)

if len(y_master.unique())>1 and len(y_master_pred_prob)>0:
    auc_master_full = roc_auc_score(y_master,y_master_pred_prob)
else:
    auc_master_full = 0.5
acc_master_full = accuracy_score(y_master,(y_master_pred_prob>=0.5).astype(int)) if len(y_master_pred_prob)>0 else 0.0

def scenario_stats(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    if len(np.unique(y_true))>1:
        auc = roc_auc_score(y_true,y_pred)
    else:
        auc = 0.5
    acc = accuracy_score(y_true,(y_pred>=0.5).astype(int))
    return auc, acc

with open(txt_file_master,"w") as f:
    f.write("Master Model Summary\n\n")
    f.write("Uses min fighter/opponent fights to select scenario.\n\n")
    f.write(f"Total rows evaluated: {len(y_master)}\n")
    f.write(f"AUC (full): {auc_master_full}\n")
    f.write(f"Accuracy (full): {acc_master_full}\n\n")

    f.write("Scenario usage and performance:\n")
    for scenario_key in scenario_usage:
        scenario_data = scenario_usage[scenario_key]
        count = scenario_data['count']
        f.write(f"\nScenario: {scenario_key}\n")
        f.write(f"Used {count} times.\n")

        if count > 0:
            auc_s, acc_s = scenario_stats(scenario_data['y_true'], scenario_data['y_pred'])
            f.write(f"AUC (scenario): {auc_s}\n")
            f.write(f"Accuracy (scenario): {acc_s}\n")
        else:
            f.write("No data in this scenario (no predictions made).\n")

    # Add binning info
    bins = np.arange(0.0,1.1,0.1)
    f.write("\nBinning results (Master Model):\n")
    for i in range(len(bins)-1):
        low = bins[i]
        high = bins[i+1]
        mask = (y_master_pred_prob>=low) & (y_master_pred_prob<high)
        total = mask.sum()
        if total>0:
            wins = y_master[mask].sum()
            perc = wins/total
            f.write(f"Bin {low:.1f}-{high:.1f}: {perc*100:.2f}% wins ({wins}/{total})\n")
        else:
            f.write(f"Bin {low:.1f}-{high:.1f}: No data\n")

    # Scenario bins
    for scenario_key in scenario_usage:
        scenario_data = scenario_usage[scenario_key]
        y_s = np.array(scenario_data['y_true'])
        p_s = np.array(scenario_data['y_pred'])
        f.write(f"\nBinning results ({scenario_key}):\n")
        if len(y_s)==0:
            f.write("No data.\n")
            continue
        for i in range(len(bins)-1):
            low = bins[i]
            high = bins[i+1]
            mask = (p_s>=low) & (p_s<high)
            total = mask.sum()
            if total>0:
                wins = y_s[mask].sum()
                perc = wins/total
                f.write(f"Bin {low:.1f}-{high:.1f}: {perc*100:.2f}% wins ({wins}/{total})\n")
            else:
                f.write(f"Bin {low:.1f}-{high:.1f}: No data\n")

if len(y_master_pred_prob)>0 and len(y_master.unique())>1:
    fpr,tpr,_ = roc_curve(y_master,y_master_pred_prob)
else:
    fpr,tpr,_ = ([0,1],[0,1],[0])

plt.figure()
plt.plot(fpr,tpr,label=f'master_model (AUC={auc_master_full:.3f})')
plt.plot([0,1],[0,1],'--',color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - master_model')
plt.legend(loc='lower right')
plt.savefig(png_file_master)
plt.close()

print("All scenario and master_model regressions completed successfully.")
