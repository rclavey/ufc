# gradient_finetuning.py

import os
import csv
import math
import random
import sys
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from concurrent.futures import ProcessPoolExecutor, as_completed

# Import the main function from your gradient_master.py
# (We assume you have updated gradient_master.py to return distribution info when finetuning=True)
from gradient_master import main as run_gradient_master

###############################################################################
# GLOBAL CONFIG
###############################################################################
OVERFIT_PENALTY = 1.2  # same as before
CSV_FILENAME = "finetuning_trials.csv"
PNG_FILENAME = "finetuning.png"

# Number of total batches you want to run
NUM_BATCHES = 10_000

# Number of parallel trials in each batch
NUM_CORES = 20

# Hyperparameter ranges (final clamp)
N_ESTIMATORS_RANGE = (25, 10_000)
LEARNING_RATE_RANGE = (1e-2, 1.0)
MAX_DEPTH_RANGE = (1, 15)

# We'll keep a global in-memory record if desired
HISTORY = []

# We store the baseline std after the first batch
BASELINE_STD = None

# Normal small multipliers if ratio≥1 (roughly):
SMALL_SPREAD_NEST = 0.1
SMALL_SPREAD_DEPTH = 0.6

# Large multipliers if ratio=0 (to jump away from local optimum):
LARGE_SPREAD_NEST = 999.0
LARGE_SPREAD_DEPTH = 999.0

###############################################################################
# SCORE FUNCTION
###############################################################################
def calculate_score(acc_test, auc_test, acc_full, auc_full, distribution_test, penalty=OVERFIT_PENALTY):
    """
    1) Base Overfitting-Penalty Score (same as before):
       base_overfit_score = (acc_test + auc_test)
                            - penalty*(|acc_test - acc_full| + |auc_test - auc_full|)

    2) Distribution Calibration Score:
       - We parse distribution_test (list of dicts with [low, high, count, wins, win_rate]).
       - For bins >= 0.5, we want win_rate >= bin_low.
       - For bins < 0.5, we want win_rate <= bin_high.
       - We accumulate a penalty based on how far off we are times the bin count.

    3) Probability Spread Reward:
       - If we have the raw test-set probabilities, we add +alpha * stdev(probabilities).
         (We store them in distribution_test[-1]['std_of_probs'] for convenience.)

    Final score = base_overfit_score + distribution_calibration - distribution_penalty + spread_reward
                 (the distribution_calibration is effectively "negative penalty.")
    """
    if (acc_test is None) or (auc_test is None) or (acc_full is None) or (auc_full is None):
        return -9999.0

    # 1) Overfitting penalty
    base = acc_test + auc_test
    diff = abs(acc_test - acc_full) + abs(auc_test - auc_full)
    overfit_score = base - penalty * diff

    # 2) Distribution penalty or reward
    if not isinstance(distribution_test, list) or len(distribution_test) == 0:
        # If we have no distribution info, just return overfit_score
        return overfit_score

    # We'll collect the bin-level penalty:
    bin_penalty = 0.0
    total_count = 0

    # distribution_test is a list of dicts: { 'low':..., 'high':..., 'count':..., 'wins':..., 'win_rate':... }
    # The last element also includes 'std_of_probs' with the standard deviation (we'll parse that separately).
    # So let's separate the bin elements from the last element if it has 'std_of_probs'.
    std_of_probs = 0.0
    bins_data = distribution_test
    # Check if the last item is the "std" container
    if 'std_of_probs' in bins_data[-1]:
        std_of_probs = bins_data[-1]['std_of_probs']
        bins_data = bins_data[:-1]  # all but last

    for binfo in bins_data:
        low = binfo['low']
        high = binfo['high']
        count = binfo['count']
        wrate = binfo['win_rate']  # fraction in [0..1]
        total_count += count

        if count == 0:
            continue

        # If bin >= 0.5, want wrate >= low
        if low >= 0.5:
            expected_min = low
            if wrate < expected_min:
                # penalty is how far below, multiplied by # fights
                diff_val = (expected_min - wrate) * count
                bin_penalty += diff_val

        # If bin < 0.5, want wrate <= high
        elif high <= 0.5:
            expected_max = high
            if wrate > expected_max:
                diff_val = (wrate - expected_max) * count
                bin_penalty += diff_val

        # If the bin crosses 0.5 (like 0.4-0.5 is exactly the boundary),
        # the above code works for it. It's fine.

    # The bigger the bin_penalty, the worse. We'll do "distribution_score = - bin_penalty / total_count"
    # if total_count > 0. That way, if we do well calibrating, penalty is 0, we lose no points.
    distribution_score = 0.0
    if total_count > 0:
        distribution_score = -bin_penalty / total_count

    # 3) Probability spread reward (the user wants a higher stdev to avoid clustering around 0.5).
    # Let's add alpha * std_of_probs. You can tune alpha as needed.
    alpha = 0.5  # how strongly we reward spread
    spread_reward = alpha * std_of_probs  # bigger stdev => bigger reward

    final_score = overfit_score + distribution_score + spread_reward
    return final_score


###############################################################################
# GET STD (ALL TRIALS) & GET BASELINE STD (JUST FIRST BATCH)
###############################################################################
def get_current_std():
    if not os.path.exists(CSV_FILENAME):
        return None
    df = pd.read_csv(CSV_FILENAME)
    if df.empty or 'score' not in df.columns:
        return None
    valid_scores = df[df['score'] > -9999]['score']
    if valid_scores.empty:
        return None
    return float(valid_scores.std())

def get_first_batch_std():
    if not os.path.exists(CSV_FILENAME):
        return None
    df = pd.read_csv(CSV_FILENAME)
    if df.empty or 'score' not in df.columns or 'batch' not in df.columns:
        return None
    df1 = df[df['batch'] == 1]
    if df1.empty:
        return None
    valid_scores = df1[df1['score'] > -9999]['score']
    if valid_scores.empty:
        return None
    return float(valid_scores.std())

###############################################################################
# SMOOTH MULTIPLIER FUNCTION
###############################################################################
def smooth_multiplier(center, small_spread, large_spread, ratio):
    halfSpread = small_spread*ratio + large_spread*(1-ratio)
    low = center - halfSpread
    high = center + halfSpread
    val = random.uniform(low, high)
    return max(0, val)

###############################################################################
# PICK HYPERPARAMS WITH DYNAMIC SPREAD
###############################################################################
def pick_next_hyperparams_dynamic():
    # Weighted pick from CSV
    if not os.path.exists(CSV_FILENAME):
        return random_pick_dynamic(ratio=1.0)

    df = pd.read_csv(CSV_FILENAME)
    if df.empty or 'score' not in df.columns:
        return random_pick_dynamic(ratio=1.0)

    df = df[df['score'] > -9999]
    if df.empty:
        return random_pick_dynamic(ratio=1.0)

    min_score = df['score'].min()
    offset = 1 - min_score if min_score < 0 else 0
    weights = df['score'] + offset
    if weights.sum() <= 0:
        return random_pick_dynamic(ratio=1.0)

    probs = weights / weights.sum()
    row = df.sample(weights=probs, n=1).iloc[0]
    base_n_est = row['n_estimators']
    base_lr = row['learning_rate']
    base_depth = row['max_depth']

    current_std = get_current_std()
    global BASELINE_STD
    if BASELINE_STD is None or current_std is None or current_std < 1e-9:
        ratio = 1.0
    else:
        ratio_raw = current_std / BASELINE_STD
        ratio = min(1.0, max(0.0, ratio_raw))

    m_nest = smooth_multiplier(1.0, SMALL_SPREAD_NEST, LARGE_SPREAD_NEST, ratio)
    m_lr   = smooth_multiplier(1.0, SMALL_SPREAD_NEST, LARGE_SPREAD_NEST, ratio)
    m_dep  = smooth_multiplier(1.0, SMALL_SPREAD_DEPTH, LARGE_SPREAD_DEPTH, ratio)

    new_n_est = int(round(base_n_est * m_nest))
    new_lr    = base_lr * m_lr
    new_depth = int(round(base_depth * m_dep))

    # clamp
    new_n_est = max(N_ESTIMATORS_RANGE[0], min(new_n_est, N_ESTIMATORS_RANGE[1]))
    new_lr    = max(LEARNING_RATE_RANGE[0], min(new_lr, LEARNING_RATE_RANGE[1]))
    new_depth = max(MAX_DEPTH_RANGE[0], min(new_depth, MAX_DEPTH_RANGE[1]))

    return (new_n_est, new_lr, new_depth)

def random_pick_dynamic(ratio):
    base_n_est = random.randint(*N_ESTIMATORS_RANGE)
    base_lr    = 10 ** random.uniform(math.log10(LEARNING_RATE_RANGE[0]),
                                      math.log10(LEARNING_RATE_RANGE[1]))
    base_depth = random.randint(*MAX_DEPTH_RANGE)

    m_nest = smooth_multiplier(1.0, SMALL_SPREAD_NEST, LARGE_SPREAD_NEST, ratio)
    m_lr   = smooth_multiplier(1.0, SMALL_SPREAD_NEST, LARGE_SPREAD_NEST, ratio)
    m_dep  = smooth_multiplier(1.0, SMALL_SPREAD_DEPTH, LARGE_SPREAD_DEPTH, ratio)

    new_n_est = int(round(base_n_est * m_nest))
    new_lr    = base_lr * m_lr
    new_depth = int(round(base_depth * m_dep))

    new_n_est = max(N_ESTIMATORS_RANGE[0], min(new_n_est, N_ESTIMATORS_RANGE[1]))
    new_lr    = max(LEARNING_RATE_RANGE[0], min(new_lr, LEARNING_RATE_RANGE[1]))
    new_depth = max(MAX_DEPTH_RANGE[0], min(new_depth, MAX_DEPTH_RANGE[1]))

    return (new_n_est, new_lr, new_depth)

###############################################################################
# TRIAL FUNCTION
###############################################################################
def run_single_trial(args):
    trial_number, batch_idx = args

    n_est, lr, depth = pick_next_hyperparams_dynamic()
    results = run_gradient_master(
        n_estimators=n_est,
        learning_rate=lr,
        max_depth=depth,
        finetuning=True  # so that we get distributions in the returned dict
    )
    if results is None:
        return {
            'order': trial_number,
            'batch': batch_idx,
            'score': -9999,
            'sum(test)': None,
            'auc(test)': None,
            'acc(test)': None,
            'sum(full)': None,
            'auc(full)': None,
            'acc(full)': None,
            'std': get_current_std(),
            'randomness': "ratio = min(1, current_std / baseline_std)",
            'n_estimators': n_est,
            'learning_rate': lr,
            'max_depth': depth
        }

    master_res = results['master']
    auc_test = master_res['auc_master_test']
    acc_test = master_res['acc_master_test']
    auc_full = master_res['auc_master_full']
    acc_full = master_res['acc_master_full']

    # Retrieve the distribution for the test set (could be None if something went wrong)
    distribution_test = master_res.get('distribution_test', [])

    # Compute final_score using the new distribution-aware approach
    if (auc_test is None) or (acc_test is None) or (auc_full is None) or (acc_full is None):
        final_score = -9999.0
        sum_test = None
        sum_full = None
    else:
        final_score = calculate_score(
            acc_test, auc_test,
            acc_full, auc_full,
            distribution_test=distribution_test
        )
        sum_test = auc_test + acc_test
        sum_full = auc_full + acc_full

    row_dict = {
        'order': trial_number,
        'batch': batch_idx,
        'score': final_score,
        'sum(test)': sum_test,
        'auc(test)': auc_test,
        'acc(test)': acc_test,
        'sum(full)': sum_full,
        'auc(full)': auc_full,
        'acc(full)': acc_full,
        'std': get_current_std(),
        'randomness': "ratio = min(1, current_std / baseline_std)",
        'n_estimators': n_est,
        'learning_rate': lr,
        'max_depth': depth
    }
    return row_dict

###############################################################################
# PLOTTING
###############################################################################
def append_to_csv_and_resort(row_dict, csv_filename=CSV_FILENAME):
    file_exists = os.path.isfile(csv_filename)
    columns = [
        'order','batch','score',
        'sum(test)','auc(test)','acc(test)',
        'sum(full)','auc(full)','acc(full)',
        'std','randomness',
        'n_estimators','learning_rate','max_depth'
    ]
    with open(csv_filename, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)

    df = pd.read_csv(csv_filename)
    df.sort_values(by='score', ascending=False, inplace=True)
    df.to_csv(csv_filename, index=False)
    update_plot(df, PNG_FILENAME)

def update_plot(df, png_file):
    df_plot = df.copy().sort_values(by='order', ascending=True)

    xvals = df_plot['order'].values
    score_vals = df_plot['score'].values
    sum_vals = df_plot['sum(test)'].fillna(0).values

    color_map = [
        'red','blue','green','purple','orange',
        'magenta','cyan','brown','black','pink'
    ]
    point_colors = []
    for _, row in df_plot.iterrows():
        b = int(row['batch'])
        color_idx = (b - 1) % len(color_map)
        point_colors.append(color_map[color_idx])

    grouped = df_plot.groupby('batch', sort=True)
    batch_x = []
    best_score = []
    mean_score = []
    median_score = []
    worst_score = []

    best_sum = []
    mean_sum = []
    median_sum = []
    worst_sum = []

    for b_idx, group in grouped:
        batch_x.append(b_idx)
        gs = group['score'].dropna()
        if gs.empty:
            best_score.append(-9999)
            mean_score.append(-9999)
            median_score.append(-9999)
            worst_score.append(-9999)
        else:
            best_score.append(gs.max())
            mean_score.append(gs.mean())
            median_score.append(gs.median())
            worst_score.append(gs.min())

        sums = group['sum(test)'].dropna()
        if sums.empty:
            best_sum.append(0)
            mean_sum.append(0)
            median_sum.append(0)
            worst_sum.append(0)
        else:
            best_sum.append(sums.max())
            mean_sum.append(sums.mean())
            median_sum.append(sums.median())
            worst_sum.append(sums.min())

    fig, axes = plt.subplots(2, 2, figsize=(12,10))

    # top-left: scatter of score
    ax_scatter_score = axes[0][0]
    ax_scatter_score.scatter(xvals, score_vals, c=point_colors, alpha=0.8, edgecolors='k')
    ax_scatter_score.set_xlabel('Trial Number')
    ax_scatter_score.set_ylabel('Score')
    ax_scatter_score.set_title('Score vs. Trial Number')
    ax_scatter_score.grid(True)

    # bottom-left: scatter of sum
    ax_scatter_sum = axes[1][0]
    ax_scatter_sum.scatter(xvals, sum_vals, c=point_colors, alpha=0.8, edgecolors='k')
    ax_scatter_sum.set_xlabel('Trial Number')
    ax_scatter_sum.set_ylabel('Sum(Test)')
    ax_scatter_sum.set_title('Sum(Test) vs. Trial Number')
    ax_scatter_sum.grid(True)

    # top-right: lines for best/mean/median/worst (score)
    ax_line_score = axes[0][1]
    ax_line_score.plot(batch_x, best_score, label='Best Score', color='red')
    ax_line_score.plot(batch_x, mean_score, label='Mean Score', color='blue')
    ax_line_score.plot(batch_x, median_score, label='Median Score', color='green')
    ax_line_score.plot(batch_x, worst_score, label='Worst Score', color='orange')
    ax_line_score.set_xlabel('Batch')
    ax_line_score.set_ylabel('Score')
    ax_line_score.set_title('Score by Batch (Best/Mean/Median/Worst)')
    ax_line_score.legend()
    ax_line_score.grid(True)

    # bottom-right: lines for best/mean/median/worst (sum)
    ax_line_sum = axes[1][1]
    ax_line_sum.plot(batch_x, best_sum, label='Best Sum', color='red')
    ax_line_sum.plot(batch_x, mean_sum, label='Mean Sum', color='blue')
    ax_line_sum.plot(batch_x, median_sum, label='Median Sum', color='green')
    ax_line_sum.plot(batch_x, worst_sum, label='Worst Sum', color='orange')
    ax_line_sum.set_xlabel('Batch')
    ax_line_sum.set_ylabel('Sum(Test)')
    ax_line_sum.set_title('Sum(Test) by Batch (Best/Mean/Median/Worst)')
    ax_line_sum.legend()
    ax_line_sum.grid(True)

    plt.tight_layout()
    fig.savefig(png_file)
    plt.close(fig)

###############################################################################
# MAIN
###############################################################################
def main():
    print(f"[INFO] Finetuning up to {NUM_BATCHES} batches, {NUM_CORES} parallel trials each.")
    global BASELINE_STD
    global_trial_number = 1

    for batch_idx in range(1, NUM_BATCHES + 1):
        tasks = []
        for _ in range(NUM_CORES):
            tasks.append((global_trial_number, batch_idx))
            global_trial_number += 1

        with ProcessPoolExecutor(max_workers=NUM_CORES) as executor:
            futures = [executor.submit(run_single_trial, t) for t in tasks]
            for fut in as_completed(futures):
                row_dict = fut.result()
                append_to_csv_and_resort(row_dict, CSV_FILENAME)
                HISTORY.append({
                    'score': row_dict['score'],
                    'sum(test)': row_dict['sum(test)'],
                    'n_estimators': row_dict['n_estimators'],
                    'learning_rate': row_dict['learning_rate'],
                    'max_depth': row_dict['max_depth']
                })

        if batch_idx == 1 and BASELINE_STD is None:
            new_std = get_first_batch_std()
            if new_std is not None and new_std > 1e-9:
                BASELINE_STD = new_std
                print(f"[INFO] baseline_std set to {BASELINE_STD:.4f}")

    print("[INFO] Finetuning complete.")

if __name__ == "__main__":
    main()
