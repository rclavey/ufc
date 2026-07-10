"""
gradient_predictions.py

A simplified pipeline for producing exactly two final files:
 1) gradient_predictions.csv
 2) gradient_predictions.txt

...plus a debugging.txt file for logs.

Overview:
=========
We assume we already have a "master_data.csv" in the same folder that includes columns:
 fighter, date, opponent, winner,
 base_logistic_score, style_matchup_score,
 moving_avg_3_score, moving_avg_5_score, moving_avg_7_score, moving_avg_10_score,
 gradient_boost_score,
 opening_probability, opponent_opening_probability

And we assume that gradient_master.py has been run, saving scenario models as:
 models/gradient_master_3to5.pkl
 models/gradient_master_5to7.pkl
 models/gradient_master_7to10.pkl
 models/gradient_master_over10.pkl

Each .pkl file is expected to contain a tuple:
   (trained_model, list_of_columns_used)

Steps:
 1) Scrape upcoming fights (BFS in memory).
 2) Run smaller scripts (base_logistic, style_score, moving_avg, gradient_boost, mlp)
    in "prediction" mode, each reading/writing predictions_data.csv.
 3) Merge BFS odds + final model columns into gradient_predictions.csv
 4) Load the pickled scenario models + columns from /models/
    => aggregator logic => final_prediction_score
 5) Build gradient_predictions.txt summarizing each fight
 6) Keep debugging.txt for logs
"""

import os
import sys
import math
import datetime
import numpy as np
import pandas as pd
from lxml import html
import pickle  # We'll load each scenario's model + used_cols from a single .pkl

from advanced_stats_scraper import get_response

# Model scripts (unchanged)
from base_logistic import main as base_main
from style_score import main as style_main
from moving_average_logistic import main as moving_main
from gradient_boosting import main as gb_main
from multi_layer_perceptron import main as mlp_main

DEBUG_FILE = "debugging.txt"

def debug_log(msg: str):
    """
    Append a line to debugging.txt in 'a' mode.
    """
    with open(DEBUG_FILE, "a") as dbg:
        dbg.write(f"{msg}\n")


################################################################
# Utility to convert decimal probability <-> American odds
################################################################
def prob_to_american(prob: float) -> int:
    """
    Convert a decimal probability (0..1) to an integer American odds.
     - if prob >= 0.5 => negative odds
     - if prob < 0.5  => positive odds

    We also guard against NaN or extreme values:
    - prob <= 0 => return 99999
    - prob >= 1 => return -99999
    """
    if not isinstance(prob, (float, int)) or math.isnan(prob):
        # If prob is NaN or not a valid number, return a sentinel
        return 99999

    if prob <= 0.0:
        return 99999
    if prob >= 1.0:
        return -99999

    if prob >= 0.5:
        ratio = prob / (1.0 - prob)
        return -round(ratio * 100)
    else:
        ratio = (1.0 - prob) / prob
        return round(ratio * 100)


def american_to_prob(american: int) -> float:
    """
    Convert American odds back to decimal probability.
    Not essential if we only store decimal probs, but kept for reference.
    """
    try:
        val = int(american)
        if val == 0:
            return 0.0
        if val > 0:
            return 100.0 / (val + 100.0)
        else:
            abs_val = abs(val)
            return abs_val / (abs_val + 100.0)
    except:
        return 0.0


Z_SCORES = {
    "90": 1.6448536269514722,
    "95": 1.959963984540054,
    "99": 2.5758293035489004,
}


def coerce_numeric(value):
    """Return float(value) if available, otherwise None (treating 'nef' as missing)."""
    if value is None:
        return None
    if isinstance(value, str):
        val = value.strip()
        if val.lower() == "nef" or val == "":
            return None
        try:
            return float(val)
        except ValueError:
            return None
    try:
        if pd.isna(value):
            return None
    except TypeError:
        pass
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def score_available(value) -> bool:
    """True when a model score exists (not 'nef' and not NaN)."""
    return coerce_numeric(value) is not None


def compute_confidence_intervals(prob, scenario_key, sample_sizes):
    """Normal-approximation CIs around the model probability using scenario sample size."""
    n = sample_sizes.get(scenario_key)
    if not n or n <= 0:
        return None
    p = min(max(prob, 1e-6), 1 - 1e-6)
    se = math.sqrt(p * (1 - p) / n)
    intervals = {}
    for label, z in Z_SCORES.items():
        lower = max(0.0, p - z * se)
        upper = min(1.0, p + z * se)
        intervals[label] = (lower, upper)
    return intervals


def load_scenario_sample_sizes(pick_scenario_func, scenario_names):
    """Count historical rows per scenario to back confidence intervals."""
    stats = {sn: 0 for sn in scenario_names}
    try:
        hist_df = pd.read_csv("master_data.csv")
    except FileNotFoundError:
        return stats

    # Attempt to drop unusable rows early
    for col in [
        "moving_avg_3_score",
        "moving_avg_5_score",
        "moving_avg_7_score",
        "moving_avg_10_score",
    ]:
        if col in hist_df.columns:
            hist_df[col] = pd.to_numeric(hist_df[col], errors="coerce")

    hist_df["_scenario"] = hist_df.apply(pick_scenario_func, axis=1)

    for sn in scenario_names:
        stats[sn] = int(hist_df["_scenario"].eq(sn).sum())

    return stats


def format_american(odds: int) -> str:
    if odds in (99999, -99999):
        return "N/A"
    if odds == 0:
        return "EVEN"
    if odds > 0:
        return f"+{odds}"
    return str(odds)


def bucket_by_probability(prob):
    if prob is None:
        return "unknown"
    if prob >= 0.9:
        return "0.90-1.00"
    if prob >= 0.8:
        return "0.80-0.90"
    if prob >= 0.7:
        return "0.70-0.80"
    if prob >= 0.6:
        return "0.60-0.70"
    if prob >= 0.5:
        return "0.50-0.60"
    if prob >= 0.4:
        return "0.40-0.50"
    if prob >= 0.3:
        return "0.30-0.40"
    if prob >= 0.2:
        return "0.20-0.30"
    if prob >= 0.1:
        return "0.10-0.20"
    return "0.00-0.10"


BUCKET_ORDER = {
    "0.90-1.00": 9,
    "0.80-0.90": 8,
    "0.70-0.80": 7,
    "0.60-0.70": 6,
    "0.50-0.60": 5,
    "0.40-0.50": 4,
    "0.30-0.40": 3,
    "0.20-0.30": 2,
    "0.10-0.20": 1,
    "0.00-0.10": 0,
    "unknown": -1,
}


def agreement_score(row, elo_lookup):
    chosen = row['fighter']
    opponent = row['opponent']
    model_cols = [
        'base_logistic_score','style_matchup_score','moving_avg_3_score',
        'moving_avg_5_score','moving_avg_7_score','moving_avg_10_score',
        'gradient_boost_score','multi_layer_perceptron_score'
    ]
    total_signals = len(model_cols) + 1  # include Elo signal
    agreements = 0

    for col in model_cols:
        val = coerce_numeric(row.get(col))
        if val is not None and val >= 0.5:
            agreements += 1

    elo_chosen = elo_lookup.get(chosen)
    elo_opponent = elo_lookup.get(opponent)
    elo_diff = None
    if elo_chosen is not None and elo_opponent is not None:
        elo_diff = elo_chosen - elo_opponent
        if elo_diff >= 0:
            agreements += 1

    return agreements, total_signals, elo_diff

def load_current_elos(cumulative_path="cumulative.csv", fallback_path="current_elo_ratings.csv"):
    elos = {}
    if os.path.exists(cumulative_path):
        df = pd.read_csv(cumulative_path, usecols=["fighter", "date", "fighter_elo_after"])
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df = df.dropna(subset=["date", "fighter_elo_after"])
            df.sort_values(by=["fighter", "date"], inplace=True)
            latest = df.drop_duplicates(subset=["fighter"], keep="last")
            elos.update(
                latest.set_index("fighter")["fighter_elo_after"].to_dict()
            )

    if os.path.exists(fallback_path):
        fallback_df = pd.read_csv(fallback_path)
        if {"fighter", "current_elo"}.issubset(fallback_df.columns):
            fallback = (
                fallback_df[["fighter", "current_elo"]]
                .dropna(subset=["fighter", "current_elo"])
                .set_index("fighter")["current_elo"]
                .to_dict()
            )
            for fighter, elo in fallback.items():
                elos.setdefault(fighter, elo)

    return elos


def load_fight_counts(cumulative_path="cumulative.csv"):
    counts = {}
    if not os.path.exists(cumulative_path):
        return counts
    df = pd.read_csv(cumulative_path, usecols=["fighter", "opponent", "date"])
    if df.empty:
        return counts

    fighter_counts = df["fighter"].value_counts()
    opponent_counts = df["opponent"].value_counts()
    combined = fighter_counts.add(opponent_counts, fill_value=0)
    combined = (combined / 2.0).round().astype(int)
    counts.update(combined.to_dict())
    return counts


def elo_win_probability(elo_a: float, elo_b: float) -> float:
    diff = elo_a - elo_b
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def compute_elo_confidence(prob, fights_a, fights_b):
    n = min(fights_a or 0, fights_b or 0)
    if n <= 0:
        return None
    p = min(max(prob, 1e-6), 1 - 1e-6)
    intervals = {}
    for label, z in Z_SCORES.items():
        lo, hi = wilson_interval(p, n, z)
        intervals[label] = (lo, hi)
    return intervals


def wilson_interval(p_hat, n, z):
    denominator = 1 + (z ** 2) / n
    center = (p_hat + (z ** 2) / (2 * n)) / denominator
    margin = (
        z
        * math.sqrt((p_hat * (1 - p_hat) / n) + ((z ** 2) / (4 * n ** 2)))
        / denominator
    )
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return lower, upper


################################################################
# Step A: fetch_upcoming_fights
################################################################
def fetch_upcoming_fights():
    debug_log("[fetch_upcoming_fights] Checking UFCStats...")

    url = "http://www.ufcstats.com/statistics/events/upcoming"
    # UFCStats now serves a JavaScript proof-of-work challenge to plain HTTP
    # clients. Reuse the scraper's challenge-aware session instead of treating
    # that HTTP-200 challenge page as an empty upcoming-events page.
    resp = get_response(url)
    tree = html.fromstring(resp.content)
    event_links = list(dict.fromkeys(
        tree.xpath("//a[contains(@href, 'event-details')]/@href")
    ))

    debug_log(f"Found event_links => {event_links}")

    if not event_links:
        raise RuntimeError(
            "UFCStats returned no upcoming event links. Existing prediction "
            "outputs were not overwritten."
        )

    upcoming_fights = []
    seen_fights = set()
    today = pd.Timestamp.now().normalize()
    for evt_url in event_links:
        eresp = get_response(evt_url)
        etree = html.fromstring(eresp.content)

        # Attempt to parse date from the first <li>
        li_el = etree.xpath('/html/body/section/div/div/div[1]/ul/li[1]')
        event_date_str = None
        if li_el:
            raw_li_text = li_el[0].xpath('string(.)').strip()
            if raw_li_text.lower().startswith("date:"):
                raw_li_text = raw_li_text[5:].strip()
            event_date_str = raw_li_text

        debug_log(f"Event => {evt_url}, date_str => {event_date_str}")

        if not event_date_str:
            continue
        try:
            e_dt = pd.to_datetime(event_date_str)
        except:
            continue

        # The upcoming page can briefly retain an event while UFCStats is
        # moving it to completed results. Never send a past card to prediction.
        if e_dt.normalize() < today:
            debug_log(f"Skipping past event still on upcoming page: {evt_url}")
            continue

        # Select semantic fight rows instead of relying on the page's absolute
        # div/table nesting, which UFCStats has changed in the past.
        fight_rows = etree.xpath(
            "//tr[contains(@class, 'b-fight-details__table-row')][@data-link]"
        )
        debug_log(f"Fight Rows => {len(fight_rows)} for {evt_url}")

        for row in fight_rows:
            fighter_links = row.xpath(
                ".//td[2]//a[contains(@href, 'fighter-details')]"
            )
            if len(fighter_links) < 2:
                continue

            fighter_one_name = " ".join(fighter_links[0].text_content().split())
            fighter_two_name = " ".join(fighter_links[1].text_content().split())
            fight_key = (
                e_dt.strftime("%Y-%m-%d"),
                *sorted((fighter_one_name.casefold(), fighter_two_name.casefold())),
            )
            if fight_key in seen_fights:
                continue
            seen_fights.add(fight_key)

            upcoming_fights.append({
                "fighter": fighter_one_name,
                "opponent": fighter_two_name,
                "date": e_dt
            })

    if not upcoming_fights:
        raise RuntimeError(
            f"UFCStats listed {len(event_links)} upcoming events but no fight rows "
            "could be parsed. Existing prediction outputs were not overwritten."
        )

    debug_log(f"[fetch_upcoming_fights] final =>\n{upcoming_fights}")
    return upcoming_fights


################################################################
# Step B: run model scripts in predictions mode
################################################################
def run_all_scoring_scripts(fights_to_predict):
    print("[INFO] Running base_logistic...")
    base_main(prediction=True, fights_to_predict=fights_to_predict)
    print("[INFO] Running style_score...")
    style_main(predictions=True, fights_to_predict=fights_to_predict)
    print("[INFO] Running moving_average_logistic...")
    moving_main(predictions=True, fights_to_predict=fights_to_predict)
    print("[INFO] Running gradient_boosting...")
    gb_main(predictions=True, fights_to_predict=fights_to_predict)
    print("[INFO] Running multi_layer_perceptron...")
    mlp_main(predictions=True, fights_to_predict=fights_to_predict)
    print("[INFO] All model scripts have completed.")


################################################################
# Step D: main pipeline (with scenario .pkl aggregator)
################################################################
def main():
    # 1) Clear debugging
    with open(DEBUG_FILE,"w") as dbg:
        dbg.write("Starting run...\n")

    # 2) Scrape upcoming fights
    upcoming_fights = fetch_upcoming_fights()
    # 3) Create predictions_data.csv
    df_pred = pd.DataFrame(upcoming_fights)
    df_pred["date"] = pd.to_datetime(df_pred["date"], errors="coerce")
    df_pred["winner"] = 0  # unknown
    df_pred.to_csv("predictions_data.csv", index=False)

    # 4) Build fights_to_predict + keyset
    fights_to_predict = []
    keyset = set()
    for _, row in df_pred.iterrows():
        dt_str = row["date"].strftime("%Y-%m-%d") if pd.notna(row["date"]) else "2024-01-01"
        p1 = (row["fighter"], row["opponent"], dt_str)
        p2 = (row["opponent"], row["fighter"], dt_str)
        keyset.add(p1)
        keyset.add(p2)
        fights_to_predict.append({"fighter": p1[0], "opponent": p1[1], "date": dt_str})
        fights_to_predict.append({"fighter": p2[0], "opponent": p2[1], "date": dt_str})

    # 5) Run scripts => each updates predictions_data.csv
    run_all_scoring_scripts(fights_to_predict)

    # 6) read final predictions_data.csv => aggregator
    final_pred = pd.read_csv("predictions_data.csv")
    final_pred["date"] = pd.to_datetime(final_pred["date"], errors="coerce")

    merged = final_pred.copy()

    def mk_key(r):
        dt_s = r["date"].strftime("%Y-%m-%d") if pd.notna(r["date"]) else "2024-01-01"
        return (r["fighter"], r["opponent"], dt_s)

    merged["_key"] = merged.apply(mk_key, axis=1)
    merged = merged[merged["_key"].isin(keyset)].copy()
    merged.drop(columns=["_key"], inplace=True, errors="ignore")

    # 7) Load scenario .pkl
    scenario_names = ["3to5","5to7","7to10","over10"]
    scenario_models = {}
    scenario_cols   = {}

    for sn in scenario_names:
        pkl_path = f"models/gradient_master_{sn}.pkl"
        if os.path.exists(pkl_path):
            with open(pkl_path,"rb") as pf:
                data_tup = pickle.load(pf)
            scenario_models[sn] = data_tup[0]
            scenario_cols[sn]   = data_tup[1]
        else:
            scenario_models[sn] = None
            scenario_cols[sn]   = []

    def pick_scenario(row):
        if score_available(row.get("moving_avg_10_score")):
            return "over10"
        if score_available(row.get("moving_avg_7_score")):
            return "7to10"
        if score_available(row.get("moving_avg_5_score")):
            return "5to7"
        if score_available(row.get("moving_avg_3_score")):
            return "3to5"
        return None

    scenario_sample_sizes = load_scenario_sample_sizes(pick_scenario, scenario_names)
    current_elos = load_current_elos()
    fight_counts = load_fight_counts()

    def aggregator_prob(row):
        sc = pick_scenario(row)
        if not sc:
            return "nef"
        mdl = scenario_models.get(sc,None)
        cused = scenario_cols.get(sc,[])
        if (mdl is None) or (not cused):
            return "nef"

        vals=[]
        for c in cused:
            val = coerce_numeric(row.get(c))
            if val is None:
                return "nef"
            vals.append(val)
        if not vals:
            return "nef"

        X_row = np.array(vals).reshape(1,-1)
        prob = mdl.predict_proba(X_row)[:,1][0]
        return round(prob,4)

    merged["final_prediction_score"] = merged.apply(aggregator_prob, axis=1)

    # ensure final columns
    out_cols = [
        "fighter","date","opponent",
        "base_logistic_score","style_matchup_score",
        "moving_avg_3_score","moving_avg_5_score","moving_avg_7_score","moving_avg_10_score",
        "gradient_boost_score","multi_layer_perceptron_score",
        "final_prediction_score"
    ]
    for c in out_cols:
        if c not in merged.columns:
            merged[c] = "nef"

    merged.sort_values(by=["date","fighter","opponent"],ignore_index=True,inplace=True)
    merged_for_csv = merged.copy()
    merged_for_csv["__score_sort"] = merged_for_csv["final_prediction_score"].apply(
        lambda v: coerce_numeric(v) if coerce_numeric(v) is not None else -1.0
    )
    merged_for_csv.sort_values(by="__score_sort", ascending=False, inplace=True)
    merged_for_csv.drop(columns=["__score_sort"], inplace=True)

    merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
    merged_for_csv["date"] = merged_for_csv["date"].dt.strftime("%Y-%m-%d")

    final_df_csv = merged_for_csv[out_cols].copy()
    final_df_csv.to_csv("gradient_predictions.csv", index=False)

    final_df = merged[out_cols].copy()

    # 8) Build gradient_predictions.txt

    # Bins for historical reference
    test_bins = [
      {"low":0.0,"high":0.1,"win_rate":0.12},
      {"low":0.1,"high":0.2,"win_rate":0.24},
      {"low":0.2,"high":0.3,"win_rate":0.33},
      {"low":0.3,"high":0.4,"win_rate":0.40},
      {"low":0.4,"high":0.5,"win_rate":0.49},
      {"low":0.5,"high":0.6,"win_rate":0.58},
      {"low":0.6,"high":0.7,"win_rate":0.65},
      {"low":0.7,"high":0.8,"win_rate":0.72},
      {"low":0.8,"high":0.9,"win_rate":0.81},
      {"low":0.9,"high":1.0,"win_rate":0.90},
    ]
    def find_bin(prob):
        for b in test_bins:
            if b["low"]<= prob < b["high"]:
                return (b["low"], b["high"], b["win_rate"])
        return (0.0,1.0,0.5)

    # Convert decimal probability -> American odds int
    def safe_prob_to_american(prob: float) -> int:
        """
        A safe wrapper around prob_to_american that checks for NaN or None
        to avoid ValueError. Returns 99999 if invalid.
        """
        if prob is None or not isinstance(prob, (float,int)) or math.isnan(prob):
            return 99999
        return prob_to_american(prob)

    final_df["date_dt"] = pd.to_datetime(final_df["date"], errors="coerce")
    def build_fight_key(row):
        f1 = row["fighter"]
        f2 = row["opponent"]
        d  = row["date_dt"]
        if pd.isna(d):
            return (min(f1,f2), max(f1,f2), "9999-12-31")
        else:
            return (min(f1,f2), max(f1,f2), d.strftime("%Y-%m-%d"))

    final_df["fight_key"] = final_df.apply(build_fight_key, axis=1)
    unique_dates = sorted(final_df["date_dt"].dropna().unique())

    line_sep = "=" * 70
    line_sub = "-" * 70

    text_lines=[]
    with open("gradient_predictions.txt","w") as f:
        if not unique_dates:
            text_lines.append("No upcoming fight dates found => no predictions.\n")
        else:
            for d in unique_dates:
                d_str = d.strftime("%Y-%m-%d")
                # big event header
                text_lines.append(line_sep+"\n")
                text_lines.append(f"*******Event Date: {d_str}*******\n")
                text_lines.append(line_sep+"\n")

                df_event = final_df[final_df["date_dt"]==d].copy()
                fight_keys = df_event["fight_key"].unique()

                for fk in fight_keys:
                    text_lines.append(line_sub+"\n")
                    fA, fB, _ = fk
                    text_lines.append(f"FIGHT: {fA} vs. {fB}\n")
                    text_lines.append(line_sub+"\n")

                    # We want BOTH perspectives: rowA => (fighter=fA,opponent=fB)
                    # rowB => (fighter=fB,opponent=fA)
                    rowA = df_event[(df_event["fighter"]==fA)&(df_event["opponent"]==fB)]
                    rowB = df_event[(df_event["fighter"]==fB)&(df_event["opponent"]==fA)]

                    # If we can't find either perspective => skip or show error
                    if rowA.empty and rowB.empty:
                        text_lines.append(f"(ERROR) No data for {fA} vs. {fB}\n\n")
                        continue

                    # If aggregator missing in both => skip
                    if (rowA.empty or rowA.iloc[0]["final_prediction_score"]=="nef") and \
                       (rowB.empty or rowB.iloc[0]["final_prediction_score"]=="nef"):
                        text_lines.append("(ALERT) final_prediction_score=nef => aggregator missing data.\n\n")
                        continue

                    # read aggregator
                    scoreA = None
                    if not rowA.empty:
                        sA = rowA.iloc[0]["final_prediction_score"]
                        if sA!="nef":
                            try: scoreA = float(sA)
                            except: scoreA=None

                    scoreB = None
                    if not rowB.empty:
                        sB = rowB.iloc[0]["final_prediction_score"]
                        if sB!="nef":
                            try: scoreB=float(sB)
                            except: scoreB=None

                    if (scoreA is None) and (scoreB is None):
                        text_lines.append("(ALERT) final_prediction_score=nef => aggregator missing data.\n\n")
                        continue

                    chosenRow = None
                    chosenScore = None
                    chosenFighter = None
                    # aggregator logic
                    if (scoreA is not None) and (scoreB is not None):
                        if scoreA>0.5 and scoreB>0.5:
                            text_lines.append("(ERROR) Both sides aggregator>0.5 => conflict.\n\n")
                            continue
                        if scoreA<0.5 and scoreB<0.5:
                            text_lines.append("(ERROR) Both sides aggregator<0.5 => conflict.\n\n")
                            continue
                        if scoreA==0.5 or scoreB==0.5:
                            text_lines.append("(ERROR) aggregator=0.5 => conflict.\n\n")
                            continue
                        if scoreA>0.5:
                            chosenRow = rowA.iloc[0]
                            chosenScore = scoreA
                            chosenFighter = fA
                        elif scoreB>0.5:
                            chosenRow = rowB.iloc[0]
                            chosenScore = scoreB
                            chosenFighter = fB
                        else:
                            text_lines.append("(ERROR) aggregator => no valid scenario.\n\n")
                            continue
                    elif (scoreA is not None):
                        # only rowA aggregator
                        if scoreA>0.5:
                            chosenRow = rowA.iloc[0]
                            chosenScore = scoreA
                            chosenFighter = fA
                        elif scoreA<0.5:
                            text_lines.append("(ERROR) aggregator => single side < 0.5 => cannot confirm other side.\n\n")
                            continue
                        else:
                            text_lines.append("(ERROR) aggregator=0.5 => conflict.\n\n")
                            continue
                    elif (scoreB is not None):
                        # only rowB aggregator
                        if scoreB>0.5:
                            chosenRow = rowB.iloc[0]
                            chosenScore = scoreB
                            chosenFighter = fB
                        elif scoreB<0.5:
                            text_lines.append("(ERROR) aggregator => single side < 0.5 => cannot confirm other side.\n\n")
                            continue
                        else:
                            text_lines.append("(ERROR) aggregator=0.5 => conflict.\n\n")
                            continue
                    else:
                        text_lines.append("(ALERT) final_prediction_score=nef => aggregator missing data.\n\n")
                        continue

                    if chosenRow is None:
                        continue

                    # aggregator prob => chosenScore
                    scenario_used = pick_scenario(chosenRow)
                    binL, binH, binRate = find_bin(chosenScore)
                    historical_rate = binRate * 100.0
                    aggregator_odds_int = safe_prob_to_american(chosenScore)
                    aggregator_odds_str = format_american(aggregator_odds_int)

                    text_lines.append(
                        f"{chosenFighter} win probability (model): {chosenScore*100:.2f}%\n"
                    )
                    text_lines.append(
                        f"Break-even implied probability: {chosenScore*100:.2f}% -> fair odds ≈ {aggregator_odds_str} (American).\n"
                    )
                    if aggregator_odds_int not in (99999, -99999):
                        if aggregator_odds_int < 0:
                            text_lines.append(
                                f"For favorites, look for sportsbook odds less negative than {aggregator_odds_str} to keep a positive edge.\n"
                            )
                        else:
                            text_lines.append(
                                f"For underdogs, look for sportsbook odds more positive than {aggregator_odds_str} to keep a positive edge.\n"
                            )
                    else:
                        text_lines.append("Fair-odds conversion unavailable (probability too extreme).\n")

                    text_lines.append(
                        f"Historical calibration: fights in the {binL:.2f}-{binH:.2f} bin have won {historical_rate:.2f}% of the time.\n"
                    )

                    ci_map = compute_confidence_intervals(chosenScore, scenario_used, scenario_sample_sizes)
                    if ci_map:
                        text_lines.append("Confidence intervals for the true win probability:\n")
                        for label in ["90", "95", "99"]:
                            lo, hi = ci_map[label]
                            text_lines.append(f"   {label}% CI: {lo*100:.2f}% – {hi*100:.2f}%\n")
                    else:
                        text_lines.append("Confidence intervals unavailable (insufficient scenario history).\n")

                    # Elo snapshot & interpretation
                    other_name = chosenRow["opponent"] if chosenRow["fighter"] == chosenFighter else chosenRow["fighter"]
                    elo_chosen = current_elos.get(chosenFighter)
                    elo_other = current_elos.get(other_name)
                    fights_chosen = fight_counts.get(chosenFighter, 0)
                    fights_other = fight_counts.get(other_name, 0)

                    if elo_chosen is not None and elo_other is not None:
                        elo_diff = elo_chosen - elo_other
                        elo_prob = elo_win_probability(elo_chosen, elo_other)
                        text_lines.append(
                            f"Elo ratings: {chosenFighter} {elo_chosen:.2f} vs {other_name} {elo_other:.2f} (Δ = {elo_diff:+.2f}).\n"
                        )
                        text_lines.append(
                            f"Elo-implied win probability: {elo_prob*100:.2f}%\n"
                        )
                        elo_ci = compute_elo_confidence(elo_prob, fights_chosen, fights_other)
                        if elo_ci:
                            text_lines.append("Elo-based confidence range (historical Wilson intervals):\n")
                            for label in ["90", "95", "99"]:
                                lo, hi = elo_ci[label]
                                text_lines.append(f"   {label}% CI: {lo*100:.2f}% – {hi*100:.2f}%\n")
                        else:
                            text_lines.append("Elo-based confidence range unavailable (insufficient fight history).\n")
                    else:
                        text_lines.append("Elo snapshot unavailable for one or both fighters.\n")

                    text_lines.append("\n")

                    # Additional Model Scores
                    text_lines.append("Additional Model Scores:\n")
                    col_map = [
                        ("Base logistic","base_logistic_score"),
                        ("Style matchup","style_matchup_score"),
                        ("MovingAvg3","moving_avg_3_score"),
                        ("MovingAvg5","moving_avg_5_score"),
                        ("MovingAvg7","moving_avg_7_score"),
                        ("MovingAvg10","moving_avg_10_score"),
                        ("GradientBoost","gradient_boost_score"),
                        ("MLP","multi_layer_perceptron_score"),
                    ]
                    for lbl, cc in col_map:
                        val = chosenRow.get(cc,"nef")
                        text_lines.append(f"   {lbl} => {val}\n")

                    text_lines.append("\n")

        for ln in text_lines:
            f.write(ln)

    # 9) Build best_fights.txt ranked by consensus
    best_entries = []
    for _, row in merged_for_csv.iterrows():
        prob = coerce_numeric(row.get("final_prediction_score"))
        if prob is None:
            continue
        agreements, total_signals, elo_diff = agreement_score(row, current_elos)
        if elo_diff is None or elo_diff <= -20:
            continue

        fighter_name = row["fighter"]
        opponent_name = row["opponent"]
        elo_chosen = current_elos.get(fighter_name)
        elo_opponent = current_elos.get(opponent_name)
        if elo_chosen is None or elo_opponent is None:
            continue

        bucket = bucket_by_probability(prob)

        fights_chosen = fight_counts.get(fighter_name, 0)
        fights_opponent = fight_counts.get(opponent_name, 0)
        elo_prob = elo_win_probability(elo_chosen, elo_opponent)
        elo_ci = compute_elo_confidence(elo_prob, fights_chosen, fights_opponent)

        model_score_map = [
            ("Base logistic", 'base_logistic_score'),
            ("Style matchup", 'style_matchup_score'),
            ("MovingAvg3", 'moving_avg_3_score'),
            ("MovingAvg5", 'moving_avg_5_score'),
            ("MovingAvg7", 'moving_avg_7_score'),
            ("MovingAvg10", 'moving_avg_10_score'),
            ("GradientBoost", 'gradient_boost_score'),
            ("MLP", 'multi_layer_perceptron_score'),
        ]
        model_scores = []
        for label, col in model_score_map:
            val = coerce_numeric(row.get(col))
            model_scores.append((label, val))

        best_entries.append({
            "agreements": agreements,
            "total": total_signals,
            "bucket": bucket,
            "bucket_rank": BUCKET_ORDER.get(bucket, -1),
            "elo_diff": elo_diff,
            "prob": prob,
            "fighter": fighter_name,
            "opponent": opponent_name,
            "date": row["date"],
            "elo_chosen": elo_chosen,
            "elo_opponent": elo_opponent,
            "elo_prob": elo_prob,
            "elo_ci": elo_ci,
            "model_scores": model_scores,
            "fights_chosen": fights_chosen,
            "fights_opponent": fights_opponent,
        })

    best_entries.sort(
        key=lambda x: (
            x["agreements"],
            x["bucket_rank"],
            x["elo_diff"],
            x["prob"],
        ),
        reverse=True,
    )

    def format_model_line(label, value):
        if value is None:
            return f"      [ ] {label}: NEF"
        percent = value * 100.0
        status = "✓" if value >= 0.5 else "✗"
        implied = format_american(prob_to_american_safely(value))
        return f"      [{status}] {label}: {percent:.2f}% (implied odds {implied})"

    def prob_to_american_safely(prob):
        if prob is None:
            return 99999
        return prob_to_american(prob)

    with open("best_fights.txt", "w") as bf:
        if not best_entries:
            bf.write("No fights available for ranking.\n")
        else:
            bf.write("Top fights ranked by model consensus and Elo support:\n\n")
            for idx, entry in enumerate(best_entries, start=1):
                bf.write(f"{idx}. {entry['fighter']} vs {entry['opponent']} — {entry['date']}\n")
                implied_final = format_american(prob_to_american_safely(entry['prob']))
                bf.write(
                    f"   Model win probability: {entry['prob']*100:.2f}% (bucket {entry['bucket']}), implied odds {implied_final}\n"
                )
                bf.write(
                    f"   Consensus: {entry['agreements']}/{entry['total']} signals align\n"
                )
                bf.write("   Model scores:\n")
                for label, value in entry['model_scores']:
                    bf.write(format_model_line(label, value) + "\n")

                bf.write(
                    f"   Elo snapshot: {entry['fighter']} {entry['elo_chosen']:.2f} vs {entry['opponent']} {entry['elo_opponent']:.2f} (Δ {entry['elo_diff']:+.2f})\n"
                )
                implied_elo = format_american(prob_to_american_safely(entry['elo_prob']))
                bf.write(
                    f"   Elo-implied win probability: {entry['elo_prob']*100:.2f}% (implied odds {implied_elo})\n"
                )
                bf.write(
                    f"   Fight counts considered: {entry['fighter']} {entry['fights_chosen']} vs {entry['opponent']} {entry['fights_opponent']}\n"
                )
                if entry['elo_ci']:
                    bf.write("   Elo confidence intervals:\n")
                    for label in ["90", "95", "99"]:
                        lo, hi = entry['elo_ci'].get(label, (None, None))
                        if lo is None:
                            continue
                        bf.write(f"      {label}%: {lo*100:.2f}% – {hi*100:.2f}%\n")
                bf.write("\n")

    print("\nDone. Created these files + debug:\n")
    print(" - predictions_data.csv (used by smaller scripts)")
    print(" - gradient_predictions.csv (final aggregator columns)")
    print(" - gradient_predictions.txt (text-based summary)")
    print(" - best_fights.txt (ranked betting opportunities)")
    print(" - debugging.txt\n")


if __name__=="__main__":
    main()
