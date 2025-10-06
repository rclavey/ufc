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
import time
import ssl
import math
import re
import logging
import datetime
import requests
import numpy as np
import pandas as pd
from lxml import html
from difflib import SequenceMatcher
import pickle  # We'll load each scenario's model + used_cols from a single .pkl

# TEMPORARY MEASURE if SSL issues:
ssl._create_default_https_context = ssl._create_unverified_context

# BFS scraping with Selenium
import undetected_chromedriver as uc
from selenium_stealth import stealth
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import lxml.html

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


################################################################
# BFS In-memory scraper
################################################################
class InlineBestFightOddsScraper:
    """
    We'll do BFS searching in memory, returning a DataFrame with:
      fighter_lower, date, opponent_lower,
      odds_probability, opponent_odds_probability

    We specifically parse the opening odds from:
      /html/body/div[3]/div/div[1]/div/div[2]/div/div/table/tbody/tr[2]/td[1]/span  (fighter)
      /html/body/div[3]/div/div[1]/div/div[2]/div/div/table/tbody/tr[3]/td[1]/span  (opponent)
    Then we add reversed rows so merges handle (opponent->fighter).
    """
    def __init__(self, upcoming_df):
        self.df = upcoming_df.copy()

        # Overwrite debugging file for BFS logs
        with open(DEBUG_FILE,"w") as dbg:
            dbg.write("=== BFS Debug Log ===\n")
            dbg.write(f"Init with upcoming fights:\n{self.df}\n")

        opts = uc.ChromeOptions()
        opts.add_argument("--no-sandbox")
        opts.add_argument("--disable-gpu")
        opts.add_argument("--disable-dev-shm-usage")

        user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/112.0.5615.137 Safari/537.36"
        )
        opts.add_argument(f"user-agent={user_agent}")

        self.driver = uc.Chrome(options=opts)
        self.driver.set_page_load_timeout(30)
        stealth(
            self.driver,
            languages=["en-US","en"],
            vendor="Google Inc.",
            platform="Win32",
            webgl_vendor="Intel Inc.",
            renderer="Intel Iris OpenGL Engine",
            fix_hairline=True,
        )

    def __del__(self):
        try:
            self.driver.quit()
        except:
            pass

    def run(self):
        self.df["fighter_lower"]  = self.df["fighter"].str.lower().str.strip()
        self.df["opponent_lower"] = self.df["opponent"].str.lower().str.strip()

        BFS_rows = []
        visited = set()

        for _, row in self.df.iterrows():
            f_name = row["fighter_lower"]
            if f_name in visited:
                continue
            visited.add(f_name)

            debug_log(f"\n[BFS Searching for => {f_name}]")
            search_url = f"https://www.bestfightodds.com/search?query={f_name}"
            self.driver.get(search_url)
            time.sleep(2)

            page_html = self.driver.page_source
            if "No matching fighters or events found" in page_html:
                debug_log(f"No BFS match => skipping {f_name}")
                continue

            # If not direct => try link
            cur_url = self.driver.current_url
            if ("/fighters/" not in cur_url) or ("Showing results for search query" in page_html):
                try:
                    table_elem = WebDriverWait(self.driver, 5).until(
                        EC.presence_of_element_located((By.XPATH,"//table[@class='content-list']"))
                    )
                    link_elems = table_elem.find_elements(By.XPATH,".//tr/td/a")
                    if link_elems:
                        link_elems[0].click()
                        time.sleep(1)
                except:
                    debug_log(f"No BFS link => skip fighter {f_name}")
                    continue

            # parse xpaths
            try:
                f_span = WebDriverWait(self.driver, 5).until(
                    EC.presence_of_element_located(
                        (By.XPATH, "/html/body/div[3]/div/div[1]/div/div[2]/div/div/table/tbody/tr[2]/td[1]/span")
                    )
                )
                o_span = WebDriverWait(self.driver, 5).until(
                    EC.presence_of_element_located(
                        (By.XPATH, "/html/body/div[3]/div/div[1]/div/div[2]/div/div/table/tbody/tr[3]/td[1]/span")
                    )
                )
                f_odds_str = f_span.text.strip()
                o_odds_str = o_span.text.strip()

                debug_log(f" XPATH => first_fighter_odds='{f_odds_str}', second_fighter_odds='{o_odds_str}'")

                f_val = int(f_odds_str)
                o_val = int(o_odds_str)
                f_prob = american_odds_to_probability(f_val)  # decimal 0..1
                o_prob = american_odds_to_probability(o_val)

                debug_log(f" => parsed fighterOdds={f_val}, oppOdds={o_val} => fighterProb={f_prob:.4f}, oppProb={o_prob:.4f}")

            except:
                debug_log(f"Cannot parse BFS xpaths => skip {f_name}")
                continue

            # attach BFS odds for all upcoming fights with fighter_lower==f_name
            sub_df = self.df[self.df["fighter_lower"]==f_name].copy()
            for _, subrow in sub_df.iterrows():
                BFS_rows.append({
                    "fighter_lower":   f_name,
                    "date":            str(subrow["date"].date()),
                    "opponent_lower":  subrow["opponent_lower"],
                    "odds_probability":       round(f_prob,4),
                    "opponent_odds_probability": round(o_prob,4)
                })
                # reversed
                BFS_rows.append({
                    "fighter_lower":   subrow["opponent_lower"],
                    "date":            str(subrow["date"].date()),
                    "opponent_lower":  f_name,
                    "odds_probability":       round(o_prob,4),
                    "opponent_odds_probability": round(f_prob,4)
                })

        if not BFS_rows:
            return pd.DataFrame()
        return pd.DataFrame(BFS_rows)


################################################################
# Step A: fetch_upcoming_fights
################################################################
def fetch_upcoming_fights():
    debug_log("[fetch_upcoming_fights] Checking UFCStats...")

    url = "http://www.ufcstats.com/statistics/events/upcoming"
    resp = requests.get(url)
    tree = html.fromstring(resp.content)
    event_links = tree.xpath('/html/body/section/div/div/div/div[2]/div/table/tbody/tr/td[1]/i/a/@href')

    debug_log(f"Found event_links => {event_links}")

    if not event_links:
        print("No upcoming events found (no event links).")
        debug_log("No upcoming events => returning []")
        return []

    upcoming_fights = []
    for evt_url in event_links:
        eresp = requests.get(evt_url)
        etree = html.fromstring(eresp.content)

        debug_log("\n--- HTML for event link ---")
        debug_log(eresp.text[:3000] + "...")
        debug_log("--- End HTML ---")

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

        fight_rows = etree.xpath('/html/body/section/div/div/table/tbody/tr')
        debug_log(f"Fight Rows => {len(fight_rows)} for {evt_url}")

        for row in fight_rows:
            f1_el = row.xpath('./td[2]/p[1]/a')
            f2_el = row.xpath('./td[2]/p[2]/a')
            if not f1_el or not f2_el:
                continue

            fighter_one_name = f1_el[0].text.strip()
            fighter_two_name = f2_el[0].text.strip()
            upcoming_fights.append({
                "fighter": fighter_one_name,
                "opponent": fighter_two_name,
                "date": e_dt
            })



    debug_log(f"[fetch_upcoming_fights] final =>\n{upcoming_fights}")
    return upcoming_fights


################################################################
# Step B: BFS in memory
################################################################
def scrape_odds_for_upcoming(upcoming_fights):
    debug_log("\n[scrape_odds_for_upcoming] Starting BFS...")
    if not upcoming_fights:
        return pd.DataFrame()

    df_up = pd.DataFrame(upcoming_fights)
    scraper = InlineBestFightOddsScraper(df_up)
    bfs_final = scraper.run()

    if bfs_final.empty:
        print("[WARN] BFS returned empty (no odds found).")
        debug_log("BFS => empty.")
    else:
        debug_log(f"\nBFS results =>\n{bfs_final}")

    return bfs_final


################################################################
# Step C: run model scripts in predictions mode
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
    if not upcoming_fights:
        with open("gradient_predictions.txt","w") as f:
            f.write("No upcoming fights found.\n")
        print("[WARN] No upcoming fights => done.")
        return

    # 3) BFS => parse odds
    bfs_df = scrape_odds_for_upcoming(upcoming_fights)

    # 4) Create predictions_data.csv
    df_pred = pd.DataFrame(upcoming_fights)
    df_pred["date"] = pd.to_datetime(df_pred["date"], errors="coerce")
    df_pred["winner"] = 0  # unknown
    df_pred.to_csv("predictions_data.csv", index=False)

    # 5) Build fights_to_predict + keyset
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

    # 6) Run scripts => each updates predictions_data.csv
    run_all_scoring_scripts(fights_to_predict)

    # 7) read final predictions_data.csv => BFS => aggregator
    final_pred = pd.read_csv("predictions_data.csv")
    final_pred["date"] = pd.to_datetime(final_pred["date"], errors="coerce")

    if not bfs_df.empty:
        bfs_df["date"] = pd.to_datetime(bfs_df["date"], errors="coerce")
        final_pred["fighter_lower"]  = final_pred["fighter"].str.lower().str.strip()
        final_pred["opponent_lower"] = final_pred["opponent"].str.lower().str.strip()

        merged = pd.merge(
            final_pred,
            bfs_df,
            on=["fighter_lower","date","opponent_lower"],
            how="left"
        )
        merged.drop(columns=["fighter_lower","opponent_lower"], inplace=True, errors="ignore")
    else:
        merged = final_pred.copy()
        merged["odds_probability"] = np.nan
        merged["opponent_odds_probability"] = np.nan

    def mk_key(r):
        dt_s = r["date"].strftime("%Y-%m-%d") if pd.notna(r["date"]) else "2024-01-01"
        return (r["fighter"], r["opponent"], dt_s)

    merged["_key"] = merged.apply(mk_key, axis=1)
    merged = merged[merged["_key"].isin(keyset)].copy()
    merged.drop(columns=["_key"], inplace=True, errors="ignore")

    # 8) Load scenario .pkl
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
        if row.get("moving_avg_10_score","nef") != "nef":
            return "over10"
        elif row.get("moving_avg_7_score","nef") != "nef":
            return "7to10"
        elif row.get("moving_avg_5_score","nef") != "nef":
            return "5to7"
        elif row.get("moving_avg_3_score","nef") != "nef":
            return "3to5"
        return None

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
            val = row.get(c,"nef")
            if val=="nef":
                return "nef"
            try:
                val=float(val)
            except:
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
        "odds_probability","opponent_odds_probability",
        "final_prediction_score"
    ]
    for c in out_cols:
        if c not in merged.columns:
            merged[c] = "nef"

    merged.sort_values(by=["date","fighter","opponent"],ignore_index=True,inplace=True)
    merged["date"] = merged["date"].dt.strftime("%Y-%m-%d")
    final_df = merged[out_cols].copy()
    final_df.to_csv("gradient_predictions.csv", index=False)

    # 9) Build gradient_predictions.txt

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
                    binL, binH, binRate = find_bin(chosenScore)
                    binRate *= 100.0
                    # aggregator American
                    aggregator_odds = safe_prob_to_american(chosenScore)

                    text_lines.append(
                      f"{chosenFighter} is predicted to win with probability {chosenScore*100:.2f}% "
                      f"which would mean odds of {aggregator_odds} or higher would be a favorable bet.\n"
                    )
                    text_lines.append(
                      f"Historically, the {binL:.2f}-{binH:.2f} bin wins {binRate:.2f}% of the time, "
                      f"using this as the probability of a win, the favorable betting odds would be "
                      f"{safe_prob_to_american(binRate/100.0)} or higher.\n\n"
                    )

                    # BFS lines
                    od1 = chosenRow.get("odds_probability","nef")
                    od2 = chosenRow.get("opponent_odds_probability","nef")

                    # If BFS is missing => skip BFS lines
                    if od1=="nef" or od2=="nef":
                        pass  # BFS missing => no lines
                    else:
                        # Convert them to float, then to american
                        try:
                            chosen_prob = float(od1)
                            opp_prob    = float(od2)
                        except:
                            chosen_prob = np.nan
                            opp_prob    = np.nan

                        # figure out which BFS prob belongs to chosenFighter
                        if chosenRow["fighter"]==chosenFighter:
                            chosen_name     = chosenRow["fighter"]
                            other_name      = chosenRow["opponent"]
                            chosen_bfs_prob = chosen_prob
                            other_bfs_prob  = opp_prob
                        else:
                            chosen_name     = chosenRow["opponent"]
                            other_name      = chosenRow["fighter"]
                            chosen_bfs_prob = opp_prob
                            other_bfs_prob  = chosen_prob

                        chosen_bfs_amer = safe_prob_to_american(chosen_bfs_prob)
                        other_bfs_amer  = safe_prob_to_american(other_bfs_prob)

                        if math.isnan(chosen_bfs_prob):
                            chosen_bfs_prob_pct = 0.0
                        else:
                            chosen_bfs_prob_pct = chosen_bfs_prob*100.0
                        if math.isnan(other_bfs_prob):
                            other_bfs_prob_pct = 0.0
                        else:
                            other_bfs_prob_pct  = other_bfs_prob*100.0

                        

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

    print("\nDone. Created these files + debug:\n")
    print(" - predictions_data.csv (used by smaller scripts)")
    print(" - gradient_predictions.csv (final aggregator columns)")
    print(" - gradient_predictions.txt (text-based summary)")
    print(" - debugging.txt\n")


if __name__=="__main__":
    main()
