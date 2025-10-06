import os
import requests
from lxml import html
import pandas as pd
import numpy as np
import datetime
import warnings
import math
import pickle
import master_logistic  
import statsmodels.api as sm

from base_logistic import main as base_main
from style_score import main as style_main
from moving_average_logistic import main as moving_main
from gradient_boosting import main as gb_main
from multi_layer_perceptron import main as mlp_main

warnings.filterwarnings('ignore', category=FutureWarning)

def normal_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def scenario_model_name(min_fights):
    if min_fights >= 10:
        return "over 10 algorithm"
    elif min_fights >= 7:
        return "7to10 scenario model"
    elif min_fights >= 5:
        return "5to7 scenario model"
    elif min_fights >= 3:
        return "3to5 scenario model"
    else:
        return "no scenario model"

def compute_confidence_and_interval(p, se=0.02, favored=True):
    if favored:
        z = (p - 0.51)/se
    else:
        z = (0.49 - p)/se
    confidence = normal_cdf(z)*100
    z_99 = 2.575
    lower = p - z_99*se
    upper = p + z_99*se
    lower = max(0, min(1, lower))
    upper = max(0, min(1, upper))
    return confidence, lower, upper

def compute_break_even_odds(p):
    if p >= 0.5:
        return -100*(p/(1-p))
    else:
        return 100*((1-p)/p)

def load_scenario_models():
    models = {}
    scenario_files = {
        '3to5': "models/master_3to5.pkl",
        '5to7': "models/master_5to7.pkl",
        '7to10': "models/master_7to10.pkl",
        'over10': "models/master_over10.pkl"
    }
    for sc, path in scenario_files.items():
        if os.path.exists(path):
            with open(path,"rb") as f:
                models[sc] = pickle.load(f) # (model, cols)
        else:
            models[sc] = None
    return models

def load_bin_win_rates():
    bin_win_rates = {}
    master_model_file = "model_data/master_model.txt"
    if not os.path.exists(master_model_file):
        raise FileNotFoundError("master_model.txt not found, cannot load binning results.")

    with open(master_model_file, "r") as f:
        lines = f.readlines()

    start_idx = -1
    for i, line in enumerate(lines):
        if "Binning results (Master Model):" in line:
            start_idx = i+1
            break

    if start_idx == -1:
        raise ValueError("Binning results (Master Model): section not found in master_model.txt.")

    bins = np.arange(0.0,1.1,0.1)
    for i in range(10):
        line_idx = start_idx + i
        if line_idx>=len(lines):
            break
        line = lines[line_idx].strip()
        if line.startswith("Bin"):
            parts = line.split(":")
            if len(parts)<2:
                continue
            bin_part = parts[0].strip()
            val_part = parts[1].strip()
            bin_range = bin_part.replace("Bin","").strip()
            low_str,high_str = bin_range.split("-")
            low = float(low_str)
            high = float(high_str)
            if "No data" in val_part:
                perc = 0.50
            else:
                percent_str = val_part.split("%")[0].strip()
                try:
                    perc = float(percent_str)/100.0
                except:
                    perc = 0.50
            bin_win_rates[(low,high)] = perc

    for i in range(len(bins)-1):
        low=bins[i]
        high=bins[i+1]
        if (low,high) not in bin_win_rates:
            bin_win_rates[(low,high)] = 0.50

    return bin_win_rates

def load_scenario_coefficients(scenario_key):
    # scenario_key matches in {'3to5','5to7','7to10','over10'}
    file_path = f"model_data/master_model_{scenario_key}.txt"
    if not os.path.exists(file_path):
        return None
    # Parse the coefficients from the summary
    # We know lines have something like:
    # const                    -6.6093 ...
    # We'll extract them between the "coef    std err" and "========"
    with open(file_path,"r") as f:
        lines = f.readlines()

    start = -1
    end = -1
    for i,l in enumerate(lines):
        if "coef    std err" in l:
            start = i+1
        if "========" in l and start!=-1 and end==-1:
            end = i
            break

    if start==-1:
        return None
    if end==-1:
        # maybe the table ends at end of file
        end = len(lines)

    coeffs = {}
    for i in range(start,end):
        line = lines[i].strip()
        if not line:
            continue
        # Format: name   coef   std err ...
        parts = line.split()
        # first column: var name, next is coef
        var_name = parts[0]
        if var_name.startswith('const') or var_name.startswith('base_logistic_score') or var_name.startswith('style_matchup_score') or var_name.startswith('moving_avg_3_score') or var_name.startswith('moving_avg_5_score') or var_name.startswith('moving_avg_7_score') or var_name.startswith('moving_avg_10_score') or var_name.startswith('gradient_boost_score'):
            try:
                coef_val = float(parts[1])
                coeffs[var_name] = coef_val
            except:
                pass
    return coeffs

def main():
    url = "http://www.ufcstats.com/statistics/events/upcoming"
    resp = requests.get(url)
    tree = html.fromstring(resp.content)
    event_links = tree.xpath('/html/body/section/div/div/div/div[2]/div/table/tbody/tr/td[1]/i/a/@href')

    if not event_links:
        with open("predictions_output.txt", "w") as f:
            f.write("No upcoming events found.\n")
        print("No upcoming events found.")
        return

    upcoming_fights = []
    for event_url in event_links:
        resp_event = requests.get(event_url)
        tree_event = html.fromstring(resp_event.content)
        date_nodes = tree_event.xpath('//li[@class="b-list__box-list-item"]/text()')
        event_date_str = None
        for line in date_nodes:
            line = line.strip()
            if line.lower().startswith('date:'):
                event_date_str = line.replace('Date:', '').strip()
                break
        if event_date_str is None:
            event_date_str = datetime.datetime.today().strftime("%Y-%m-%d")
        try:
            event_date = pd.to_datetime(event_date_str)
        except:
            event_date = pd.to_datetime("today")

        fight_rows = tree_event.xpath('/html/body/section/div/div/table/tbody/tr')
        for i, row in enumerate(fight_rows, start=1):
            f1_el = row.xpath('./td[2]/p[1]/a')
            f2_el = row.xpath('./td[2]/p[2]/a')
            if not f1_el or not f2_el:
                continue
            fighter_one_name = f1_el[0].text.strip()
            fighter_two_name = f2_el[0].text.strip()
            upcoming_fights.append({
                'fighter': fighter_one_name,
                'opponent': fighter_two_name,
                'date': event_date
            })

    if not upcoming_fights:
        with open("predictions_output.txt", "w") as f:
            f.write("No upcoming events found.\n")
        print("No upcoming events found.")
        return

    fight_order = {}
    for i, fight in enumerate(upcoming_fights):
        fs = min(fight['fighter'], fight['opponent'])
        op = max(fight['fighter'], fight['opponent'])
        d_str = fight['date'].strftime("%Y-%m-%d")
        fight_key = (fs, op, d_str)
        fight_order[fight_key] = i

    fights_to_predict = []
    for fight in upcoming_fights:
        d_str = fight['date'].strftime("%Y-%m-%d")
        fights_to_predict.append({
            'fighter': fight['fighter'],
            'opponent': fight['opponent'],
            'date': d_str
        })
        fights_to_predict.append({
            'fighter': fight['opponent'],
            'opponent': fight['fighter'],
            'date': d_str
        })

    # Run all the predictions (including multi_layer_perceptron)
    base_main(True, fights_to_predict)
    style_main(True, fights_to_predict)
    moving_main(True, fights_to_predict)
    gb_main(True, fights_to_predict)
    mlp_main(True, fights_to_predict)
    
    if not os.path.exists("predictions_data.csv"):
        with open("predictions_output.txt", "w") as f:
            f.write("predictions_data.csv not found after pipeline.\n")
        print("predictions_data.csv not found.")
        return

    pred_data = pd.read_csv("predictions_data.csv")
    if 'date' in pred_data.columns and pred_data['date'].dtype == 'object':
        pred_data['date'] = pd.to_datetime(pred_data['date'], errors='coerce')

    for col in ['date_str', 'is_predicted_fight']:
        if col in pred_data.columns:
            pred_data.drop(columns=[col], inplace=True)

    pred_data.replace('nef', np.nan, inplace=True)

    f2p_set = set((f['fighter'], f['opponent'], f['date']) for f in fights_to_predict)
    pred_data['date_str'] = pred_data['date'].dt.strftime("%Y-%m-%d")
    pred_data = pred_data[pred_data.apply(lambda r: (r['fighter'], r['opponent'], r['date_str']) in f2p_set, axis=1)].copy()
    pred_data.drop(columns=['date_str'], inplace=True)
    pred_data.to_csv("predictions_data.csv", index=False)

    if not os.path.exists("cumulative.csv"):
        with open("predictions_output.txt", "w") as f:
            f.write("cumulative.csv not found.\n")
        print("cumulative.csv not found.")
        return

    cum_df = pd.read_csv("cumulative.csv")
    if 'date' in cum_df.columns and cum_df['date'].dtype == 'object':
        cum_df['date'] = pd.to_datetime(cum_df['date'], errors='coerce')
    fighter_counts = cum_df['fighter'].value_counts().to_dict()

    pred_data['fight_key'] = pred_data.apply(lambda row: (min(row['fighter'], row['opponent']),
                                                          max(row['fighter'], row['opponent']),
                                                          row['date'].strftime("%Y-%m-%d")), axis=1)
    grouped = pred_data.groupby('fight_key')
    group_list = [(gkey, gdf) for gkey, gdf in grouped]
    group_list.sort(key=lambda x: fight_order.get(x[0], 999999))

    scenario_models = load_scenario_models()
    bin_win_rates = load_bin_win_rates()
    bins = np.arange(0.0,1.1,0.1)

    output_lines = []
    for gkey, gdf in group_list:
        rows = gdf.to_dict('records')
        if len(rows) != 2:
            output_lines.append("==========================================================================================================\n")
            output_lines.append(f"Fight: {gkey[0]} vs {gkey[1]} on {gkey[2]}\n")
            output_lines.append("Error: Did not find exactly two perspectives for this fight.\n\n")
            continue

        f1 = rows[0]['fighter']
        o1 = rows[0]['opponent']
        fight_date = rows[0]['date']

        f_fights = cum_df[(cum_df['fighter']==f1) & (cum_df['date']<fight_date)]
        fighter_fight_count = f_fights.shape[0]
        o_fights = cum_df[(cum_df['fighter']==o1) & (cum_df['date']<fight_date)]
        opponent_fight_count = o_fights.shape[0]

        min_fights = min(fighter_fight_count, opponent_fight_count)

        if min_fights >= 10 and scenario_models['over10'] is not None:
            scenario_model, scenario_cols = scenario_models['over10']
            scenario_key = 'over10'
        elif min_fights >= 7 and scenario_models['7to10'] is not None:
            scenario_model, scenario_cols = scenario_models['7to10']
            scenario_key = '7to10'
        elif min_fights >= 5 and scenario_models['5to7'] is not None:
            scenario_model, scenario_cols = scenario_models['5to7']
            scenario_key = '5to7'
        elif min_fights >= 3 and scenario_models['3to5'] is not None:
            scenario_model, scenario_cols = scenario_models['3to5']
            scenario_key = '3to5'
        else:
            scenario_model, scenario_cols = None, None
            scenario_key = None

        results = []
        for r in rows:
            if scenario_model is not None and scenario_cols is not None:
                row_values = []
                for c in scenario_cols:
                    if c=='const':
                        continue
                    val = r.get(c, np.nan)
                    if pd.isna(val):
                        val = np.nan
                    else:
                        try:
                            val = float(val)
                        except:
                            val = np.nan
                    row_values.append(val)
                if any(pd.isna(row_values)):
                    p_val = 0.5
                else:
                    rowX = pd.DataFrame([row_values], columns=[cc for cc in scenario_cols if cc!='const'])
                    rowX = rowX.astype(float, errors='ignore')
                    rowX = sm.add_constant(rowX, has_constant='add')
                    pred = scenario_model.predict(rowX)
                    p_val = pred.iloc[0]
            else:
                p_val = 0.5

            perspective_result = 'winner' if p_val>0.5 else 'loser'
            results.append((r, p_val, perspective_result))

        res1 = results[0][2]
        res2 = results[1][2]

        if res1 == res2:
            output_lines.append("==========================================================================================================\n")
            f = results[0][0]['fighter']
            o = results[0][0]['opponent']
            date = results[0][0]['date']
            output_lines.append(f"Fight: {f} vs {o} on {date.date()}\n")
            if res1 == 'winner':
                output_lines.append("Error: Both perspectives predict their own fighter as the winner.\n\n")
            else:
                output_lines.append("Error: Both perspectives predict their own fighter as the loser.\n\n")
            continue

        if results[0][2] == 'winner':
            chosen = results[0]
        else:
            chosen = results[1]

        chosen_row, chosen_p, chosen_res = chosen
        f = chosen_row['fighter']
        o = chosen_row['opponent']
        winner = f if chosen_p>0.5 else o
        win_prob = chosen_p
        favored = True if chosen_p>0.5 else False
        threshold_desc = "≥0.51" if favored else "≤0.49"
        loser = o if winner==f else f

        base_score = chosen_row.get('base_logistic_score', 'nef')
        style_score_val = chosen_row.get('style_matchup_score', 'nef')
        ma_3 = chosen_row.get('moving_avg_3_score', 'nef')
        ma_5 = chosen_row.get('moving_avg_5_score', 'nef')
        ma_7 = chosen_row.get('moving_avg_7_score', 'nef')
        ma_10 = chosen_row.get('moving_avg_10_score', 'nef')
        gb_score = chosen_row.get('gradient_boost_score', 'nef')
        # Add retrieval of multi_layer_perceptron_score
        mlp_score = chosen_row.get('multi_layer_perceptron_score', 'nef')

        confidence, lower, upper = compute_confidence_and_interval(win_prob, se=0.02, favored=favored)
        winner_odds = compute_break_even_odds(win_prob)
        loser_odds = compute_break_even_odds(1 - win_prob)
        win_percent = win_prob * 100

        scenario_str = scenario_model_name(min_fights)

        f_count = fighter_fight_count
        o_count = opponent_fight_count

        bin_low, bin_high = 0.0, 1.0
        bins = np.arange(0.0,1.1,0.1)
        for i in range(len(bins)-1):
            if win_prob>=bins[i] and win_prob<bins[i+1]:
                bin_low = bins[i]
                bin_high = bins[i+1]
                break
        hist_rate = bin_win_rates.get((bin_low, bin_high), 0.50)
        hist_rate_percent = hist_rate*100

        hist_winner_odds = compute_break_even_odds(hist_rate)
        hist_loser_odds = compute_break_even_odds(1 - hist_rate)

        strict_odds = max(winner_odds, hist_winner_odds)

        output_lines.append("==========================================================================================================\n")
        output_lines.append(f"Fight: {f} vs {o}\n\n")

        # Section: Fighter Info
        output_lines.append("Fighter Information:\n")
        output_lines.append(f"- {f}: {f_count} previous fights\n")
        output_lines.append(f"- {o}: {o_count} previous fights\n\n")

        # Section: Scenario Used
        output_lines.append("Model Scenario Used:\n")
        output_lines.append(f"- Scenario: {scenario_str}\n\n")

        # Section: Prediction
        output_lines.append("Predicted Outcome:\n")
        output_lines.append(f"Predicted winner: {winner} with {win_percent:.2f}% probability.\n")
        output_lines.append(f"This probability falls into the {bin_low:.1f}-{bin_high:.1f} bin, where historically the win rate is {hist_rate_percent:.2f}%.\n\n")

        # Section: Confidence
        output_lines.append("Confidence Interval:\n")
        output_lines.append(f"There is a {confidence:.6f}% confidence that {winner}'s true probability of winning is {threshold_desc}.\n")
        output_lines.append(f"With 99% confidence, the true probability lies between {lower:.2f} and {upper:.2f}.\n\n")

        # Section: Betting Advice (Probability-Based)
        output_lines.append("American Betting Odds Translation:\n")
        output_lines.append(f"Probability Score-based break-even odds on {winner}: {winner_odds:.2f}. So if you find odds on {winner} better \n(higher) than {winner_odds:.2f}, this algorithm would indicate it is a favorable event to bet on.\n")

        # Section: Betting Advice (Historical Bin-Based)
        output_lines.append(f"Historical-bin break-even odds on {winner}: {hist_winner_odds:.2f} (from {hist_rate_percent:.2f}% historical win rate). So if you find odds on {winner} better \n(higher) than {hist_winner_odds:.2f}, this algorithm would indicate it is a favorable event to bet on.\n")

        # Section: Conservative Advice
        output_lines.append("If you prefer to be conservative, use the stricter of the two odds lines (probability-based vs. historical-based).\n")
        output_lines.append(f"For {winner}, the stricter break-even odds line is {strict_odds:.2f}.\n")
        output_lines.append("This means you only bet if the odds are even better (higher) than this more conservative threshold.\n\n")

        # Section: Additional Scores
        output_lines.append("Component Model Scores:\n")
        output_lines.append(f"- Base Logistic score: {base_score}\n")
        output_lines.append(f"- Style Matchup score: {style_score_val}\n")
        output_lines.append(f"- Moving Avg (3 fights) score: {ma_3}\n")
        output_lines.append(f"- Moving Avg (5 fights) score: {ma_5}\n")
        output_lines.append(f"- Moving Avg (7 fights) score: {ma_7}\n")
        output_lines.append(f"- Moving Avg (10 fights) score: {ma_10}\n")
        output_lines.append(f"- Gradient Boost score: {gb_score}\n")
        output_lines.append(f"- Multi-Layer Perceptron score: {mlp_score}\n\n")  

        if scenario_key is not None:
            coeffs = load_scenario_coefficients(scenario_key)
            if coeffs is not None:
                output_lines.append("Equation Used to Calculate Probability:\n")
                vars_order = ['const','base_logistic_score','style_matchup_score','moving_avg_3_score',
                              'moving_avg_5_score','moving_avg_7_score','moving_avg_10_score','gradient_boost_score']
                terms = []
                for v in vars_order:
                    if v in coeffs:
                        if v=='const':
                            terms.append(f"({coeffs[v]:.4f})")
                        else:
                            terms.append(f"({coeffs[v]:.4f} * {v})")
                equation = "logit(p) = " + " + ".join(terms)
                output_lines.append(equation + "\n")
                output_lines.append("Where p = 1 / (1 + exp(-logit(p)))\n\n")
                # Substituting actual scores:
                subs_terms = []
                var_values = {
                    'base_logistic_score': base_score,
                    'style_matchup_score': style_score_val,
                    'moving_avg_3_score': ma_3,
                    'moving_avg_5_score': ma_5,
                    'moving_avg_7_score': ma_7,
                    'moving_avg_10_score': ma_10,
                    'gradient_boost_score': gb_score
                }
                for v in vars_order:
                    if v in coeffs:
                        if v=='const':
                            subs_terms.append(f"({coeffs[v]:.4f})")
                        else:
                            val = var_values[v]
                            if val is not None and val!='nef':
                                try:
                                    val_f = float(val)
                                    subs_terms.append(f"({coeffs[v]:.4f} * {val_f:.4f})")
                                except:
                                    subs_terms.append(f"({coeffs[v]:.4f} * {val})")
                            else:
                                subs_terms.append(f"({coeffs[v]:.4f} * {v})")
                subs_equation = "logit(p) = " + " + ".join(subs_terms)
                output_lines.append("Substituting the fighter's actual scores:\n")
                output_lines.append(subs_equation + "\n")
                output_lines.append("You can compute logit(p) from this, then p from logit(p) = 1/(1+exp(-logit(p))).\n\n")

    with open("predictions_output.txt", "w") as f:
        for line in output_lines:
            f.write(line)

    print("Predictions saved to predictions_output.txt")

if __name__ == "__main__":
    main()
