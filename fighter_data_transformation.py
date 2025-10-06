import csv
import os
from datetime import datetime

# Create folder if not exists
if not os.path.exists('fighter_data'):
    os.makedirs('fighter_data')

rate_stats_fighter = [
    'knockdowns', 'significant_strikes_landed', 'significant_strikes_attempted',
    'takedown_attempted', 'takedown_landed', 'strike_landed_to_head', 'strike_landed_to_body',
    'strike_landed_to_leg', 'submission_attempt', 'control'
]

def convert_date_to_datetime(date_str):
    return datetime.strptime(date_str, "%Y-%m-%d")

def parse_float(value):
    try:
        return float(value)
    except:
        return None

def main():
    # Read data
    fights = []
    with open('ufc_data_with_elo.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Skip if age is placeholder
            if row['fighter_one_age_days'] == 'placeholder' or row['fighter_two_age_days'] == 'placeholder':
                continue
            
            row['date'] = convert_date_to_datetime(row['date'])
            fights.append(row)

    # Sort by date ascending
    fights.sort(key=lambda x: x['date'])

    fighter_rate_columns = [f"{s}_per_sec" for s in rate_stats_fighter]
    opponent_rate_columns = ["knocked_down_per_sec"] + [f"opponent_{s}_per_sec" for s in rate_stats_fighter if s != 'knockdowns']
    all_rate_columns = fighter_rate_columns + opponent_rate_columns

    per_fight_writers = {}
    cumulative_writers = {}
    cumulative_sums = {}  # cumulative_sums[fighter] = {col: sum, 'fights': count}

    def process_fight(row, perspective='fighter_one'):
        if perspective == 'fighter_one':
            fighter = row['fighter_one']
            opponent = row['fighter_two']
            fighter_age = parse_float(row['fighter_one_age_days'])
            opponent_age = parse_float(row['fighter_two_age_days'])
            fighter_height = parse_float(row['fighter_one_height'])
            opponent_height = parse_float(row['fighter_two_height'])
            fighter_reach = parse_float(row['fighter_one_reach'])
            opponent_reach = parse_float(row['fighter_two_reach'])
            fighter_stance = row['fighter_one_stance']
            opponent_stance = row['fighter_two_stance']

            fighter_elo_before = parse_float(row['elo_fighter_one_before'])
            fighter_elo_after = parse_float(row['elo_fighter_one_after'])
            opponent_elo_before = parse_float(row['elo_fighter_two_before'])
            opponent_elo_after = parse_float(row['elo_fighter_two_after'])

            winner = (row['winner'] == fighter)
            time_in_fight = parse_float(row['time_in_fight'])

            fighter_stats = {
                'knockdowns': parse_float(row['knockdowns_fighter_one']),
                'significant_strikes_landed': parse_float(row['significant_strikes_landed_fighter_one']),
                'significant_strikes_attempted': parse_float(row['significant_strikes_attempted_fighter_one']),
                'takedown_attempted': parse_float(row['takedown_attempted_fighter_one']),
                'takedown_landed': parse_float(row['takedown_landed_fighter_one']),
                'strike_landed_to_head': parse_float(row['strike_landed_to_head_fighter_one']),
                'strike_landed_to_body': parse_float(row['strike_landed_to_body_fighter_one']),
                'strike_landed_to_leg': parse_float(row['strike_landed_to_leg_fighter_one']),
                'submission_attempt': parse_float(row['submission_attempt_fighter_one']),
                'control': parse_float(row['control_fighter_one'])
            }

            opponent_stats = {
                'knockdowns': parse_float(row['knockdowns_fighter_two']),
                'significant_strikes_landed': parse_float(row['significant_strikes_landed_fighter_two']),
                'significant_strikes_attempted': parse_float(row['significant_strikes_attempted_fighter_two']),
                'takedown_attempted': parse_float(row['takedown_attempted_fighter_two']),
                'takedown_landed': parse_float(row['takedown_landed_fighter_two']),
                'strike_landed_to_head': parse_float(row['strike_landed_to_head_fighter_two']),
                'strike_landed_to_body': parse_float(row['strike_landed_to_body_fighter_two']),
                'strike_landed_to_leg': parse_float(row['strike_landed_to_leg_fighter_two']),
                'submission_attempt': parse_float(row['submission_attempt_fighter_two']),
                'control': parse_float(row['control_fighter_two'])
            }

        else:
            fighter = row['fighter_two']
            opponent = row['fighter_one']
            fighter_age = parse_float(row['fighter_two_age_days'])
            opponent_age = parse_float(row['fighter_one_age_days'])
            fighter_height = parse_float(row['fighter_two_height'])
            opponent_height = parse_float(row['fighter_one_height'])
            fighter_reach = parse_float(row['fighter_two_reach'])
            opponent_reach = parse_float(row['fighter_one_reach'])
            fighter_stance = row['fighter_two_stance']
            opponent_stance = row['fighter_one_stance']

            fighter_elo_before = parse_float(row['elo_fighter_two_before'])
            fighter_elo_after = parse_float(row['elo_fighter_two_after'])
            opponent_elo_before = parse_float(row['elo_fighter_one_before'])
            opponent_elo_after = parse_float(row['elo_fighter_one_after'])

            winner = (row['winner'] == fighter)
            time_in_fight = parse_float(row['time_in_fight'])

            fighter_stats = {
                'knockdowns': parse_float(row['knockdowns_fighter_two']),
                'significant_strikes_landed': parse_float(row['significant_strikes_landed_fighter_two']),
                'significant_strikes_attempted': parse_float(row['significant_strikes_attempted_fighter_two']),
                'takedown_attempted': parse_float(row['takedown_attempted_fighter_two']),
                'takedown_landed': parse_float(row['takedown_landed_fighter_two']),
                'strike_landed_to_head': parse_float(row['strike_landed_to_head_fighter_two']),
                'strike_landed_to_body': parse_float(row['strike_landed_to_body_fighter_two']),
                'strike_landed_to_leg': parse_float(row['strike_landed_to_leg_fighter_two']),
                'submission_attempt': parse_float(row['submission_attempt_fighter_two']),
                'control': parse_float(row['control_fighter_two'])
            }

            opponent_stats = {
                'knockdowns': parse_float(row['knockdowns_fighter_one']),
                'significant_strikes_landed': parse_float(row['significant_strikes_landed_fighter_one']),
                'significant_strikes_attempted': parse_float(row['significant_strikes_attempted_fighter_one']),
                'takedown_attempted': parse_float(row['takedown_attempted_fighter_one']),
                'takedown_landed': parse_float(row['takedown_landed_fighter_one']),
                'strike_landed_to_head': parse_float(row['strike_landed_to_head_fighter_one']),
                'strike_landed_to_body': parse_float(row['strike_landed_to_body_fighter_one']),
                'strike_landed_to_leg': parse_float(row['strike_landed_to_leg_fighter_one']),
                'submission_attempt': parse_float(row['submission_attempt_fighter_one']),
                'control': parse_float(row['control_fighter_one'])
            }

        if time_in_fight is None or time_in_fight == 0:
            return None

        fighter_rates = {}
        for s in rate_stats_fighter:
            val = fighter_stats[s]
            fighter_rates[s] = (val / time_in_fight) if val is not None else 0.0

        def opponent_stat_name(stat_name):
            if stat_name == 'knockdowns':
                return 'knocked_down'
            else:
                return f"opponent_{stat_name}"

        opponent_rates = {}
        for s in rate_stats_fighter:
            val = opponent_stats[s]
            opp_val = (val / time_in_fight) if val is not None else 0.0
            new_name = opponent_stat_name(s)
            opponent_rates[new_name] = opp_val

        height_difference = (fighter_height - opponent_height) if (fighter_height is not None and opponent_height is not None) else None
        reach_difference = (fighter_reach - opponent_reach) if (fighter_reach is not None and opponent_reach is not None) else None

        fighter_stance_val = fighter_stance
        opponent_stance_val = opponent_stance
        matching_stance = (fighter_stance_val.lower() == opponent_stance_val.lower()) if fighter_stance_val != "placeholder" and opponent_stance_val != "placeholder" else False

        age_difference = (fighter_age - opponent_age) if (fighter_age is not None and opponent_age is not None) else None
        fighter_age_val = fighter_age

        row_data = {
            'date': row['date'].strftime('%Y-%m-%d'),
            'opponent': opponent,
            'winner': str(winner),
            'win_type': row['win_type'],
            'time_in_fight': str(time_in_fight),
            'height_difference': str(height_difference) if height_difference is not None else 'placeholder',
            'reach_difference': str(reach_difference) if reach_difference is not None else 'placeholder',
            'fighter_stance': fighter_stance_val,
            'opponent_stance': opponent_stance_val,
            'matching_stance': str(matching_stance),
            'fighter_age': str(fighter_age_val) if fighter_age_val is not None else 'placeholder',
            'age_difference': str(age_difference) if age_difference is not None else 'placeholder',
            'fighter_elo_before': str(fighter_elo_before) if fighter_elo_before is not None else 'placeholder',
            'fighter_elo_after': str(fighter_elo_after) if fighter_elo_after is not None else 'placeholder',
            'opponent_elo_before': str(opponent_elo_before) if opponent_elo_before is not None else 'placeholder',
            'opponent_elo_after': str(opponent_elo_after) if opponent_elo_after is not None else 'placeholder',
        }

        for s in rate_stats_fighter:
            row_data[f"{s}_per_sec"] = str(fighter_rates[s])
        for k, v in opponent_rates.items():
            row_data[f"{k}_per_sec"] = str(v)

        # Normalize fighter key for dictionary storage (avoid issues with case/whitespace)
        fighter_key = fighter.strip().lower()
        return (fighter_key, row_data, fighter)

    for row in fights:
        if row['fighter_one_age_days'] == 'placeholder' or row['fighter_two_age_days'] == 'placeholder':
            continue

        f1_result = process_fight(row, 'fighter_one')
        f2_result = process_fight(row, 'fighter_two')

        if f1_result is None or f2_result is None:
            continue

        for (fighter_key, row_data, fighter_name_original) in [f1_result, f2_result]:
            fighter_file_name = fighter_name_original.replace(' ', '_')
            per_fight_path = os.path.join('fighter_data', f"{fighter_file_name}_per_fight.csv")
            cumulative_path = os.path.join('fighter_data', f"{fighter_file_name}_cumulative.csv")

            if fighter_key not in per_fight_writers:
                per_f = open(per_fight_path, 'w', newline='', encoding='utf-8')
                cum_f = open(cumulative_path, 'w', newline='', encoding='utf-8')

                per_f_writer = csv.DictWriter(per_f, fieldnames=row_data.keys())
                cum_f_writer = csv.DictWriter(cum_f, fieldnames=row_data.keys())
                per_f_writer.writeheader()
                cum_f_writer.writeheader()

                per_fight_writers[fighter_key] = (per_f, per_f_writer)
                cumulative_writers[fighter_key] = (cum_f, cum_f_writer)

                cumulative_sums[fighter_key] = {'fights': 0}
                for col in all_rate_columns:
                    cumulative_sums[fighter_key][col] = 0.0

            per_f_writer = per_fight_writers[fighter_key][1]
            cum_f_writer = cumulative_writers[fighter_key][1]

            # Write to per_fight
            per_f_writer.writerow(row_data)

            # Update cumulative sums
            cumulative_sums[fighter_key]['fights'] += 1
            n_fights = cumulative_sums[fighter_key]['fights']

            # Add per-fight values to cumulative sums
            for col in all_rate_columns:
                val_f = parse_float(row_data[col])
                if val_f is not None:
                    cumulative_sums[fighter_key][col] += val_f

            # Create cumulative row
            cum_row = dict(row_data)
            for col in all_rate_columns:
                sum_val = cumulative_sums[fighter_key][col]
                avg_val = sum_val / n_fights
                cum_row[col] = str(avg_val)

            # Write cumulative row
            cum_f_writer.writerow(cum_row)

    # Close all files
    for per_f, _ in per_fight_writers.values():
        per_f.close()
    for cum_f, _ in cumulative_writers.values():
        cum_f.close()

    print("Data processing completed. Files created in 'fighter_data' folder.")

if __name__ == '__main__':
    main()
    