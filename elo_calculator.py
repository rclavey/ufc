import csv
import math
from datetime import datetime, timedelta

# Constants
DEFAULT_ELO = 1000
MAX_RATING = 3000
MIN_RATING = 0

# Updated parameters from the user's provided trial:
params = {
    'default_elo': 1000,
    'base_k_factors': {
        'low': 93,
        'mid': 68,
        'high': 59
    },
    'inactivity_thresholds': {
        'long': 245,
        'medium': 247
    },
    'inactivity_multipliers': {
        'long': 1.3714789840350647,
        'medium': 1.1087333914574626
    },
    'win_type_multipliers': {
        'KO/TKO': 1.2093640035740016,
        'Submission': 1.286325364121955,
        'Decision': 0.9608135008156593,
        'default': 1.0
    },
    'decay_rate_per_year': 0.008738556974515805,
    'decay_rate_cap': 0.0548597204005537
}

def clean_text(s):
    return s.strip()

def convert_date_to_datetime(date_str):
    return datetime.strptime(date_str, "%Y-%m-%d")

def calculate_expected_score(rating_a, rating_b):
    exponent = (rating_b - rating_a) / 400
    if exponent > 100:
        return 0.0
    elif exponent < -100:
        return 1.0
    else:
        return 1 / (1 + 10**exponent)

def get_k_factor(num_fights, days_since_last_fight, win_type, p):
    if num_fights <= 3:
        k = p['base_k_factors']['low']
    elif num_fights <= 5:
        k = p['base_k_factors']['mid']
    else:
        k = p['base_k_factors']['high']

    if days_since_last_fight > p['inactivity_thresholds']['long']:
        k *= p['inactivity_multipliers']['long']
    elif days_since_last_fight > p['inactivity_thresholds']['medium']:
        k *= p['inactivity_multipliers']['medium']

    if win_type in p['win_type_multipliers']:
        k *= p['win_type_multipliers'][win_type]
    else:
        k *= p['win_type_multipliers']['default']

    return k

def update_elo_rating(rating, k_factor, actual_score, expected_score):
    new_rating = rating + k_factor * (actual_score - expected_score)
    new_rating = max(MIN_RATING, min(MAX_RATING, new_rating))
    return new_rating

def apply_rating_decay(rating, days_since_last_fight, default_elo, p):
    years_inactive = days_since_last_fight / 365.0
    decay_rate = min(p['decay_rate_per_year'] * years_inactive, p['decay_rate_cap'])
    decayed_rating = rating + decay_rate * (default_elo - rating)
    return decayed_rating

def main():
    # Read the 'ufc_data.csv'
    fights = []
    with open('ufc_data.csv', 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if 'date' not in row or not row['date']:
                continue
            date = convert_date_to_datetime(row['date'])
            row['date'] = date
            row['fighter_one'] = clean_text(row['fighter_one'])
            row['fighter_two'] = clean_text(row['fighter_two'])
            row['winner'] = clean_text(row['winner'])
            row['win_type'] = clean_text(row['win_type'])
            row['weightclass'] = clean_text(row['weightclass'])

            fights.append(row)

    # Sort by date ascending
    fights.sort(key=lambda x: x['date'])

    if not fights:
        raise RuntimeError(
            "ufc_data.csv contains no fight rows. ELO output was not overwritten; "
            "fix or rerun advanced_stats_scraper.py first."
        )

    elo_ratings = {}
    fight_counts = {}
    last_fight_date = {}

    output_rows = []
    default_elo = params['default_elo']

    for fight in fights:
        fighter_one = fight['fighter_one']
        fighter_two = fight['fighter_two']
        winner = fight['winner']
        win_type = fight['win_type'] if fight['win_type'] else 'default'
        fight_date = fight['date']

        rating_one = elo_ratings.get(fighter_one, default_elo)
        rating_two = elo_ratings.get(fighter_two, default_elo)
        fights_one = fight_counts.get(fighter_one, 0)
        fights_two = fight_counts.get(fighter_two, 0)

        last_date_one = last_fight_date.get(fighter_one, fight_date - timedelta(days=30))
        last_date_two = last_fight_date.get(fighter_two, fight_date - timedelta(days=30))
        days_since_last_one = (fight_date - last_date_one).days
        days_since_last_two = (fight_date - last_date_two).days

        rating_one_before = apply_rating_decay(rating_one, days_since_last_one, default_elo, params)
        rating_two_before = apply_rating_decay(rating_two, days_since_last_two, default_elo, params)

        expected_one = calculate_expected_score(rating_one_before, rating_two_before)
        expected_two = 1 - expected_one

        if winner == fighter_one:
            actual_one, actual_two = 1.0, 0.0
        elif winner == fighter_two:
            actual_one, actual_two = 0.0, 1.0
        elif winner == 'Draw':
            actual_one = actual_two = 0.5
        else:
            # No contests and unrecognized/legacy missing outcomes must not be
            # interpreted as wins for fighter two. They record activity below,
            # but do not change either fighter's rating.
            actual_one = actual_two = None

        k_one = get_k_factor(fights_one, days_since_last_one, win_type, params)
        k_two = get_k_factor(fights_two, days_since_last_two, win_type, params)

        if actual_one is None:
            rating_one_after = rating_one_before
            rating_two_after = rating_two_before
        else:
            rating_one_after = update_elo_rating(rating_one_before, k_one, actual_one, expected_one)
            rating_two_after = update_elo_rating(rating_two_before, k_two, actual_two, expected_two)

        elo_ratings[fighter_one] = rating_one_after
        elo_ratings[fighter_two] = rating_two_after
        fight_counts[fighter_one] = fights_one + 1
        fight_counts[fighter_two] = fights_two + 1
        last_fight_date[fighter_one] = fight_date
        last_fight_date[fighter_two] = fight_date

        fight['elo_fighter_one_before'] = rating_one_before
        fight['elo_fighter_one_after'] = rating_one_after
        fight['elo_fighter_two_before'] = rating_two_before
        fight['elo_fighter_two_after'] = rating_two_after

        fight['date'] = fight_date.strftime('%Y-%m-%d')

        output_rows.append(fight)

    if not output_rows:
        raise RuntimeError(
            "No valid fights were available for ELO calculation. "
            "ufc_data_with_elo.csv was not overwritten."
        )

    # Write the output file
    fieldnames = list(output_rows[0].keys())
    with open('ufc_data_with_elo.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in output_rows:
            writer.writerow(row)

    print("ELO calculations completed with updated parameters. 'ufc_data_with_elo.csv' created.")

if __name__ == '__main__':
    main()
