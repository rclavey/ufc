import csv
import hashlib
import os
import re
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urljoin

import requests
from lxml import html

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/88.0.4324.96 Safari/537.36'
}

# UFCStats now puts a small JavaScript proof-of-work challenge in front of the
# site.  The site still serves the same data at the same HTTP URLs after that
# challenge is answered; it has not moved to a new data endpoint.
BASE_URL = 'http://www.ufcstats.com/statistics/events/completed?page=all'
REQUEST_TIMEOUT = 30
MAX_REQUEST_ATTEMPTS = 3

SESSION = requests.Session()
SESSION.headers.update(HEADERS)

# Fighter profile pages do not change during a run.  Cache their raw values so
# an incremental refresh does not request the same profile for every fight.
FIGHTER_PROFILE_CACHE = {}

headers_list = [
    'fighter_one', 'fighter_two', 'date', 'winner', 'win_type', 'weightclass',
    'knockdowns_fighter_one', 'knockdowns_fighter_two',
    'significant_strikes_landed_fighter_one', 'significant_strikes_attempted_fighter_one',
    'significant_strikes_landed_fighter_two', 'significant_strikes_attempted_fighter_two',
    'takedown_attempted_fighter_one', 'takedown_landed_fighter_one',
    'takedown_attempted_fighter_two', 'takedown_landed_fighter_two',
    'strike_landed_to_head_fighter_one', 'strike_landed_to_body_fighter_one', 'strike_landed_to_leg_fighter_one',
    'strike_landed_to_head_fighter_two', 'strike_landed_to_body_fighter_two', 'strike_landed_to_leg_fighter_two',
    'submission_attempt_fighter_one', 'submission_attempt_fighter_two',
    'control_fighter_one', 'control_fighter_two',
    'time_in_fight',
    'fighter_one_height', 'fighter_two_height',
    'fighter_one_reach', 'fighter_two_reach',
    'fighter_one_stance', 'fighter_two_stance',
    'fighter_one_age_days', 'fighter_two_age_days',
    'betting_odds_fighter_one', 'betting_odds_fighter_two'
]

def clean_text(s):
    return ' '.join(s.replace('\r', ' ').replace('\n', ' ').split()).strip()


def _is_browser_challenge(response):
    """Return True when UFCStats sent its JavaScript challenge, not data."""
    return (
        "Checking your browser" in response.text
        and 'xhr.open(\'POST\',"/__c"' in response.text
    )


def _solve_browser_challenge(response):
    """Solve UFCStats' SHA-256 challenge and store its access cookie."""
    match = re.search(
        r"var\s+nonce=[\"']([^\"']+)[\"']\s*,\s*"
        r"target=new Array\((\d+)\+1\)",
        response.text,
    )
    if not match:
        raise RuntimeError("UFCStats returned an unrecognized browser challenge.")

    nonce, difficulty_text = match.groups()
    difficulty = int(difficulty_text)
    if difficulty > 6:
        raise RuntimeError(
            f"Refusing an unexpectedly expensive UFCStats challenge ({difficulty=})."
        )

    target = "0" * difficulty
    proof = 0
    while not hashlib.sha256(f"{nonce}:{proof}".encode()).hexdigest().startswith(target):
        proof += 1

    challenge_url = urljoin(response.url, "/__c")
    challenge_response = SESSION.post(
        challenge_url,
        data={"nonce": nonce, "n": proof},
        headers={"Referer": response.url},
        timeout=REQUEST_TIMEOUT,
    )
    challenge_response.raise_for_status()


def get_response(url):
    """Fetch a UFCStats page, including retries and browser-challenge handling."""
    last_error = None
    for attempt in range(1, MAX_REQUEST_ATTEMPTS + 1):
        try:
            response = SESSION.get(url, timeout=REQUEST_TIMEOUT)
            response.raise_for_status()

            if _is_browser_challenge(response):
                _solve_browser_challenge(response)
                # The challenge POST sets a cookie. Repeat the original GET.
                continue

            return response
        except requests.RequestException as exc:
            last_error = exc
            if attempt < MAX_REQUEST_ATTEMPTS:
                time.sleep(attempt)

    raise RuntimeError(
        f"Unable to fetch UFCStats after {MAX_REQUEST_ATTEMPTS} attempts: {url}"
    ) from last_error


def get_tree(url):
    return html.fromstring(get_response(url).content)

def parse_of_format(value):
    if ' of ' in value:
        parts = [p.strip() for p in value.split('of')]
        if len(parts) == 2:
            landed = parts[0]
            attempted = parts[1]
            return landed, attempted
    return value, "placeholder"

def parse_landed_only(value):
    if ' of ' in value:
        parts = [p.strip() for p in value.split('of')]
        if len(parts) == 2:
            landed = parts[0]
            return landed
    return value

def parse_percentage_to_decimal(value):
    # Convert "32%" to "0.32"
    if value.endswith('%'):
        try:
            num = float(value[:-1].strip())
            return str(num/100.0)
        except ValueError:
            return "placeholder"
    return value

def parse_mmss_to_seconds(value):
    # Convert mm:ss to total seconds
    if ':' not in value:
        return value
    parts = value.split(':')
    if len(parts) != 2:
        return value
    try:
        mm = int(parts[0])
        ss = int(parts[1])
        return str(mm*60 + ss)
    except ValueError:
        return value

def get_completed_events():
    """Return completed event URLs and dates from UFCStats' all-events page."""
    tree = get_tree(BASE_URL)
    events = []

    # Use href/class patterns rather than an absolute HTML path.  The old path
    # silently returned zero rows when UFCStats inserted its challenge page.
    rows = tree.xpath("//tr[.//a[contains(@href, 'event-details')]]")
    for row in rows:
        links = row.xpath(".//a[contains(@href, 'event-details')]")
        date_nodes = row.xpath(".//span[contains(@class, 'b-statistics__date')]")
        if not links or not date_nodes:
            continue

        link = links[0]
        # UFCStats includes the next scheduled event as a white link at the top
        # of this page.  Only black links represent completed events, which
        # prevents future fight data from entering training.
        link_classes = (link.get("class") or "").split()
        if "b-link_style_black" not in link_classes:
            continue

        date_text = clean_text(date_nodes[0].text_content())
        event_date = convert_date_to_yyyy_mm_dd(date_text)
        try:
            datetime.strptime(event_date, "%Y-%m-%d")
        except ValueError:
            continue

        events.append({"url": link.get("href"), "date": event_date})

    if not events:
        raise RuntimeError(
            "UFCStats returned no completed events. Refusing to overwrite existing data."
        )

    # The page is newest-first. Preserve that order while removing duplicates.
    return list({event["url"]: event for event in events}.values())


def get_event_links(page_num=None):
    """Backward-compatible event-link helper; pagination is no longer needed."""
    return [event["url"] for event in get_completed_events()]

def convert_date_to_yyyy_mm_dd(date_str):
    """Accept full/abbreviated English months without inventing a month.

    UFCStats uses abbreviated months on fighter profiles. Older exports mapped
    every unrecognized month to January, so their age_days require regeneration
    from verified birth dates before being used as model inputs.
    """
    original = " ".join(str(date_str or "").split())
    try:
        return datetime.strptime(original, "%Y-%m-%d").date().isoformat()
    except ValueError:
        pass
    match = re.fullmatch(r"([A-Za-z]+)\.?\s+(\d{1,2}),?\s+(\d{4})", original)
    if not match:
        return original
    month_name, day, year = match.groups()
    month_names = ("january", "february", "march", "april", "may", "june",
                   "july", "august", "september", "october", "november", "december")
    month_lookup = {name: index for index, name in enumerate(month_names, 1)}
    month_lookup.update({name[:3]: index for index, name in enumerate(month_names, 1)})
    month_lookup["sept"] = 9
    month = month_lookup.get(month_name.casefold())
    if month is None:
        return original
    try:
        return datetime(int(year), month, int(day)).date().isoformat()
    except ValueError:
        return original

def get_event_date(event_url):
    tree = get_tree(event_url)
    date_node = tree.xpath('/html/body/section/div/div/div[1]/ul/li[1]')
    if date_node:
        event_date = clean_text(date_node[0].text_content())
        if event_date.lower().startswith("date:"):
            event_date = event_date[5:].strip()
        event_date = convert_date_to_yyyy_mm_dd(event_date)
        return event_date
    return "placeholder"

def parse_time_in_seconds(round_str, time_str):
    if round_str.lower().startswith("round:"):
        round_str = round_str[6:].strip()
    if time_str.lower().startswith("time:"):
        time_str = time_str[5:].strip()
    try:
        round_num = int(round_str)
    except ValueError:
        round_num = 1
    mm, ss = 0, 0
    if ':' in time_str:
        parts = time_str.split(':')
        if len(parts) == 2:
            try:
                mm = int(parts[0])
                ss = int(parts[1])
            except ValueError:
                mm, ss = 0,0
    total_seconds = ((round_num - 1)*5*60) + (mm*60 + ss)
    return str(total_seconds)

def inches_from_height_str(h_str):
    if h_str.lower().startswith("height:"):
        h_str = h_str[7:].strip()
    h_str = h_str.replace('"','').strip()
    parts = h_str.split()
    if len(parts) == 2:
        feet_part = parts[0].replace("'", "")
        inch_part = parts[1]
        try:
            feet = int(feet_part)
            inches = int(inch_part)
            total_in = feet*12 + inches
            return str(total_in)
        except ValueError:
            return "placeholder"
    return "placeholder"

def inches_from_reach_str(r_str):
    if r_str.lower().startswith("reach:"):
        r_str = r_str[6:].strip()
    r_str = r_str.replace('"','').strip()
    try:
        val = int(r_str)
        return str(val)
    except ValueError:
        return "placeholder"

def stance_from_str(s_str):
    if s_str.lower().startswith("stance:"):
        s_str = s_str[7:].strip()
    return s_str

def convert_date_to_dateobj(date_str):
    iso = convert_date_to_yyyy_mm_dd(date_str)
    try:
        return datetime.strptime(iso, "%Y-%m-%d").date()
    except ValueError:
        return None

def days_between(d1, d2):
    return (d2 - d1).days

def parse_dob_and_age(dob_str, fight_date_str):
    if dob_str.lower().startswith("dob:"):
        dob_str = dob_str[4:].strip()
    dob_date = convert_date_to_dateobj(dob_str)
    fight_date = convert_date_to_dateobj(fight_date_str)
    if dob_date and fight_date and dob_date <= fight_date:
        return str(days_between(dob_date, fight_date))
    return "placeholder"

def parse_fighter_details(url, fight_date_str):
    if url not in FIGHTER_PROFILE_CACHE:
        tree = get_tree(url)

        def get_text(xp):
            n = tree.xpath(xp)
            if n:
                return clean_text(n[0].text_content())
            return "placeholder"

        FIGHTER_PROFILE_CACHE[url] = (
            get_text('/html/body/section/div/div/div[1]/ul/li[1]'),
            get_text('/html/body/section/div/div/div[1]/ul/li[3]'),
            get_text('/html/body/section/div/div/div[1]/ul/li[4]'),
            get_text('/html/body/section/div/div/div[1]/ul/li[5]'),
        )

    h_str, r_str, s_str, dob_str = FIGHTER_PROFILE_CACHE[url]

    height_in = inches_from_height_str(h_str)
    reach_in = inches_from_reach_str(r_str)
    stance = stance_from_str(s_str)
    age_days = parse_dob_and_age(dob_str, fight_date_str)

    return height_in, reach_in, stance, age_days

def parse_fight_page(fight_url, event_date):
    data = {header: "placeholder" for header in headers_list}
    data['date'] = event_date
    data['betting_odds_fighter_one'] = "placeholder"
    data['betting_odds_fighter_two'] = "placeholder"

    tree = get_tree(fight_url)

    def get_text(xpath_expr):
        node = tree.xpath(xpath_expr)
        if node:
            return clean_text(node[0].text_content())
        return "placeholder"

    f1_name = get_text('/html/body/section/div/div/div[1]/div[1]/div/h3/a')
    f2_name = get_text('/html/body/section/div/div/div[1]/div[2]/div/h3/a')
    if f1_name != "placeholder":
        data['fighter_one'] = f1_name
    if f2_name != "placeholder":
        data['fighter_two'] = f2_name

    persons = tree.xpath('//div[@class="b-fight-details__person"]')
    winner_name = "placeholder"
    person_statuses = []
    for person in persons:
        status = person.xpath('.//i[contains(@class,"b-fight-details__person-status")]')
        if status:
            status_text = clean_text(status[0].text_content())
            person_statuses.append(status_text.upper())
            if status_text.upper() == "W":
                name_node = person.xpath('.//h3[@class="b-fight-details__person-name"]/a/text()')
                if name_node:
                    winner_name = clean_text(name_node[0])
                    break

    if winner_name == "placeholder" and person_statuses:
        if all(status == "D" for status in person_statuses):
            winner_name = "Draw"
        elif all(status == "NC" for status in person_statuses):
            winner_name = "No Contest"
    data['winner'] = winner_name

    win_type = get_text('/html/body/section/div/div/div[2]/div[2]/p[1]/i[1]/i[2]')
    if win_type != "placeholder":
        data['win_type'] = win_type

    wc = get_text('/html/body/section/div/div/div[2]/div[1]/i')
    if wc != "placeholder":
        if wc.lower().endswith("bout"):
            wc = wc[:-4].strip()
        data['weightclass'] = wc

    data['knockdowns_fighter_one'] = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[2]/p[1]')
    data['knockdowns_fighter_two'] = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[2]/p[2]')

    sig_str_f1 = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[3]/p[1]')
    f1_ss_landed, f1_ss_attempted = parse_of_format(sig_str_f1)
    data['significant_strikes_landed_fighter_one'] = f1_ss_landed
    data['significant_strikes_attempted_fighter_one'] = f1_ss_attempted

    sig_str_f2 = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[3]/p[2]')
    f2_ss_landed, f2_ss_attempted = parse_of_format(sig_str_f2)
    data['significant_strikes_landed_fighter_two'] = f2_ss_landed
    data['significant_strikes_attempted_fighter_two'] = f2_ss_attempted

    td_f1 = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[6]/p[1]')
    f1_td_landed, f1_td_attempted = parse_of_format(td_f1)
    data['takedown_landed_fighter_one'] = f1_td_landed
    data['takedown_attempted_fighter_one'] = f1_td_attempted

    td_f2 = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[6]/p[2]')
    f2_td_landed, f2_td_attempted = parse_of_format(td_f2)
    data['takedown_landed_fighter_two'] = f2_td_landed
    data['takedown_attempted_fighter_two'] = f2_td_attempted

    head_f1 = get_text('/html/body/section/div/div/section[6]/div/div/div[1]/div[1]/div/div[2]/div[1]/i[1]')
    data['strike_landed_to_head_fighter_one'] = parse_landed_only(head_f1)

    body_f1 = get_text('/html/body/section/div/div/section[6]/div/div/div[1]/div[1]/div/div[2]/div[2]/i[1]')
    data['strike_landed_to_body_fighter_one'] = parse_landed_only(body_f1)

    leg_f1 = get_text('/html/body/section/div/div/section[6]/div/div/div[1]/div[1]/div/div[2]/div[3]/i[1]')
    data['strike_landed_to_leg_fighter_one'] = parse_landed_only(leg_f1)

    head_f2 = get_text('/html/body/section/div/div/section[6]/div/div/div[1]/div[1]/div/div[2]/div[1]/i[3]')
    data['strike_landed_to_head_fighter_two'] = parse_landed_only(head_f2)

    body_f2 = get_text('/html/body/section/div/div/section[6]/div/div/div[1]/div[1]/div/div[2]/div[2]/i[3]')
    data['strike_landed_to_body_fighter_two'] = parse_landed_only(body_f2)

    leg_f2 = get_text('/html/body/section/div/div/section[6]/div/div/div[1]/div[1]/div/div[2]/div[3]/i[3]')
    data['strike_landed_to_leg_fighter_two'] = parse_landed_only(leg_f2)

    data['submission_attempt_fighter_one'] = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[8]/p[1]')
    data['submission_attempt_fighter_two'] = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[8]/p[2]')

    data['control_fighter_one'] = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[10]/p[1]')
    data['control_fighter_two'] = get_text('/html/body/section/div/div/section[2]/table/tbody/tr/td[10]/p[2]')

    round_str = get_text('/html/body/section/div/div/div[2]/div[2]/p[1]/i[2]')
    time_str = get_text('/html/body/section/div/div/div[2]/div[2]/p[1]/i[3]')
    data['time_in_fight'] = parse_time_in_seconds(round_str, time_str)

    f1_link = tree.xpath('/html/body/section/div/div/section[2]/table/tbody/tr/td[1]/p[1]/a/@href')
    f2_link = tree.xpath('/html/body/section/div/div/section[2]/table/tbody/tr/td[1]/p[2]/a/@href')
    fight_date_str = data['date']

    if f1_link:
        f1_height, f1_reach, f1_stance, f1_age = parse_fighter_details(f1_link[0], fight_date_str)
        data['fighter_one_height'] = f1_height
        data['fighter_one_reach'] = f1_reach
        data['fighter_one_stance'] = f1_stance
        data['fighter_one_age_days'] = f1_age
    if f2_link:
        f2_height, f2_reach, f2_stance, f2_age = parse_fighter_details(f2_link[0], fight_date_str)
        data['fighter_two_height'] = f2_height
        data['fighter_two_reach'] = f2_reach
        data['fighter_two_stance'] = f2_stance
        data['fighter_two_age_days'] = f2_age

    # Convert percentages to decimals
    perc_fields = [
        'strike_landed_to_head_fighter_one', 'strike_landed_to_body_fighter_one', 'strike_landed_to_leg_fighter_one',
        'strike_landed_to_head_fighter_two', 'strike_landed_to_body_fighter_two', 'strike_landed_to_leg_fighter_two'
    ]
    for pf in perc_fields:
        data[pf] = parse_percentage_to_decimal(data[pf])

    # Convert control times mm:ss to seconds
    data['control_fighter_one'] = parse_mmss_to_seconds(data['control_fighter_one'])
    data['control_fighter_two'] = parse_mmss_to_seconds(data['control_fighter_two'])

    # Betting odds remain placeholder
    # Ideas for historical odds: BestFightOdds, paid APIs, archived betting sites, Kaggle/GitHub data sets

    return data

def get_fight_links(event_url):
    tree = get_tree(event_url)
    fight_links = tree.xpath("//a[contains(@href,'fight-details')]/@href")
    return list(dict.fromkeys(fight_links))

def get_fight_data_for_event(event_url):
    event_date = get_event_date(event_url)
    fight_links = get_fight_links(event_url)
    fights_data = []
    for fight_url in fight_links:
        fight_data = parse_fight_page(fight_url, event_date)
        fights_data.append(fight_data)
        time.sleep(0.5)
    return fights_data


def fight_key(row):
    """Identify a fight regardless of which fighter UFCStats lists first."""
    fighters = sorted(
        (
            clean_text(row.get('fighter_one', '')).casefold(),
            clean_text(row.get('fighter_two', '')).casefold(),
        )
    )
    return row.get('date', ''), fighters[0], fighters[1]


def normalize_legacy_outcome(row):
    """Replace legacy placeholder outcomes with their actual result category."""
    if row.get('winner') != 'placeholder':
        return row

    win_type = row.get('win_type', '')
    if win_type.startswith('Decision'):
        row['winner'] = 'Draw'
    elif win_type in {'Could Not Continue', 'Overturned'}:
        row['winner'] = 'No Contest'
    return row


def read_existing_rows():
    """Recover the last good scrape, including from the Elo output if needed."""
    rows_by_key = {}
    loaded_sources = []

    # ufc_data_with_elo.csv is also a safe recovery source if a failed legacy
    # scrape already reduced ufc_data.csv to a header-only file.
    for path in (Path('ufc_data.csv'), Path('ufc_data_with_elo.csv')):
        if not path.exists():
            continue
        with path.open('r', newline='', encoding='utf-8') as file:
            rows = []
            for row in csv.DictReader(file):
                if not row.get('fighter_one') or not row.get('fighter_two') or not row.get('date'):
                    continue
                clean_row = {
                    field: row.get(field, 'placeholder') or 'placeholder'
                    for field in headers_list
                }
                clean_row = normalize_legacy_outcome(clean_row)
                rows.append(clean_row)
                rows_by_key[fight_key(clean_row)] = clean_row
        if rows:
            loaded_sources.append(f"{path.name} ({len(rows):,} rows)")

    if loaded_sources:
        print("Loaded existing history from " + " and ".join(loaded_sources) + ".")
    return list(rows_by_key.values())


def write_rows_atomically(rows, output_path=Path('ufc_data.csv')):
    """Replace the dataset only after a complete, non-empty write succeeds."""
    temp_path = output_path.with_name(output_path.name + '.tmp')
    try:
        with temp_path.open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(
                file,
                fieldnames=headers_list,
                quoting=csv.QUOTE_NONE,
                escapechar='\\',
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

def main():
    existing_rows = read_existing_rows()
    completed_events = get_completed_events()
    print(f"Found {len(completed_events):,} completed events on UFCStats.")

    # Re-scrape the newest stored date as well as later dates. This repairs a
    # partially captured event without re-downloading thousands of old fights.
    latest_existing_date = max(
        (row['date'] for row in existing_rows),
        default=None,
    )
    if latest_existing_date:
        events_to_scrape = [
            event for event in completed_events
            if event['date'] >= latest_existing_date
        ]
        print(
            f"Refreshing {len(events_to_scrape)} events from "
            f"{latest_existing_date} onward."
        )
    else:
        events_to_scrape = completed_events
        print("No prior history found; performing a full scrape.")

    new_rows = []
    for event_index, event in enumerate(events_to_scrape, start=1):
        print(
            f"Processing event {event_index}/{len(events_to_scrape)} "
            f"({event['date']}): {event['url']}"
        )
        event_fights = get_fight_data_for_event(event['url'])
        if not event_fights:
            raise RuntimeError(
                f"No fights found for completed event {event['url']}. "
                "Existing data was not overwritten."
            )
        new_rows.extend(event_fights)

    combined_rows = {fight_key(row): row for row in existing_rows}
    combined_rows.update({fight_key(row): row for row in new_rows})
    all_data = sorted(
        combined_rows.values(),
        key=lambda row: row['date'],
        reverse=True,
    )

    if not all_data:
        raise RuntimeError("No fight data was collected; existing data was not overwritten.")
    if len(all_data) < len(existing_rows):
        raise RuntimeError("Refresh lost existing fights; existing data was not overwritten.")

    write_rows_atomically(all_data)
    print(
        f"Scraping complete. Saved {len(all_data):,} fights to ufc_data.csv "
        f"({len(new_rows):,} rows refreshed)."
    )

if __name__ == '__main__':
    main()
