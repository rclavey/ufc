'''
advanced_stats_scraper.py
This file
'''

import requests
import csv
import time
from datetime import datetime
from lxml import html

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/88.0.4324.96 Safari/537.36'
}

BASE_URL = 'http://www.ufcstats.com/statistics/events/completed?page='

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

def get_event_links(page_num):
    url = f'{BASE_URL}{page_num}'
    response = requests.get(url, headers=HEADERS)
    tree = html.fromstring(response.text)
    event_links = tree.xpath('/html/body/section/div/div/div/div[2]/div/table/tbody/tr[position()>2]/td[1]/i/a/@href')
    return list(set(event_links)) if event_links else []

def convert_date_to_yyyy_mm_dd(date_str):
    months = {
        'January': '01', 'February': '02', 'March': '03', 'April': '04', 'May': '05', 'June': '06',
        'July': '07', 'August': '08', 'September': '09', 'October': '10', 'November': '11', 'December': '12'
    }
    parts = [p.strip() for p in date_str.split(',')]
    if len(parts) < 2:
        return date_str
    month_day = parts[0]
    year = parts[1]
    md_parts = month_day.split(' ')
    if len(md_parts) < 2:
        return date_str
    month_name = md_parts[0]
    day = md_parts[1]
    month_num = months.get(month_name, '01')
    return f"{year}-{month_num}-{day.zfill(2)}"

def get_event_date(event_url):
    response = requests.get(event_url, headers=HEADERS)
    tree = html.fromstring(response.text)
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
    if ',' in date_str:
        iso = convert_date_to_yyyy_mm_dd(date_str)
    else:
        iso = date_str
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
    if dob_date and fight_date:
        return str(days_between(dob_date, fight_date))
    return "placeholder"

def parse_fighter_details(url, fight_date_str):
    response = requests.get(url, headers=HEADERS)
    tree = html.fromstring(response.text)

    def get_text(xp):
        n = tree.xpath(xp)
        if n:
            return clean_text(n[0].text_content())
        return "placeholder"

    h_str = get_text('/html/body/section/div/div/div[1]/ul/li[1]')
    r_str = get_text('/html/body/section/div/div/div[1]/ul/li[3]')
    s_str = get_text('/html/body/section/div/div/div[1]/ul/li[4]')
    dob_str = get_text('/html/body/section/div/div/div[1]/ul/li[5]')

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

    response = requests.get(fight_url, headers=HEADERS)
    tree = html.fromstring(response.text)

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
    for person in persons:
        status = person.xpath('.//i[contains(@class,"b-fight-details__person-status")]')
        if status:
            status_text = clean_text(status[0].text_content())
            if status_text.upper() == "W":
                name_node = person.xpath('.//h3[@class="b-fight-details__person-name"]/a/text()')
                if name_node:
                    winner_name = clean_text(name_node[0])
                    break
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
    response = requests.get(event_url, headers=HEADERS)
    tree = html.fromstring(response.text)
    fight_links = tree.xpath("//a[contains(@href,'fight-details')]/@href")
    return list(set(fight_links)) if fight_links else []

def get_fight_data_for_event(event_url):
    event_date = get_event_date(event_url)
    fight_links = get_fight_links(event_url)
    fights_data = []
    for fight_url in fight_links:
        fight_data = parse_fight_page(fight_url, event_date)
        fights_data.append(fight_data)
        time.sleep(0.5)
    return fights_data

def main():
    all_data = []
    for page_num in range(1, 29):
        event_links = get_event_links(page_num)
        print(f"Found {len(event_links)} events on page {page_num}.")
        for event_index, event_url in enumerate(event_links, start=1):
            print(f"Processing event {event_index}/{len(event_links)}: {event_url}")
            event_fights = get_fight_data_for_event(event_url)
            all_data.extend(event_fights)

    all_data.sort(key=lambda x: x['date'], reverse=True)

    with open('ufc_data.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers_list, quoting=csv.QUOTE_NONE, escapechar='\\')
        writer.writeheader()
        for row in all_data:
            writer.writerow(row)

    print("Scraping complete. Data saved to ufc_data.csv.")

if __name__ == '__main__':
    main()