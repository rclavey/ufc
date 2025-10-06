import logging
import time
import sys
import os
import random
import re
from datetime import datetime

import undetected_chromedriver as uc
from selenium_stealth import stealth
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

import lxml.html
import pandas as pd

#####################################################################
# Temporary Measure since certificates not working properly
import ssl
import urllib.request

ssl._create_default_https_context = ssl._create_unverified_context
#####################################################################

logger = logging.getLogger()
logger.setLevel(logging.INFO)

def american_odds_to_probability(odds):
    """
    Convert American odds (int) to implied probability (float in [0..1]).
    e.g. +150 => 100/(150+100)=0.40
         -200 => 200/(200+100)=0.666..
    Returns 0.0 if odds=0 or invalid.
    """
    try:
        val = int(odds)
    except:
        return 0.0

    if val > 0:
        return 100.0 / (val + 100.0)
    elif val < 0:
        abs_val = abs(val)
        return abs_val / (abs_val + 100.0)
    else:
        return 0.0

def parse_bfs_date_str(s):
    """
    Attempt to parse BFS date strings like:
      "Mar 6th 2021", "Feb 29th 2020", "Jul 30th 2019", etc.
    We'll remove the 'st', 'nd', 'rd', 'th' from the day portion,
    then parse with datetime. Return a datetime.date or None if we fail.
    """
    match = re.search(r"([A-Za-z]+)\s(\d+)(st|nd|rd|th)?\s(\d{4})", s)
    if not match:
        return None
    month_str = match.group(1)  # e.g. "Mar"
    day_str   = match.group(2)  # e.g. "6"
    year_str  = match.group(4)  # e.g. "2021"

    clean_str = f"{month_str} {day_str} {year_str}"
    try:
        dt = datetime.strptime(clean_str, "%b %d %Y")
        return dt.date()
    except:
        return None

class FakeResponse:
    """ Minimal mimic of requests.Response for BFS parsing. """
    def __init__(self, text, url):
        self.text = text
        self.url = url

class BestFightOddsScraper:
    def __init__(self, df):
        self.df = df

        # Build Selenium (undetected-chromedriver) with stealth
        options = uc.ChromeOptions()
        # comment out headless if you need to see the browser to solve captchas
        # options.add_argument("--headless=new")
        options.add_argument("--no-sandbox")
        options.add_argument("--disable-gpu")
        options.add_argument("--disable-dev-shm-usage")

        # Single user-agent
        user_agent = (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/112.0.5615.137 Safari/537.36"
        )
        logger.info(f"Using user-agent: {user_agent}")
        options.add_argument(f"user-agent={user_agent}")

        # Fix: specify correct version_main so it matches your local Chrome's major version
        self.driver = uc.Chrome(version_main=131, options=options)
        self.driver.set_page_load_timeout(30)

        # Stealth
        stealth(
            self.driver,
            languages=["en-US", "en"],
            vendor="Google Inc.",
            platform="Win32",
            webgl_vendor="Intel Inc.",
            renderer="Intel Iris OpenGL Engine",
            fix_hairline=True,
        )

        # BFS data
        self.fighter_to_url_map = {}
        self.fetched_fighter_pages = set()

        # Example manual cookies (fill in actual values if BFS blocks you)
        self.manual_cookies = [
            # {
            #     "name": "__cf_bm",
            #     "value": "...",
            #     "domain": ".bestfightodds.com",
            #     "path": "/"
            # },
        ]

    def __del__(self):
        try:
            self.driver.quit()
        except:
            pass

    def run(self):
        # 1) Filter out older than 2007
        self.df['date'] = pd.to_datetime(self.df['date'], errors='coerce')
        self.df = self.df[self.df['date'] >= pd.to_datetime('2007-01-01')]
        self.df.reset_index(drop=True, inplace=True)
        if self.df.empty:
            logger.info("No fights on or after 2007 => nothing to scrape.")
            return pd.DataFrame()

        # We will create a structure for quick date+opponent+winner lookups:
        date_lookup = {}
        for idx, row in self.df.iterrows():
            ftr = row['fighter'].lower().strip()
            dt = row['date'].date()  # date object
            opp = row['opponent'].lower().strip()
            wval = row.get('winner', 0)  # fallback 0 if missing
            date_lookup.setdefault(ftr, []).append((dt, opp, wval))

        fighters = sorted(date_lookup.keys())
        logger.info(f"Will BFS-search these fighters (no artificial limit): {len(fighters)} total.")

        # STEP 1) BFS domain + set cookies
        base_url = "https://www.bestfightodds.com/"
        self.driver.get(base_url)
        time.sleep(1)
        for ck in self.manual_cookies:
            try:
                self.driver.add_cookie(ck)
            except Exception as exc:
                logger.info(f"Could not add cookie {ck['name']} => {exc}")

        self.driver.get(base_url)
        time.sleep(1)

        fighter_odds_responses = []

        # BFS search + click each fighter
        for ftr in fighters:
            if ftr in self.fighter_to_url_map:
                logger.info(f"[SKIP] BFS result for fighter={ftr} known.")
                continue

            search_url = f"https://www.bestfightodds.com/search?query={ftr}"
            logger.info(f"[SEARCH] BFS for fighter='{ftr}' => {search_url}")
            time.sleep(1)
            resp = self.selenium_search_and_click_fighter(search_url, ftr)
            if not resp:
                logger.info(f"[FAIL] BFS parse gave no link for {ftr}, or no final fighter page.")
                self.fighter_to_url_map[ftr] = None
                continue

            self.fighter_to_url_map[ftr] = resp.url
            self.fetched_fighter_pages.add(resp.url)
            fighter_odds_responses.append((ftr, resp))

        # Now parse BFS pages
        all_rows = []
        for (fighter_name, fake_resp) in fighter_odds_responses:
            rows = self.parse_fighter_page(fighter_name, fake_resp,
                                           date_lookup.get(fighter_name, []))
            all_rows.extend(rows)

        if not all_rows:
            logger.info("No BFS fight-level data extracted => no CSV.")
            return pd.DataFrame()

        final_df = pd.DataFrame(all_rows)
        logger.info(f"Built BFS final_df with {len(final_df)} row(s).")

        if not final_df.empty:
            final_df.to_csv("cumulative_odds.csv", index=False)
            logger.info("Wrote cumulative_odds.csv with BFS fight-level data (including 'winner').")
            return final_df
        else:
            logger.info("No BFS data to write.")
            return pd.DataFrame()

    def selenium_search_and_click_fighter(self, search_url, fighter_name):
        self.driver.get(search_url)
        time.sleep(1)

        page_html = self.driver.page_source
        current_url = self.driver.current_url

        # check for no match
        if "No matching fighters or events found" in page_html:
            logger.info(f"[NO MATCH] BFS says no match for '{fighter_name}'.")
            snippet = page_html[:500]
            print(f"\n--- BFS snippet for {search_url} ---\n{snippet}\n--- end snippet ---\n")
            return None

        if "/fighters/" in current_url and "Showing results for search query" not in page_html:
            logger.info(f"[DIRECT PAGE] BFS => {current_url}")
            return FakeResponse(page_html, current_url)

        try:
            table_elem = WebDriverWait(self.driver, 5).until(
                EC.presence_of_element_located((By.XPATH, "//table[@class='content-list']"))
            )
            link_elems = table_elem.find_elements(By.XPATH, ".//tr/td/a")
            if not link_elems:
                logger.info("[NO LINKS] BFS search table had no <a> elements.")
                snippet = page_html[:500]
                print(f"\n--- BFS snippet for {search_url} ---\n{snippet}\n--- end snippet ---\n")
                return None

            link_elems[0].click()
            time.sleep(1)

            page_html_2 = self.driver.page_source
            current_url_2 = self.driver.current_url
            return FakeResponse(page_html_2, current_url_2)

        except Exception as e:
            logger.info(f"[CLICK ERROR] BFS search table not found or link click failed: {e}")
            snippet = page_html[:500]
            print(f"\n--- BFS snippet for {search_url} ---\n{snippet}\n--- end snippet ---\n")
            return None

    def parse_fighter_page(self, fighter_name, fake_response, known_fights):
        html_text = fake_response.text
        page_url = fake_response.url
        date_map = {}

        for (this_date, opp_name, wval) in known_fights:
            date_map.setdefault(this_date, {})[opp_name] = wval

        root = lxml.html.fromstring(html_text)
        table_list = root.xpath('//table[@class="team-stats-table"]')
        if not table_list:
            logger.info(f"[PARSE] No .team-stats-table for fighter={fighter_name}, url={page_url}")
            return []

        table_html = lxml.etree.tostring(table_list[0], encoding="unicode")
        try:
            raw_df = pd.read_html(table_html)[0]
        except ValueError:
            logger.info(f"[PARSE] read_html failed => {page_url}")
            return []

        if "Open" not in raw_df.columns:
            logger.info(f"[PARSE] No 'Open' column => {page_url}")
            return []

        out_rows = []
        row_count = len(raw_df)
        i = 0

        while i < row_count:
            if i + 1 >= row_count:
                break

            row_fighter = raw_df.iloc[i]
            row_opponent = raw_df.iloc[i+1]

            fighter_open_str   = str(row_fighter.get("Open", "0"))
            opponent_open_str  = str(row_opponent.get("Open", "0"))
            event_text = str(row_opponent.get("Event", ""))
            opp_name   = str(row_opponent.get("Matchup", "")).lower().strip()

            bfs_date = parse_bfs_date_str(event_text)
            if not bfs_date:
                i += 2
                continue

            if bfs_date not in date_map:
                i += 2
                continue

            matched_opponent = None
            possible_opps = date_map[bfs_date]
            foundKey = None
            for csv_opp, wval in possible_opps.items():
                if csv_opp in opp_name or opp_name in csv_opp:
                    foundKey = csv_opp
                    break

            if not foundKey:
                i += 2
                continue

            winner_val = possible_opps[foundKey]

            try:
                fighter_open_int = int(fighter_open_str)
            except:
                fighter_open_int = 0
            try:
                opp_open_int = int(opponent_open_str)
            except:
                opp_open_int = 0

            fighter_prob = american_odds_to_probability(fighter_open_int)
            opp_prob     = american_odds_to_probability(opp_open_int)

            out_rows.append({
                "fighter": fighter_name,
                "date": bfs_date.isoformat(),
                "opponent": foundKey,
                "opening_odds": fighter_open_int,
                "opponent_opening_odds": opp_open_int,
                "opening_probability": round(fighter_prob, 4),
                "opponent_opening_probability": round(opp_prob, 4),
                "winner": int(winner_val),
            })

            i += 2
        return out_rows

if __name__ == '__main__':
    if not os.path.exists("cumulative_style.csv"):
        print("cumulative_style.csv not found!")
        sys.exit(1)

    df = pd.read_csv("cumulative_style.csv")
    scraper = BestFightOddsScraper(df)
    final_df = scraper.run()
    if not final_df.empty:
        print("Extracted BFS data (first few rows):")
        print(final_df.head())
    print("Scraping complete.")
