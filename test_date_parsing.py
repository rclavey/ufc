"""Offline regressions for dates; do not import or execute the network scraper."""
import ast
import re
import unittest
from datetime import datetime
from pathlib import Path


NAMES = {"convert_date_to_yyyy_mm_dd", "convert_date_to_dateobj", "days_between", "parse_dob_and_age"}
tree = ast.parse(Path(__file__).with_name("advanced_stats_scraper.py").read_text())
functions = ast.Module(body=[node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in NAMES], type_ignores=[])
scope = {"datetime": datetime, "re": re}
exec(compile(functions, "advanced_stats_scraper.py", "exec"), scope)
parse = scope["convert_date_to_yyyy_mm_dd"]
age = scope["parse_dob_and_age"]


class DateParsingTests(unittest.TestCase):
    def test_all_abbreviated_and_full_months(self):
        names = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
        for month, name in enumerate(names, 1):
            for spelling in (name, name[:3], name[:3].upper() + "."):
                with self.subTest(spelling=spelling):
                    self.assertEqual(parse(f"{spelling} 7, 1988"), f"1988-{month:02d}-07")

    def test_unknown_month_is_not_january(self):
        self.assertEqual(parse("Unknown 7, 1988"), "Unknown 7, 1988")
        self.assertEqual(age("DOB: Unknown 7, 1988", "2026-11-30"), "placeholder")

    def test_invalid_calendar_dates_remain_unavailable(self):
        self.assertIsNone(scope["convert_date_to_dateobj"]("Feb 29, 2001"))
        self.assertIsNone(scope["convert_date_to_dateobj"]("Apr 31, 1988"))
        self.assertEqual(parse("Feb 29, 2000"), "2000-02-29")

    def test_iso_whitespace_and_september_variant(self):
        self.assertEqual(parse("  Sep   7,  1988 "), "1988-09-07")
        self.assertEqual(parse("Sept. 7 1988"), "1988-09-07")
        self.assertEqual(parse("1988-09-07"), "1988-09-07")

    def test_age_uses_actual_birth_month(self):
        self.assertEqual(age("DOB: Jul 22, 1989", "2026-11-07"), str((datetime(2026, 11, 7) - datetime(1989, 7, 22)).days))

    def test_missing_and_future_birth_dates_are_unavailable(self):
        self.assertEqual(age("DOB: --", "2026-11-07"), "placeholder")
        self.assertEqual(age("DOB: Jan 1, 2030", "2026-11-07"), "placeholder")


if __name__ == "__main__":
    unittest.main()
