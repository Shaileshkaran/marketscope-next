import unittest
from datetime import date

from engine.nse_calendar import adjust_to_prev_trading_day, get_holiday_name, is_nse_trading_day


class NseCalendarTests(unittest.TestCase):
    def test_known_holiday_is_not_a_trading_day(self):
        self.assertEqual(get_holiday_name("2026-03-26"), "Shri Ram Navami")
        self.assertFalse(is_nse_trading_day("2026-03-26"))

    def test_expiry_adjusts_to_previous_trading_day(self):
        self.assertEqual(adjust_to_prev_trading_day(date(2026, 3, 26)), date(2026, 3, 25))
        self.assertEqual(adjust_to_prev_trading_day(date(2026, 3, 28)), date(2026, 3, 27))


if __name__ == "__main__":
    unittest.main()
