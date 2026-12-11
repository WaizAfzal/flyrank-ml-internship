import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd

import capstone_eval as model


class ForecastTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cut = date(2025, 7, 1)
        groups = [f"fictional-{n}" for n in range(35)]
        self.groups = [next(g for g in groups if model.held_out(g) == side)
                       for side in (False, True)]

    def panel(self):
        rows = []
        for group in self.groups:
            for page in ["steady", "declining"]:
                for offset in range(-89, 181):
                    level = 10 if page == "steady" else (20 if offset <= 0 else (8 if offset <= 90 else 0))
                    rows.append([group, page, self.cut + timedelta(days=offset), level])
        return pd.DataFrame(rows, columns=["client_hash_id", "content_hash_id", "report_date", "gsc_impressions"])

    def write_panel(self, data):
        path = self.root / "daily.parquet"
        with duckdb.connect() as con:
            con.from_df(data).write_parquet(str(path))
        return path

    def test_future_perturbation_cannot_change_features_or_membership_at_cutoff(self):
        data = self.panel()
        path = self.write_panel(data)
        before, eligible_before = model.daily(path, self.cut)
        data.loc[data.report_date > self.cut, "gsc_impressions"] = 100
        after, eligible_after = model.daily(self.write_panel(data), self.cut)
        pd.testing.assert_frame_equal(before[model.IDS + model.DAILY_FEATURES],
                                      after[model.IDS + model.DAILY_FEATURES])
        pd.testing.assert_frame_equal(eligible_before[model.IDS], eligible_after[model.IDS])
        self.assertFalse(before.decline.equals(after.decline))

    def test_missing_future_is_unknown_and_zero_is_observed(self):
        data = self.panel()
        remove = ((data.content_hash_id == "steady") & (data.report_date == self.cut + timedelta(days=90)))
        path = self.write_panel(data[~remove])
        complete, eligible = model.daily(path, self.cut)
        self.assertEqual((len(complete), len(eligible)), (2, 4))
        self.assertTrue(complete.decline.all())

    def test_duplicates_rejected(self):
        data = self.panel()
        with self.assertRaisesRegex(ValueError, "grain"):
            model.daily(self.write_panel(pd.concat([data, data.iloc[:1]])), self.cut)

    def test_daily_forecast_matures_before_testing_on_new_clients(self):
        path = self.write_panel(self.panel())
        with self.assertRaisesRegex(ValueError, "matured"):
            model.run_daily(path, self.cut, self.cut + timedelta(days=89))
        result, queue = model.run_daily(path, self.cut, self.cut + timedelta(days=90))
        self.assertEqual(set(queue.client_id), {self.groups[1]})
        self.assertEqual(result["train"]["positive"], 1)
        self.assertEqual(result["test"]["positive"], 1)
        self.assertEqual(result["test"]["incomplete_future"], 0)
        self.assertTrue(queue.decline_score.is_monotonic_decreasing)

    def test_starter_features_exclude_outcome_and_future_proxies(self):
        data = pd.DataFrame([["fake", "a", 10, 2, 3, 8], ["fake", "b", 0, 0, 0, 0]],
                            columns=model.IDS + model.STARTER_FEATURES + ["impressions_last_30d"])
        path = self.root / "fixture.csv"
        data.to_csv(path, index=False)
        before = model.starter(path)
        data["trend_pct"] = -99
        data["impressions_last_30d"] = 0
        data.to_csv(path, index=False)
        after = model.starter(path)
        pd.testing.assert_frame_equal(before[model.STARTER_FEATURES], after[model.STARTER_FEATURES])
        self.assertEqual(before.decline.tolist(), [False])
        self.assertEqual(after.decline.tolist(), [True])

    def test_overlap_is_rejected(self):
        frame = pd.DataFrame({"client_id": ["shared"]})
        with self.assertRaisesRegex(ValueError, "overlap"):
            model.evaluate(frame, frame, [])


if __name__ == "__main__":
    unittest.main()

