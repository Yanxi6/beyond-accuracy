"""Small deterministic tests. No network access or raw student data required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix, precision_score, recall_score

from dataset import KEY, bands, check_features, prepare, source_tables
from experiment import CANDIDATES, PLAIN, TUNED, fit_predict, pipeline
from metrics import GRID, decide, evaluate, matrix, paired_intervals, scores, select_cutoff


class DataTests(unittest.TestCase):
    def test_fractional_bands(self):
        actual = bands([2, 4, 4.33, 4.5, 5, 7, 7.01, 10])
        np.testing.assert_array_equal(actual, [0, 0, 1, 1, 1, 1, 2, 2])

    def test_invalid_ratings(self):
        for v in [np.nan, 0, 11]:
            with self.assertRaises(ValueError):
                bands([v])

    def test_exclude_sources_and_identifiers(self):
        for name in ["Dalc", " Walc", "Week_Alc", "risk_level", "student_id", "group_id"]:
            with self.assertRaises(ValueError):
                check_features(pd.DataFrame({name: [1]}))

    def test_bad_cache(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "wrong.zip"
            path.write_bytes(b"wrong source")
            with self.assertRaises(ValueError):
                source_tables(path)

    def test_same_subject_repetitions_are_flagged(self):
        base = dict.fromkeys(KEY, "example")
        data = pd.DataFrame([dict(base, subject=s, Dalc=2, Walc=w)
                             for s, w in [("mat", 2), ("por", 3)]])
        X, y, flag = prepare(data)
        self.assertEqual(len(X), 1)
        self.assertEqual(y.tolist(), [1])
        self.assertEqual(X.subject.iloc[0], "both")
        self.assertFalse(flag[0])
        self.assertTrue(prepare(pd.concat([data, data.iloc[:1]]))[2][0])
        self.assertFalse({"Dalc", "Walc"} & set(X.columns))


class EvaluationTests(unittest.TestCase):
    def test_boundary_and_argmax_fallback(self):
        p = np.array([[.50, .25, .25], [.51, .25, .24], [.30, .31, .39]])
        self.assertEqual(decide(p, .25).tolist(), [2, 0, 2])
        self.assertEqual(decide(p, .4).tolist(), [0, 0, 2])

    def test_probabilities_are_valid(self):
        for bad in [[.1, .2], [np.nan, 1, 0], [1, .2, -.2], [.1, .1, .1]]:
            with self.assertRaises(ValueError):
                evaluate([0], [bad])

    def test_bad_labels_or_prediction_shape(self):
        for label in [1.5, 3, -1]:
            with self.assertRaises(ValueError):
                evaluate([label], [[.2, .5, .3]])
        with self.assertRaises(ValueError):
            evaluate([1], [[.2, .5, .3]], [1, 1])

    def test_no_flags(self):
        row = evaluate([0, 1, 2], [[1, 0, 0]] * 3)
        self.assertEqual((row["precision_2"], row["recall_2"], row["cost"]), (0, 0, 5))

    def test_reference_notebook_counts(self):
        for cm, expected in [([[59, 8, 2], [14, 7, 4], [2, 2, 2]], (2, 6, 26)),
                             ([[52, 12, 5], [12, 6, 7], [2, 1, 3]], (3, 12, 27))]:
            r = scores(np.array(cm))
            self.assertEqual((r["hits"], r["false_alarms"], r["cost"]), expected)

    def test_matches_sklearn(self):
        rng = np.random.default_rng(42)
        y = rng.integers(0, 3, size=160)
        p = rng.dirichlet([1, 2, 1], size=len(y))
        for t in (None, .05, .25, .50):
            pred = decide(p, t)
            m = evaluate(y, p, pred)
            np.testing.assert_array_equal(matrix(y, pred), confusion_matrix(y, pred))
            self.assertAlmostEqual(m["macro_f1"], f1_score(y, pred, average="macro"))
            self.assertAlmostEqual(m["precision_2"], precision_score(y == 2, pred == 2))
            self.assertAlmostEqual(m["recall_2"], recall_score(y == 2, pred == 2))
            self.assertAlmostEqual(m["log_loss"], evaluate(y, p)["log_loss"])

    def test_cutoff_selection_and_tie(self):
        y = np.arange(3)
        threshold, rows = select_cutoff(y, np.eye(3))
        self.assertIsNone(threshold)
        self.assertEqual(len(rows), len(GRID) + 1)
        threshold, _ = select_cutoff(y, [[.8, .1, .1], [.2, .7, .1], [.5, .2, .3]])
        self.assertIn(threshold, GRID)
        self.assertTrue(.10 < threshold <= .30)

    def test_paired_bootstrap_equal_predictions(self):
        y = np.array([0, 0, 1, 1, 2])
        for r in paired_intervals(y, y, y, draws=15):
            self.assertEqual((r["change"], r["low"], r["high"]), (0, 0, 0))


class ModelTests(unittest.TestCase):
    def test_training_and_validation_must_be_disjoint(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit_predict(None, None, [1, 2], [2, 3], "XGB")

    def test_weighted_arm_uses_no_sampler(self):
        X = pd.DataFrame({"n": [2], "category": ["b"]})
        self.assertEqual(pipeline(X, "XGB weighted").named_steps["resample"], "passthrough")

    def test_all_models_handle_an_unseen_category(self):
        y = np.repeat([0, 1, 2], [24, 16, 8])
        X = pd.DataFrame({"a": np.arange(48), "b": ["x", "y"] * 23 + ["new"] * 2})
        for name in CANDIDATES:
            with self.subTest(model=name):
                p = fit_predict(X, y, np.arange(46), np.arange(46, 48), name)
                self.assertEqual(p.shape, (2, 3))
                np.testing.assert_allclose(p.sum(axis=1), 1, atol=1e-6)

    def test_saved_results_match_all_matrices(self):
        for folder in (Path(__file__).resolve().parents[1] / "results").iterdir():
            if not folder.is_dir():
                continue
            df = pd.read_csv(folder / "results.csv", index_col="model")
            matrices = json.loads((folder / "matrices.json").read_text())
            self.assertEqual(set(matrices), set([*CANDIDATES, PLAIN, TUNED]))
            self.assertEqual(df.loc[PLAIN, "log_loss"], df.loc[TUNED, "log_loss"])
            for name, cm in matrices.items():
                for metric, expected in scores(np.array(cm)).items():
                    self.assertAlmostEqual(df.loc[name, metric], expected, places=7)
