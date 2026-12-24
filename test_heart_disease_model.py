import tempfile
import unittest
from pathlib import Path

import heart_disease_model as model


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.path = model.ROOT / "data/heart.csv"

    def test_holdout(self):
        train, test, y_train, y_test = model.split_data(self.path, 42)
        self.assertEqual((len(train), len(test)), (734, 184))
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertNotIn(model.TARGET, train.columns)
        self.assertAlmostEqual(y_train.mean(), y_test.mean(), places=2)
        self.assertTrue(test.equals(model.split_data(self.path, 42)[1]))

    def test_unseen_category_and_metrics(self):
        train, test, y_train, y_test = model.split_data(self.path, 42)
        search = model.tune(
            train, y_train, 42, {"randomforestclassifier__n_estimators": [4]}
        )
        test.loc[test.index[0], "Sex"] = "unseen"
        metrics, scores = model.evaluate(search, test, y_test)
        self.assertEqual(len(scores), len(test))
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), len(test))
        self.assertTrue(0 <= metrics["test_auc"] <= 1)

    def test_invalid_input(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.csv"
            for content in [
                "x,y\n1,0",
                "x,HeartDisease\n1,2",
                "x,HeartDisease\n1,1\n,0",
            ]:
                path.write_text(content)
                with self.assertRaises(ValueError):
                    model.split_data(path, 42)
