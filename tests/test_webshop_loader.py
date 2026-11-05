import unittest

from benchmarks.webshop.loader import load_webshop_tasks


class WebshopLoaderTests(unittest.TestCase):
    def test_fixed_test_subset_has_500_tasks(self) -> None:
        config = {
            "dataset": {
                "split_name": "test",
                "fixed_eval_subset_size": 500,
            }
        }
        tasks = load_webshop_tasks(config)

        self.assertEqual(len(tasks), 500)
        self.assertEqual(tasks[0]["task_id"], "goal_0000")
        self.assertEqual(tasks[0]["goal_index"], 0)
        self.assertEqual(tasks[-1]["task_id"], "goal_0499")
        self.assertEqual(tasks[-1]["goal_index"], 499)

    def test_non_500_subset_size_rejected(self) -> None:
        config = {
            "dataset": {
                "split_name": "test",
                "fixed_eval_subset_size": 100,
            }
        }
        with self.assertRaises(ValueError):
            load_webshop_tasks(config)


if __name__ == "__main__":
    unittest.main()
