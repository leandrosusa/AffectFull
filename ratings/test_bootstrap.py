"""Fictional data for exercising the paired bootstrap. No study records are loaded."""

import unittest

import pandas as pd

if __package__:
    from .bootstrap import paired_bootstrap
else:
    from bootstrap import paired_bootstrap


def example():
    images, ratings = [], []
    for i in range(6):
        for g, label in enumerate(["sdxl", "zimage_replication"]):
            key = f"example-{i}-{g}"
            images.append(
                dict(
                    blind_id=key,
                    generator=label,
                    pair_id=f"pair-{i}",
                    sample_component="representative",
                    cell_id=f"target-{i // 2}",
                    target_valence=3 + i // 2,
                    target_arousal=4,
                )
            )
            for j in range(10):
                if (i + g + j) % 5 == 0:
                    continue
                ratings.append(
                    dict(
                        blind_id=key,
                        rater_id=f"example-rater-{j}",
                        valence=2 + ((i + j + g) % 5),
                        arousal=2 + ((2 * i + j) % 4) + g,
                    )
                )
    return pd.DataFrame(ratings), pd.DataFrame(images)


class TestBootstrap(unittest.TestCase):
    def test_paired(self):
        ratings, images = example()
        result = paired_bootstrap(ratings, images, draws=200)
        self.assertEqual(result["matched_pairs"], 6)
        self.assertEqual(result, paired_bootstrap(ratings.iloc[::-1], images, draws=200))
        # Reference implementation run on this same artificial panel.
        self.assertAlmostEqual(result["distance_difference"], 0.0027324690177443676)
        self.assertAlmostEqual(result["distance_ci_low"], -0.07059749965798727)
        self.assertAlmostEqual(result["distance_ci_high"], 0.07966595503000683)
        self.assertAlmostEqual(result["hit_rate_difference"], 0)
        self.assertAlmostEqual(result["hit_ci_low"], -2 / 3)
        self.assertAlmostEqual(result["hit_ci_high"], 0.5)

    def test_identical_generators(self):
        ratings, images = example()
        ratings["valence"] = 4
        ratings["arousal"] = 5
        result = paired_bootstrap(ratings, images, draws=100)
        for key in [
            "distance_difference",
            "hit_rate_difference",
            "distance_ci_low",
            "distance_ci_high",
            "hit_ci_low",
            "hit_ci_high",
        ]:
            self.assertEqual(result[key], 0)

    def test_duplicate_rating(self):
        ratings, images = example()
        with self.assertRaises(ValueError):
            paired_bootstrap(pd.concat([ratings, ratings.iloc[:1]]), images)

    def test_missing_partner(self):
        ratings, images = example()
        images.loc[0, "sample_component"] = "diagnostic"
        with self.assertRaises(ValueError):
            paired_bootstrap(ratings, images)


if __name__ == "__main__":
    unittest.main()
