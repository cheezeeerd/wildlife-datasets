import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import pandas as pd

from wildlife_datasets.analysis import display_statistics


def summary(df, **kwargs):
    output = StringIO()
    with patch.object(pd.Series, "plot"), redirect_stdout(output):
        display_statistics(df, **kwargs)
    return [" ".join(line.split()) for line in output.getvalue().splitlines()]


class TestDisplayStatistics(unittest.TestCase):
    def test_count_source_videos_once_and_skip_snapshots(self):
        df = pd.DataFrame(
            {
                "identity": ["fish1", "fish2", "fish1", "unknown", "fish1"],
                "video": pd.array([1, 1, 1, 2, None], dtype="Int64"),
            }
        )
        self.assertIn("Number of videos 2", summary(df))

    def test_counts_known_animals_only(self):
        df = pd.DataFrame({"animal": pd.Categorical(["a", "a", "b", "?", None], categories=["a", "b", "c", "?"])})
        result = summary(df, unknown_name="?", col_label="animal")
        self.assertIn("Number of identities 2", result)
        self.assertIn("Number of animals with one image 1", result)
        self.assertIn("Number of unidentified animals 2", result)

    def test_span_is_within_one_known_identity(self):
        df = pd.DataFrame(
            {
                "animal": ["a", "b", "a", "?", "?"],
                "date": ["2025-01-01", "2020-01-01", "2025-04-02", "2010-01-01", "2025-07-01"],
            }
        )
        self.assertIn("Images span 3.0 months", summary(df, col_label="animal", unknown_name="?"))

    def test_omit_span_without_dated_identified_images(self):
        df = pd.DataFrame({"identity": ["a", "unknown"], "date": [None, "2025-01-01"]})
        self.assertFalse(any(line.startswith("Images span") for line in summary(df)))
