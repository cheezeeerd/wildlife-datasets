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
