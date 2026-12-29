import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from wildlife_datasets.datasets import WildlifeDataset
from wildlife_datasets.detection import load_segmentation, run_detection


class TestLoadSegmentation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.file_name = os.path.join(self.tmp.name, "segmentation.csv")
        self.metadata = pd.DataFrame({"image_id": ["a", "b"], "path": ["a.jpg", "b.jpg"], "identity": [1, 2]})

    def test_no_detections(self):
        dataset = WildlifeDataset(root=self.tmp.name, df=self.metadata, check_files=False)
        model = Mock()
        model.predict.return_value = [SimpleNamespace(masks=None, names={})]
        detections = run_detection(dataset, model)
        detections.to_csv(self.file_name, index=False)

        result = load_segmentation(self.metadata, self.file_name)
        pd.testing.assert_frame_equal(result[self.metadata.columns], self.metadata)
        self.assertTrue(np.isnan(result["bbox"].tolist()).all())
        self.assertTrue(result["segmentation"].isna().all())

    def test_cached_images_without_detections(self):
        # The cache can also contain an explicit row with no box for each image.
        cols = ["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
        self.metadata.reindex(columns=cols).to_csv(self.file_name, index=False, na_rep="NA")
        result = load_segmentation(self.metadata, self.file_name)
        self.assertEqual(result["image_id"].tolist(), ["a", "b"])
        self.assertTrue(np.isnan(result["bbox"].tolist()).all())

    def test_empty_subset_and_duplicate_empty_rows(self):
        metadata = self.metadata.astype({"image_id": "string"})
        cols = ["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]
        metadata.iloc[[0, 0]].reindex(columns=cols).to_csv(self.file_name, index=False)
        result = load_segmentation(metadata.iloc[:0], self.file_name)
        self.assertTrue(result.empty)
        self.assertIn("bbox", result)
        with self.assertRaisesRegex(ValueError, "multiple nan bounding boxes"):
            load_segmentation(metadata, self.file_name)

    def test_image_ids_with_and_without_boxes(self):
        for ids in (["001", "1"], ["NA", "a"], [1, 2]):
            with self.subTest(ids=ids):
                metadata = self.metadata.assign(image_id=ids)
                boxes = pd.DataFrame(
                    {"image_id": [ids[0]] * 2, "bbox_x": [1, 2], "bbox_y": 3, "bbox_w": 4, "bbox_h": 5}
                )
                boxes.to_csv(self.file_name, index=False)

                result = load_segmentation(metadata, self.file_name)
                self.assertEqual(result["path"].tolist(), ["a.jpg", "a.jpg", "b.jpg"])
                self.assertTrue(result["image_id"].is_unique)
                self.assertTrue(result["image_id"].iloc[:2].str.startswith(f"{ids[0]}_").all())
                self.assertEqual(result["image_id"].iloc[2], str(ids[1]))
                self.assertEqual(metadata["image_id"].tolist(), ids)


class TestRunDetection(unittest.TestCase):
    def test_include_empty_skips_failed_predictions(self):
        metadata = pd.DataFrame(
            {"image_id": ["a", "b", "c"], "path": ["a.jpg", "b.jpg", "c.jpg"], "identity": [1, 2, 3]}
        )
        model = Mock()
        model.predict.side_effect = [
            [SimpleNamespace(masks=None, names={})],
            OSError("Image unavailable"),
            [SimpleNamespace(masks=SimpleNamespace(data=[]), names={})],
        ]
        with tempfile.TemporaryDirectory() as root:
            dataset = WildlifeDataset(root=root, df=metadata, check_files=False)
            with self.assertLogs("wildlife_datasets.detection", "WARNING") as logs:
                result = run_detection(dataset, model, include_empty=True)

        self.assertIn("b.jpg", logs.output[0])
        self.assertEqual(result["image_id"].tolist(), ["a", "c"])
        self.assertTrue(result.drop(columns="image_id").isna().all().all())

    def test_boxes_and_labels_keep_their_image_ids(self):
        ids = [2**63 + 1, 2**63 + 2]
        metadata = pd.DataFrame({"image_id": ids, "path": ["a.jpg", "b.jpg"], "identity": [1, 2]})
        mask = Mock()
        mask.detach.return_value.cpu.return_value.numpy.return_value = np.ones((4, 6))
        box = SimpleNamespace(xyxy=np.array([[1.0, 0.0, 5.0, 3.0]]), conf=np.array([0.75]), cls=np.array([0]))
        model = Mock()
        model.predict.return_value = [
            SimpleNamespace(masks=SimpleNamespace(data=[mask]), orig_shape=(4, 6), boxes=[box], names={0: "head"})
        ]
        with tempfile.TemporaryDirectory() as root:
            dataset = WildlifeDataset(root=root, df=metadata, check_files=False)
            result = run_detection(dataset, model)

        self.assertEqual(result["image_id"].tolist(), ids)
        self.assertEqual(result["bbox_w"].tolist(), [4.0, 4.0])
        self.assertEqual(result["bbox_h"].tolist(), [3.0, 3.0])
        self.assertEqual(result["score"].tolist(), [0.75, 0.75])
        self.assertEqual(result["label"].tolist(), ["head", "head"])
