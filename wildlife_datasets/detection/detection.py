import logging
import os

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mask_utils
from tqdm import tqdm

from ..datasets import WildlifeDataset, utils

logger = logging.getLogger(__name__)


def load_segmentation(metadata: pd.DataFrame, file_name: str) -> pd.DataFrame:
    # Keep leading zeros in string IDs. If pandas treated an ID like "NA" as missing,
    # read that column literally without changing how missing boxes and masks are parsed.
    string_ids = pd.api.types.is_string_dtype(metadata["image_id"])
    segmentation = pd.read_csv(file_name, dtype={"image_id": str} if string_ids else None)
    if string_ids and segmentation["image_id"].isna().any():
        ids = pd.read_csv(file_name, usecols=["image_id"], dtype=str, keep_default_na=False)
        segmentation["image_id"] = ids["image_id"]

    # Fix segmentation as a dict
    if "segmentation" in segmentation.columns:
        segmentation["segmentation"] = segmentation["segmentation"].apply(utils.parse_bbox_mask)

    # Merge metadata and segmentation (may result in nans in segmentations)
    cols = ["bbox_x", "bbox_y", "bbox_w", "bbox_h"]
    if metadata.empty:
        segmentation = segmentation.iloc[:0].astype({"image_id": metadata["image_id"].dtype})
    metadata = pd.merge(metadata, segmentation, on="image_id", how="left")
    metadata["bbox"] = metadata[cols].to_numpy().tolist()

    # Check that there is no image_id with two nans
    mask = metadata[cols].isnull().all(axis=1)
    if metadata.loc[mask, "image_id"].dropna().duplicated().any():
        raise ValueError("There is image_id with multiple nan bounding boxes")

    # Generate new image IDs only for detections with a bounding box.
    if not mask.all():
        cols_enhanced = ["image_id"] + cols
        new_image_id = metadata.loc[~mask, cols_enhanced].round(2).astype(str).agg("_".join, axis=1)
        new_image_id = utils.get_persistent_id(new_image_id)
        metadata["image_id"] = metadata["image_id"].astype(str)
        metadata.loc[~mask, "image_id"] = metadata.loc[~mask, "image_id"] + "_" + new_image_id

    # Finalize the dataframe
    metadata = metadata.drop(cols, axis=1)
    metadata = metadata.reset_index(drop=True)
    return metadata


def run_detection(dataset: WildlifeDataset, model, *, include_empty: bool = False) -> pd.DataFrame:
    """Return one row per detected mask.

    With include_empty, also return a row with only the image ID when prediction
    succeeds but finds no masks. Failed images are omitted so they can be retried.
    """
    root = dataset.get_root()
    detections = []
    for _, df_row in tqdm(dataset.df.iterrows(), total=len(dataset)):
        file_name = os.path.join(root, df_row["path"])
        try:
            result = model.predict(source=file_name, verbose=False, save=False, show=False)[0]
        except Exception as error:
            logger.warning("Detection failed for %s: %s", file_name, error)
            continue
        if result.masks is None or len(result.masks.data) == 0:
            if include_empty:
                detections.append({"image_id": df_row["image_id"]})
            continue

        shape = result.orig_shape
        for box, mask in zip(result.boxes, result.masks.data):
            mask = mask.detach().cpu().numpy().astype(np.uint8)
            mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            rle = mask_utils.encode(np.asfortranarray(mask))
            rle["counts"] = rle["counts"].decode("ascii")

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {
                    "image_id": df_row["image_id"],
                    "bbox_x": x1,
                    "bbox_y": y1,
                    "bbox_w": x2 - x1,
                    "bbox_h": y2 - y1,
                    "segmentation": rle,
                    "score": box.conf.item(),
                    "label": result.names[int(box.cls.item())],
                }
            )

    columns = ["image_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "segmentation", "score", "label"]
    return pd.DataFrame(detections, columns=columns)
