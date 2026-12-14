"""
GRefCOCO dataset utilities for SteerViT fine-tuning.

This module:
1. Adds manifest filenames to a GRefCOCO dataframe using ref_by_id.
2. Rasterises polygon segmentations into binary masks.
3. Applies deterministic image and matching mask transforms.
4. Converts the transformed mask into SteerViT's 24x24 (576-value)
   normalized foreground-area target.

Expected dataframe columns:
    ref_id, image_id, prompt, annotation

Expected annotation format:
    annotation["segmentation"] -> list of polygon coordinate lists

The image transform should be SteerViT's model.get_transforms().
The mask transform should use the same Resize + CenterCrop geometry,
with nearest-neighbour interpolation and no normalization.
"""

import os
from typing import Mapping, Any

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode




def add_manifest_filenames(dataframe, ref_by_id):
    """
    Add the original image filename from the GRefCOCO reference manifest.

    ref_by_id:
        Mapping from ref_id to the corresponding reference dictionary,
        where each dictionary contains "file_name".
    """
    filename_by_ref = {
        ref_id: ref["file_name"]
        for ref_id, ref in ref_by_id.items()
    }

    result = dataframe.copy()
    result["file_name"] = result["ref_id"].map(filename_by_ref)

    missing = result["file_name"].isna()
    if missing.any():
        missing_ids = result.loc[missing, "ref_id"].unique()[:10]
        raise ValueError(
            f"Could not find manifest filenames for "
            f"{missing.sum()} rows. Example ref_ids: {missing_ids}"
        )

    return result


def get_original_mask(image, annotation):
    """
    Rasterise polygon segmentation into a binary uint8 mask.

    Args:
        image: Original PIL image. Its dimensions determine mask dimensions.
        annotation: Annotation dictionary containing "segmentation".

    Returns:
        NumPy array of shape (height, width), with values 0 or 1.
    """
    width, height = image.size

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    segmentation = annotation["segmentation"]

    if not isinstance(segmentation, list):
        raise TypeError(
            "Expected polygon segmentation as a list, but received "
            f"{type(segmentation).__name__}."
        )

    for polygon in segmentation:
        # A valid polygon needs at least three (x, y) points.
        if len(polygon) < 6 or len(polygon) % 2 != 0:
            continue

        points = [
            (polygon[i], polygon[i + 1])
            for i in range(0, len(polygon), 2)
        ]

        draw.polygon(points, fill=1)

    return np.asarray(mask, dtype=np.uint8)


def make_mask_transform(img_res=336):
    """
    Matching deterministic geometry for masks.

    Keep this geometrically aligned with model.get_transforms():
        Resize(img_res) -> CenterCrop(img_res, img_res)

    Do not apply ImageNet normalization to masks.
    """
    return T.Compose([
        T.Resize(
            img_res,
            interpolation=InterpolationMode.NEAREST,
        ),
        T.CenterCrop((img_res, img_res)),
    ])


def generate_patch_target(mask, patch_size=14):
    """
    Convert a transformed binary pixel mask into SteerViT's patch target.

    For a 336x336 mask and patch_size=14:
        output shape = (24*24,) = (576,)

    Each value initially represents the foreground fraction in one patch.
    The vector is then normalized to sum to 1 for nonempty masks.
    Empty masks remain all zeros.
    """
    if isinstance(mask, Image.Image):
        mask_array = np.asarray(mask, dtype=np.float32)
    elif isinstance(mask, torch.Tensor):
        mask_array = mask.detach().cpu().numpy().astype(np.float32)
    else:
        mask_array = np.asarray(mask, dtype=np.float32)

    if mask_array.ndim != 2:
        raise ValueError(
            f"Expected a 2D mask, got shape {mask_array.shape}."
        )

    mask_tensor = torch.from_numpy(
        np.array(mask_array > 0, dtype=np.float32, copy=True)
    )

    height, width = mask_tensor.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Mask dimensions {(height, width)} must be divisible by "
            f"patch_size={patch_size}."
        )

    target = F.avg_pool2d(
        mask_tensor[None, None],
        kernel_size=patch_size,
        stride=patch_size,
    ).flatten()

    target = target / target.sum().clamp_min(1e-8)
    return target


class GRefCOCODataset(Dataset):
    """
    GRefCOCO dataset returning the fields expected by SteerViT training.

    Returned dictionary:
        image:             float tensor (3, img_res, img_res)
        prompt:            referring expression string
        target_pixel_wise: float tensor (img_res, img_res)
        target_patch_wise: float tensor (num_patches,)
        ref_id:            reference ID
        image_id:          image ID
    """

    def __init__(
        self,
        dataframe,
        image_dir,
        image_transform,
        mask_transform=None,
        patch_size=14,
        img_res=336,
    ):
        self.df = dataframe.reset_index(drop=True).copy()
        self.image_dir = image_dir
        self.image_transform = image_transform
        self.mask_transform = (
            mask_transform
            if mask_transform is not None
            else make_mask_transform(img_res)
        )
        self.patch_size = patch_size
        self.img_res = img_res

        required_columns = {
            "file_name",
            "prompt",
            "annotation",
            "ref_id",
            "image_id",
        }
        missing_columns = required_columns - set(self.df.columns)

        if missing_columns:
            raise ValueError(
                f"Dataframe is missing required columns: {missing_columns}. "
                "Call add_manifest_filenames() first if file_name is missing."
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        item = self.df.iloc[idx]

        image_path = os.path.join(
            self.image_dir,
            item["file_name"],
        )

        if not os.path.isfile(image_path):
            raise FileNotFoundError(image_path)

        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")

        # Rasterise the original polygon annotation at original image size.
        original_mask = get_original_mask(
            image,
            item["annotation"],
        )
        mask = Image.fromarray(original_mask)

        # Apply image and mask transforms with matching spatial geometry.
        image_tensor = self.image_transform(image)
        mask = self.mask_transform(mask)

        # Pixel-level binary target.
        target_pixel = torch.from_numpy(
            np.array(mask, dtype=np.float32, copy=True) > 0
        ).float()

        # Patch-level soft target, flattened to 576 values for 336/14.
        target_patch = generate_patch_target(
            target_pixel,
            patch_size=self.patch_size,
        )

        expected_size = (self.img_res, self.img_res)
        if tuple(image_tensor.shape[-2:]) != expected_size:
            raise ValueError(
                f"Image transform produced {tuple(image_tensor.shape[-2:])}, "
                f"expected {expected_size}."
            )

        if tuple(target_pixel.shape) != expected_size:
            raise ValueError(
                f"Mask transform produced {tuple(target_pixel.shape)}, "
                f"expected {expected_size}."
            )

        return {
            "image": image_tensor,
            "prompt": item["prompt"],
            "target_pixel_wise": target_pixel,
            "target_patch_wise": target_patch,
            "ref_id": item["ref_id"],
            "image_id": item["image_id"],
        }


def inspect_dataset_sample(dataset, idx=0):
    """Print basic shape and target checks for one dataset sample."""
    sample = dataset[idx]
    target = sample["target_patch_wise"]

    print(f"Dataset size:       {len(dataset)}")
    print(f"Image shape:        {tuple(sample['image'].shape)}")
    print(f"Pixel mask shape:   {tuple(sample['target_pixel_wise'].shape)}")
    print(f"Patch target shape: {tuple(target.shape)}")
    print(f"Pixel mask values:  {torch.unique(sample['target_pixel_wise']).tolist()}")
    print(f"Target sum:         {target.sum().item():.6f}")
    print(f"Prompt:             {sample['prompt']}")
    print(f"ref_id:             {sample['ref_id']}")
    print(f"image_id:           {sample['image_id']}")

    if target.numel() != 576:
        raise AssertionError(
            f"Expected 576 patch targets, got {target.numel()}."
        )

    if target.sum() > 0 and not torch.isclose(
        target.sum(),
        torch.tensor(1.0),
        atol=1e-5,
    ):
        raise AssertionError("Nonempty patch target does not sum to 1.")

    return sample


if __name__ == "__main__":
    print(
        "GRefCOCODataset utilities imported successfully. "
        "Instantiate GRefCOCODataset from your training notebook/script."
    )
