import argparse
from pathlib import Path
from typing import Any, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage import color, exposure, filters, measure, morphology, util


def load_image_slice(path: Path) -> np.ndarray:
    """Load a single 2D image slice from common medical/image formats."""
    suffix = path.suffix.lower()

    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        from imageio.v3 import imread

        img = imread(path)
        if img.ndim == 3:
            if img.shape[2] == 4:          # RGBA → drop alpha channel
                img = img[:, :, :3]
            img = color.rgb2gray(img)
        return util.img_as_float(img)

    if suffix == ".dcm":
        try:
            import pydicom
        except ImportError as exc:
            raise ImportError("Install pydicom to read DICOM files: pip install pydicom") from exc

        ds = pydicom.dcmread(str(path))
        img = ds.pixel_array.astype(np.float32)
        img = img - img.min()
        if img.max() > 0:
            img = img / img.max()
        return img

    is_nii = suffix == ".nii" or path.name.endswith(".nii.gz")
    if is_nii:
        try:
            import nibabel as nib
        except ImportError as exc:
            raise ImportError("Install nibabel to read NIfTI files: pip install nibabel") from exc

        nii = nib.load(str(path))
        vol = nii.get_fdata().astype(np.float32)
        if vol.ndim != 3:
            raise ValueError("Expected a 3D NIfTI volume.")
        z = vol.shape[2] // 2
        img = vol[:, :, z]
        img = img - img.min()
        if img.max() > 0:
            img = img / img.max()
        return img

    raise ValueError(f"Unsupported file type: {path.suffix}")


def segment_largest_region(
    image: np.ndarray,
    min_object_size: int = 150,
    opening_radius: int = 2,
    closing_radius: int = 5,
) -> Tuple[np.ndarray, np.ndarray, float, Any]:
    """Two-pass segmentation: isolate brain from background, then isolate hyperintense tumour."""

    # --- Pass 1: Brain mask — separate dark background from brain tissue via Otsu ---
    brain_thresh = filters.threshold_otsu(image)
    brain_mask = image > brain_thresh
    brain_mask = morphology.remove_small_objects(brain_mask, min_size=min_object_size)
    brain_mask = ndi.binary_fill_holes(brain_mask)

    # --- Pass 2: Tumour mask — top 8% brightest pixels *within* the brain ---
    brain_pixels = image[brain_mask]
    tumor_thresh = np.percentile(brain_pixels, 92)
    binary = (image > tumor_thresh) & brain_mask

    # Morphological cleanup
    selem_open = morphology.disk(opening_radius)
    selem_close = morphology.disk(closing_radius)
    cleaned = morphology.opening(binary, selem_open)
    cleaned = morphology.closing(cleaned, selem_close)
    cleaned = morphology.remove_small_objects(cleaned, min_size=min_object_size)
    cleaned = ndi.binary_fill_holes(cleaned)

    labels = measure.label(cleaned, connectivity=2)
    regions = measure.regionprops(labels, intensity_image=image)
    if not regions:
        raise RuntimeError("No regions detected. Try lower min_object_size or adjust morphology radii.")

    # Pick the region with the highest mean intensity — that is the tumour
    largest = max(regions, key=lambda r: r.intensity_mean)
    return labels, cleaned, tumor_thresh, largest





def main() -> None:
    parser = argparse.ArgumentParser(description="Tumor Region Segmentation (classical CV pipeline)")
    parser.add_argument("--input", required=True, help="Path to a single MRI/CT slice (png/jpg/tif/dcm/nii/nii.gz)")
    parser.add_argument("--output", default="segmentation_result.png", help="Path to save side-by-side output")
    parser.add_argument("--min-size", type=int, default=150, help="Minimum area to keep connected components")
    parser.add_argument("--open-radius", type=int, default=2, help="Disk radius for morphological opening")
    parser.add_argument("--close-radius", type=int, default=5, help="Disk radius for morphological closing")
    args = parser.parse_args()

    image_path = Path(args.input)
    if not image_path.exists():
        raise FileNotFoundError(f"Input not found: {image_path}")

    image = load_image_slice(image_path)
    labels, binary_mask, otsu_thresh, largest = segment_largest_region(
        image,
        min_object_size=args.min_size,
        opening_radius=args.open_radius,
        closing_radius=args.close_radius,
    )

    minr, minc, maxr, maxc = largest.bbox
    area = largest.area
    mean_intensity = largest.intensity_mean
    mask_largest = labels == largest.label

    # --- Build the 3-panel figure (dark background to match reference) ---
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.patch.set_facecolor("black")

    # Panel 1 — Original MRI Slice
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original MRI Slice", color="white", fontsize=11)
    axes[0].axis("off")

    # Panel 2 — Binary Mask
    axes[1].imshow(mask_largest, cmap="gray")
    axes[1].set_title(
        f"Tumour Mask  (Threshold={otsu_thresh:.3f})\n+ Morphological Opening & Closing",
        color="white", fontsize=11,
    )
    axes[1].axis("off")

    # Panel 3 — Segmented Tumour: original + pink overlay + green bbox + annotation
    axes[2].imshow(image, cmap="gray")

    # Pink/red tumour highlight
    pink_overlay = np.zeros((*image.shape, 4), dtype=np.float32)
    pink_overlay[mask_largest, 0] = 1.0   # R
    pink_overlay[mask_largest, 1] = 0.27  # G  (salmon-pink)
    pink_overlay[mask_largest, 2] = 0.27  # B
    pink_overlay[mask_largest, 3] = 0.55  # alpha
    axes[2].imshow(pink_overlay)

    # Green bounding box
    import matplotlib.patches as mpatches
    rect = mpatches.Rectangle(
        (minc, minr), maxc - minc, maxr - minr,
        linewidth=2, edgecolor="#00ff00", facecolor="none",
    )
    axes[2].add_patch(rect)

    # Annotation text inside the bounding box (top-right corner)
    axes[2].text(
        maxc - 4, minr + 10,
        f"Area: {int(area)} px  |  Mean I: {mean_intensity:.3f}",
        color="white", fontsize=7, ha="right", va="top",
        bbox=dict(facecolor="#00aa00", edgecolor="none", alpha=0.75, pad=2),
    )

    axes[2].set_title(
        "Segmented Tumour\n(highest-intensity region)",
        color="white", fontsize=11,
    )
    axes[2].axis("off")

    fig.tight_layout(pad=1.0)
    plt.savefig(args.output, dpi=160, bbox_inches="tight", facecolor="black")
    plt.show()

    print("Largest Region Metrics")
    print(f"Area (pixels): {int(area)}")
    print(f"Mean intensity: {mean_intensity:.6f}")
    print(f"Bounding box (min_row, min_col, max_row, max_col): {largest.bbox}")
    print(f"Output saved to: {args.output}")


if __name__ == "__main__":
    main()
