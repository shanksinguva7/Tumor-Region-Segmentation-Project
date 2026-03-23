# Tumor Region Segmentation (Classical CV)

This project segments a bright lesion/mass from a **single MRI/CT slice** using:
1. Otsu thresholding
2. Morphological opening + closing
3. Connected components
4. Largest region selection
5. Bounding box + area + mean intensity reporting

## Files
- `segmentation_pipeline.py` (Python version)
- `segmentation_pipeline_matlab.m` (MATLAB version)
- `requirements.txt`

## Step 1: Install Python dependencies
```bash
pip install -r requirements.txt
```

## Step 2: Get one sample slice
Use any one of the following:
- A PNG/JPG/TIF brain slice
- A DICOM slice (`.dcm`)
- A NIfTI volume (`.nii` or `.nii.gz`) — script uses middle slice automatically

Place it in this folder, for example: `sample_slice.png`.

## Step 3: Run Python pipeline
```bash
python segmentation_pipeline.py --input sample_slice.png --output result.png
```

Optional tuning:
```bash
python segmentation_pipeline.py --input sample_slice.png --output result.png --min-size 150 --open-radius 2 --close-radius 5
```

## Step 4: MATLAB version
In MATLAB:
```matlab
segmentation_pipeline_matlab("sample_slice.png")
```
or
```matlab
segmentation_pipeline_matlab("sample_slice.dcm")
```

## Output
- Side-by-side figure: **Original** vs **Segmented**
- Printed metrics:
  - Largest region area (pixels)
  - Mean intensity
  - Bounding box
   # Sample Results
<img width="1850" height="644" alt="Screenshot 2026-03-22 071806" src="https://github.com/user-attachments/assets/2aa07a25-d5ba-4917-897d-c3dda0586889" />

## If segmentation is not ideal
- If too much noise: increase `--min-size` or `--open-radius`
- If lesion boundary is broken: increase `--close-radius`
- If lesion is missed entirely: inspect image contrast and try a better slice
