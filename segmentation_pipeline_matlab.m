% Tumor Region Segmentation using Thresholding + Morphology (MATLAB)
% Usage:
%   segmentation_pipeline_matlab("path_to_slice.png")
%   segmentation_pipeline_matlab("path_to_slice.dcm")

function segmentation_pipeline_matlab(inputPath)
    if nargin < 1
        error("Please provide an input image path.");
    end

    inputPath = string(inputPath);

    if endsWith(inputPath, '.dcm')
        I = dicomread(inputPath);
    else
        I = imread(inputPath);
    end

    if ndims(I) == 3
        I = rgb2gray(I);
    end

    I = mat2gray(I);

    % 1) Otsu thresholding
    BW = imbinarize(I);

    % 2) Morphological cleanup (opening + closing) and remove tiny noise
    BW = imopen(BW, strel("disk", 2));
    BW = imclose(BW, strel("disk", 5));
    BW = bwareaopen(BW, 100);
    BW = imfill(BW, "holes");

    % 3) Connected components and region stats
    CC = bwconncomp(BW);
    if CC.NumObjects == 0
        error("No connected regions found. Tune morphology/area thresholds.");
    end

    stats = regionprops(CC, I, "Area", "BoundingBox", "MeanIntensity");
    allAreas = [stats.Area];
    [~, idxLargest] = max(allAreas);
    largest = stats(idxLargest);

    % 4) Visualization: original vs segmented with bounding box
    figure("Name", "Tumor Region Segmentation", "Color", "w");

    subplot(1, 2, 1);
    imshow(I, []);
    title("Original Slice");

    subplot(1, 2, 2);
    imshow(I, []);
    hold on;

    largestMask = false(size(BW));
    largestMask(CC.PixelIdxList{idxLargest}) = true;
    h = imshow(label2rgb(uint8(largestMask), "autumn", "k", "shuffle"));
    set(h, "AlphaData", 0.35 * largestMask);

    rectangle("Position", largest.BoundingBox, "EdgeColor", "r", "LineWidth", 2);
    title(sprintf("Segmented Largest Region | Area=%d px, Mean=%.4f", ...
        largest.Area, largest.MeanIntensity));
    hold off;

    fprintf("Largest Region Metrics\n");
    fprintf("Area (pixels): %d\n", largest.Area);
    fprintf("Mean intensity: %.6f\n", largest.MeanIntensity);
    fprintf("BoundingBox [x y w h]: [%.2f %.2f %.2f %.2f]\n", largest.BoundingBox);
end
