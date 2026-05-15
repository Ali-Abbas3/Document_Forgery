import numpy as np
from PIL import Image, ImageChops, ImageEnhance
import io

def run_ela(image, quality=90):
    """
    Error Level Analysis (ELA) detects compression inconsistencies.
    Manipulated regions often compress differently than original regions.
    """
    # 1. Resave image at a specific quality
    original = image.convert("RGB")
    buffer = io.BytesIO()
    original.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    resaved = Image.open(buffer)

    # 2. Compute absolute difference between original and resaved
    ela_image = ImageChops.difference(original, resaved)

    # 3. Enhance difference for visualization
    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema])
    if max_diff == 0:
        max_diff = 1
    scale = 255.0 / max_diff
    
    # Apply scaling to make the differences visible
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)
    
    # 4. Calculate score based on mean error
    ela_array = np.array(ela_image)
    mean_diff = np.mean(ela_array) / 255.0 * 100
    
    # Score logic: Higher mean diff relative to a baseline suggests manipulation
    # Typically ELA scores are low (0.1-2%). We scale it for 0-100 score.
    score = min(100, mean_diff * 50) 
    
    level = "Low"
    if score > 60:
        level = "High"
    elif score > 30:
        level = "Medium"

    return {
        "score": score,
        "level": level,
        "mean_diff": mean_diff,
        "ela_image": ela_image,
        "ela_array": ela_array,
        "reason": "Bright spots in ELA map indicate higher compression error, common in manipulated regions.",
        "details": [
            f"Mean compression error: {mean_diff:.4f}%",
            "Uniformity: Areas with high brightness variance suggest splicing.",
            "Baseline: Original document areas usually have lower, uniform brightness."
        ]
    }
