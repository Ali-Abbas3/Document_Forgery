import numpy as np
import cv2
from PIL import Image
import os

def generate_heatmap_overlay(original_image, ela_array, noise_array, output_dir="outputs", filename="heatmap.png"):
    """
    Fuses ELA and Noise analysis into a single visual heatmap overlay.
    """
    # 1. Prepare original image as base
    base = np.array(original_image.convert("RGB"))
    H, W, _ = base.shape
    
    # 2. Resize analysis arrays to match original if needed
    ela_res = cv2.resize(ela_array.mean(axis=2) if len(ela_array.shape)==3 else ela_array, (W, H))
    noise_res = cv2.resize(noise_array, (W, H))
    
    # 3. Fuse scores (weighted average)
    # Give ELA more weight for localization
    fused = (ela_res * 0.7 + noise_res * 0.3)
    
    # Normalize for color mapping
    fused_norm = cv2.normalize(fused, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # 4. Create heatmap (Jet colormap)
    heatmap = cv2.applyColorMap(fused_norm, cv2.COLORMAP_JET)
    
    # 5. Overlay on original (blending)
    overlay = cv2.addWeighted(base, 0.6, heatmap, 0.4, 0)
    
    # 6. Find "Hotspots" (Contour detection on suspicious regions)
    _, thresh = cv2.threshold(fused_norm, 180, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw red boxes around hotspots
    hotspot_count = 0
    total_area = W * H
    suspicious_area = 0
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > (total_area * 0.001): # Ignore tiny specs
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), (255, 0, 0), 2)
            hotspot_count += 1
            suspicious_area += area
            
    # Save result
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    save_path = os.path.join(output_dir, filename)
    cv2.imwrite(save_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    
    return {
        "overlay_image": Image.fromarray(overlay),
        "heatmap_image": Image.fromarray(heatmap),
        "hotspot_count": hotspot_count,
        "coverage_pct": (suspicious_area / total_area) * 100,
        "saved_path": save_path
    }
