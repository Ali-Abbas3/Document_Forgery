import numpy as np
import cv2
from PIL import Image

def run_noise_analysis(image):
    """
    Analyzes noise residuals. Real cameras have uniform noise across the sensor.
    Spliced or AI-generated patches often have inconsistent noise variance.
    """
    img_np = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    
    # 1. Estimate local noise variance using a Laplacian filter
    # High pass filter to remove content and keep noise
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    noise_residual = np.abs(laplacian)
    
    # 2. Compute local variance in 8x8 blocks
    # We use a simple blur as a proxy for local energy of noise
    noise_variance = cv2.GaussianBlur(noise_residual, (15, 15), 0)
    
    # Normalize for display (Inferno-like palette)
    noise_norm = cv2.normalize(noise_variance, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    noise_map_colored = cv2.applyColorMap(noise_norm, cv2.COLORMAP_INFERNO)
    noise_map = Image.fromarray(cv2.cvtColor(noise_map_colored, cv2.COLOR_BGR2RGB))
    
    # 3. Calculate inconsistency score
    # High standard deviation of local noise variance suggests inconsistency
    std_dev = np.std(noise_variance)
    mean_val = np.mean(noise_variance)
    
    # Coeff of variation
    cv_score = (std_dev / (mean_val + 1e-6)) * 100
    score = min(100, cv_score * 2)
    
    level = "Low"
    if score > 65:
        level = "High"
    elif score > 35:
        level = "Medium"

    return {
        "score": score,
        "level": level,
        "noise_map": noise_map,
        "noise_array": noise_variance,
        "reason": "Non-uniform noise distribution detected across different image regions.",
        "details": [
            f"Noise Inconsistency Index: {score:.2f}",
            "Anomalies: Sudden drops or spikes in noise residual indicate local editing.",
            "Logic: Real cameras produce a consistent 'noise floor' across the frame."
        ]
    }
