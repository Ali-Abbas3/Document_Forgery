import numpy as np
from PIL import Image
import cv2

def run_frequency_analysis(image):
    """
    FFT (Fast Fourier Transform) analysis detects periodic artifacts 
    left by GAN or Diffusion upsampling/convolution layers.
    """
    # 1. Convert to grayscale and numpy
    gray = np.array(image.convert("L"))
    
    # 2. Compute 2D Discrete Fourier Transform
    dft = np.fft.fft2(gray)
    dft_shift = np.fft.fftshift(dft)
    
    # 3. Compute magnitude spectrum (log scale for visualization)
    magnitude_spectrum = 20 * np.log(np.abs(dft_shift) + 1)
    
    # Normalize for display
    spec_norm = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    spectrum_image = Image.fromarray(spec_norm)
    
    # 4. Detect artifacts (peaks in specific locations)
    # Natural images have high energy at center (low freq) and smooth decay.
    # AI images often have grid-like "stars" or spikes in high freq.
    H, W = magnitude_spectrum.shape
    center_y, center_x = H // 2, W // 2
    
    # Simple heuristic: measure energy in high-frequency regions
    high_freq_region = magnitude_spectrum.copy()
    # Mask out the center (low frequency)
    cv2.circle(high_freq_region, (center_x, center_y), min(H, W) // 10, 0, -1)
    
    avg_high_freq = np.mean(high_freq_region)
    peak_high_freq = np.max(high_freq_region)
    
    # Heuristic score
    score = min(100, (peak_high_freq / (avg_high_freq + 1e-6)) * 2)
    
    level = "Low"
    if score > 70:
        level = "High"
    elif score > 40:
        level = "Medium"

    return {
        "score": score,
        "level": level,
        "spectrum_image": spectrum_image,
        "reason": "Spectral fingerprints (unnatural grid patterns) detected in the frequency domain.",
        "details": [
            f"Peak Frequency Ratio: {score/10:.2f}",
            "Artifacts: Periodic spikes in FFT indicate convolutional upsampling fingerprints.",
            "Visual: Look for 'stars' or grid points in the spectrum image."
        ]
    }
