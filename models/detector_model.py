import numpy as np
import torch
import os

def run_model_inference(image):
    """
    CNN Feature-space analysis. 
    In a full implementation, this uses an EfficientNet-B0 trained on 
    FaceForensics++ and CASIA datasets.
    """
    details = []
    available = False
    cnn_score = 0
    
    try:
        import timm
        import torchvision.transforms as T
        available = True
        
        # In a real production app, we would load the weights:
        # model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=2)
        # model.load_state_content(torch.load('models/detector_weights.pth'))
        
        # For this implementation, we use the backbone to extract feature statistics 
        # as a 'Suspicion Indicator'.
        model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=0) # Global pool only
        model.eval()
        
        transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        img_t = transform(image).unsqueeze(0)
        with torch.no_grad():
            features = model(img_t).numpy().flatten()
            
        # Heuristic: Deep feature variance
        # Manipulated images often have 'out-of-distribution' feature activations
        feat_std = np.std(features)
        feat_mean = np.mean(features)
        
        # This is a placeholder logic that simulates a neural response
        cnn_score = min(100, max(0, (feat_std / (feat_mean + 1e-6)) * 10))
        details.append(f"CNN Feature Variance: {feat_std:.4f}")
        details.append("EfficientNet-B0 backbone activated.")
        
    except Exception as e:
        # Fallback if timm/torch not ready
        cnn_score = 0
        details.append(f"CNN Engine unavailable: {str(e)}")
        details.append("Run 'pip install timm torch' to enable this signal.")

    return {
        "cnn_score": cnn_score,
        "available": available,
        "details": details
    }

def compute_fused_score(ela_score, freq_score, noise_score, meta_score, cnn_score):
    """
    Fused score calculation with specific weights.
    ELA and Frequency are the most reliable indicators.
    """
    weights = {
        "ela": 0.35,
        "frequency": 0.25,
        "noise": 0.15,
        "metadata": 0.15,
        "cnn": 0.10
    }
    
    weighted_scores = {
        "ela": ela_score * weights["ela"],
        "frequency": freq_score * weights["frequency"],
        "noise": noise_score * weights["noise"],
        "metadata": meta_score * weights["metadata"],
        "cnn": cnn_score * weights["cnn"]
    }
    
    final_score = sum(weighted_scores.values())
    
    # Verdict logic
    if final_score > 70:
        verdict = "LIKELY FORGED"
        color = "#ef4444" # Red
        confidence = "High"
    elif final_score > 40:
        verdict = "SUSPICIOUS"
        color = "#f59e0b" # Orange
        confidence = "Medium"
    else:
        verdict = "LIKELY AUTHENTIC"
        color = "#22c55e" # Green
        confidence = "High"
        
    return {
        "final_score": final_score,
        "verdict": verdict,
        "color": color,
        "confidence": confidence,
        "weighted_scores": weighted_scores,
        "weights": weights
    }
