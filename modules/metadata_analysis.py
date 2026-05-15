from PIL import Image
from PIL.ExifTags import TAGS

def run_metadata_analysis(image):
    """
    Checks EXIF metadata for traces of editing software or AI generators.
    """
    info = image.getexif()
    fields = {}
    
    if info:
        for tag, value in info.items():
            decoded = TAGS.get(tag, tag)
            fields[decoded] = str(value)
            
    # Suspicious keywords
    suspicious_software = [
        "adobe", "photoshop", "gimp", "canva", "midjourney", 
        "dall-e", "stable diffusion", "picsart", "snapseed"
    ]
    
    score = 0
    details = []
    
    # 1. Check Software tag
    software = fields.get("Software", "").lower()
    if any(s in software for s in suspicious_software):
        score += 60
        details.append(f"Suspicious software detected: {fields['Software']}")
        
    # 2. Check for missing camera info (often stripped by web tools or AI)
    essential_tags = ["Make", "Model", "DateTimeOriginal"]
    missing = [t for t in essential_tags if t not in fields]
    if len(missing) == len(essential_tags):
        score += 20
        details.append("Minimal EXIF data: Essential camera tags are missing.")
    
    # 3. Check for specific AI markers (some generators add metadata)
    if "AI" in fields.get("UserComment", "") or "Stable Diffusion" in fields.get("UserComment", ""):
        score += 90
        details.append("Explicit AI marker found in UserComment field.")

    score = min(100, score)
    
    level = "Low"
    if score >= 70:
        level = "High"
    elif score >= 30:
        level = "Medium"
        
    if not details:
        details.append("Metadata looks clean or has been completely stripped.")
        reason = "No obvious digital fingerprints found in the metadata."
    else:
        reason = "Metadata contains traces of digital editing software or anomalies."

    return {
        "score": score,
        "level": level,
        "fields": fields,
        "reason": reason,
        "details": details
    }
