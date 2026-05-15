import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Load model
model = YOLO("best.pt")

# App title
st.title("Document Forgery Detection System")

# Upload image
uploaded_file = st.file_uploader(
    "Upload Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file).convert("RGB")

    # Display uploaded image
    st.image(image, caption="Uploaded Image")

    # Convert to numpy
    image_np = np.array(image)

    # Run YOLO prediction
    results = model(image_np)

    # Plot results
    plotted = results[0].plot()

    # Show result
    st.image(plotted, caption="Detection Result")

    # Show detections
    boxes = results[0].boxes

    if len(boxes) > 0:

        st.subheader("Detections")

        for box in boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            st.write(
                f"Class: {model.names[class_id]} | Confidence: {confidence:.2f}"
            )

    else:
        st.warning("No forgery detected.")
