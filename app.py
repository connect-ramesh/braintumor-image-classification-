import streamlit as st
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b4
from torchvision import transforms
from PIL import Image

# 1. Page Configuration & Styling
st.set_page_config(page_title="Brain Tumor Classification ", layout="centered")
st.title("🧠 Brain Tumor Detection Web App BY-AARAV  ")
st.write("Upload a brain MRI scan image to perform deep learning classification using EfficientNet-B4.")

# 2. Load the Model (Cached for web performance)
@st.cache_resource
def load_model():
    model = efficientnet_b4(weights=None)

    # Replicate your custom first convolution layer for 1-channel (Grayscale) input
    first_conv = model.features[0][0]
    model.features[0][0] = nn.Conv2d(
        in_channels=1,
        out_channels=first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        bias=first_conv.bias is not None
    )

    # Replicate your exact Classifier structure from training
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4, inplace=True),
        nn.Sequential(
            nn.Dropout(p=0.4, inplace=True), 
            nn.Linear(1792, 4)              
        )
    )

    # Load weights (using "best_brain_tumor_model.pth" as specified in your code)
    model.load_state_dict(torch.load("best_brain_tumor_model.pth", map_location=torch.device("cpu")))
    model.eval()
    return model

try:
    model = load_model()
    st.success("Model loaded successfully from weights!")
except Exception as e:
    st.error(f"Error loading model weights: {e}")

# 3. Image Preprocessing (Matching your exact transforms pipeline)
transform = transforms.Compose([
    transforms.Resize((380, 380)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

# 4. Streamlit File Uploader UI
uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded MRI Image', use_container_width=True)
    
    if st.button("Run Prediction"):
        with st.spinner("Analyzing MRI scan..."):
            # Preprocess image and add batch dimension
            input_tensor = transform(image).unsqueeze(0)  

            # Inference logic
            with torch.no_grad():
                outputs = model(input_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                predicted_class = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_class].item() * 100

        # Class Mapping based on your script's logic
        class_names = {
            0: "glioma_tumor",
            1: "meningioma_tumor",
            2: "no_tumor",
            3: "pituitary_tumor"
        }
        
        predicted_name = class_names.get(predicted_class, "Unknown")

        # 5. Display Results clearly
        st.markdown("---")
        st.subheader("Inference Results")
        st.success(f"**Predicted Class:** `{predicted_name}` (Index: {predicted_class})")
        st.info(f"**Confidence Score:** **{confidence:.2f}%**")

        # Detailed breakdown of probabilities for all 4 classes
        st.write("### Probabilities Breakdown:")
        probs_list = probabilities.tolist()[0]
        for idx, name in class_names.items():
            st.write(f"- **{name}**: `{probs_list[idx]*100:.2f}%`")