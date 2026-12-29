
import streamlit as st
import torch

from PIL import Image
from pathlib import Path

from torchvision import models, transforms


# Page configuration
st.set_page_config(
    page_title="VisionAI",
    page_icon="👁️",
    layout="centered"
)

st.title("VisionAI - Multi-Class Object Recognition")

st.write(
    "Upload an image to identify its object category "
    "using a deep learning model."
)

# CIFAR-10 classes
CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


# Load trained model
@st.cache_resource
def load_model():

    model_path = Path("model.pth")

    if not model_path.exists():
        return None

    model = models.resnet18(weights=None)

    model.fc = torch.nn.Linear(
        model.fc.in_features,
        10
    )

    checkpoint = torch.load(
        model_path,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


model = load_model()

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)


if model is None:

    st.warning(
        "Trained model not found. "
        "Please run python train.py first."
    )

elif uploaded_file:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    # Prepare image for prediction
    input_tensor = transform(
        image
    ).unsqueeze(0)

    # Model prediction
    with torch.no_grad():

        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

    # Get top 3 predictions
    values, indices = torch.topk(
        probabilities,
        3
    )

    predicted_class = CLASSES[
        indices[0].item()
    ]

    confidence = values[0].item() * 100

    st.success(
        f"Predicted Object: {predicted_class.title()}"
    )

    st.metric(
        "Prediction Confidence",
        f"{confidence:.2f}%"
    )

    st.subheader("Top 3 Predictions")

    for value, index in zip(values, indices):

        class_name = CLASSES[index.item()]
        score = value.item()

        st.write(
            f"{class_name.title()} - {score * 100:.2f}%"
        )

        st.progress(float(score))
