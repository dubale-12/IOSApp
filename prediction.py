
import tensorflow as tf
import numpy as np

from PIL import Image

# Model path
MODEL_PATH = "models/best_mango_model.keras"

# Image settings
IMAGE_SIZE = (224, 224)

# Disease classes
CLASS_NAMES = [
    "Anthracnose",
    "Bacterial Canker",
    "Cutting Weevil",
    "Die Back",
    "Gall Midge",
    "Healthy",
    "Powdery Mildew",
    "Sooty Mould"
]

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)


def predict_disease(image_path):

    # Load image
    image = Image.open(image_path).convert("RGB")

    # Resize image
    image = image.resize(IMAGE_SIZE)

    # Convert image to array
    image_array = np.array(image, dtype=np.float32)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # MobileNetV2 preprocessing
    image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_array
    )

    # Make prediction
    predictions = model.predict(image_array, verbose=0)

    # Get predicted class
    predicted_index = np.argmax(predictions[0])

    disease_name = CLASS_NAMES[predicted_index]

    confidence = float(predictions[0][predicted_index]) * 100

    return disease_name, confidence


if __name__ == "__main__":

    image_path = input("Enter mango leaf image path: ")

    try:
        disease, confidence = predict_disease(image_path)

        print("\nMANGO DISEASE PREDICTION")
        print("-" * 40)

        print("Predicted Disease:", disease)
        print(f"Confidence: {confidence:.2f}%")

    except Exception as error:
        print("Error:", error)
