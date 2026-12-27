
import numpy as np
from PIL import Image
from io import BytesIO

from prediction import model, CLASS_NAMES, IMAGE_SIZE


def predict_with_api(image_file):

    try:
        # Read uploaded or captured image
        if hasattr(image_file, "getvalue"):
            image_bytes = image_file.getvalue()

        elif hasattr(image_file, "read"):
            image_file.seek(0)
            image_bytes = image_file.read()

        else:
            image_bytes = None

        if image_bytes is not None:
            image = Image.open(BytesIO(image_bytes)).convert("RGB")
        else:
            image = Image.open(image_file).convert("RGB")

        # Resize image
        image = image.resize(IMAGE_SIZE)

        # Convert image to array
        image_array = np.array(image, dtype=np.float32)

        # Add batch dimension
        image_array = np.expand_dims(image_array, axis=0)

        # MobileNetV2 preprocessing
        image_array = (
            __import__("tensorflow").keras.applications.mobilenet_v2
            .preprocess_input(image_array)
        )

        # Predict directly using trained model
        predictions = model.predict(image_array, verbose=0)[0]

        # Get top 3 predictions
        top_indices = np.argsort(predictions)[-3:][::-1]

        top_predictions = [
            {
                "disease": CLASS_NAMES[index],
                "confidence": float(predictions[index]) * 100
            }
            for index in top_indices
        ]

        # Best prediction
        disease = top_predictions[0]["disease"]
        confidence = top_predictions[0]["confidence"]

        return disease, confidence, top_predictions

    except Exception as error:
        raise RuntimeError(f"Prediction failed: {error}")
