
import requests

API_URL = "http://127.0.0.1:8000/predict"


def predict_with_api(image_file):

    try:
        image_file.seek(0)

        files = {
            "file": (
                image_file.name,
                image_file.getvalue(),
                image_file.type
            )
        }

        response = requests.post(
            API_URL,
            files=files,
            timeout=120
        )

        response.raise_for_status()

        result = response.json()

        disease = result["disease"]
        confidence = result["confidence"]
        top_predictions = result.get(
            "top_predictions",
            [
                {
                    "disease": disease,
                    "confidence": confidence
                }
            ]
        )

        return disease, confidence, top_predictions

    except requests.exceptions.RequestException as error:
        raise RuntimeError(
            f"API connection failed: {error}"
        )
