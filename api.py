
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import tensorflow as tf
import io

# Create FastAPI application
app = FastAPI(
    title="Mango Disease Classifier API",
    description="API for predicting mango leaf diseases using AI",
    version="1.1.0"
)

# Allow frontend applications to connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Model configuration
MODEL_PATH = "models/best_mango_model.keras"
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
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as error:
    raise RuntimeError(
        f"Could not load mango disease model: {error}"
    )


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Mango Disease Classifier API is running",
        "status": "success"
    }

# API health monitoring
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "api_name": "Mango Disease Classifier API",
        "version": "1.1.0"
    }

# Mango disease prediction endpoint
@app.post("/predict")
async def predict_disease(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/jpg",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    try:
        # Read uploaded image
        image_bytes = await file.read()

        # Open and preprocess image
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        image = image.resize(IMAGE_SIZE)

        image_array = np.array(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array
        )

        # Run model prediction
        predictions = model.predict(
            image_array,
            verbose=0
        )

        # Get Top 3 predictions
        top_3_indices = np.argsort(
            predictions[0]
        )[-3:][::-1]

        top_predictions = []

        for index in top_3_indices:
            top_predictions.append({
                "disease": CLASS_NAMES[int(index)],
                "confidence": round(
                    float(predictions[0][index]) * 100,
                    2
                )
            })

        # Keep original prediction result
        predicted_index = int(top_3_indices[0])

        disease_name = CLASS_NAMES[predicted_index]

        confidence = (
            float(predictions[0][predicted_index]) * 100
        )

        # Return prediction results
        return {
            "disease": disease_name,
            "confidence": round(confidence, 2),
            "top_predictions": top_predictions,
            "filename": file.filename,
            "status": "success"
        }

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Prediction failed: {str(error)}"
        )
