
import json
import os
from datetime import datetime

HISTORY_FILE = "prediction_history.json"


def save_prediction(disease, confidence, image_name):
    history = load_history()

    record = {
        "disease": disease,
        "confidence": round(float(confidence), 2),
        "image_name": image_name,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    history.append(record)

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return []


def clear_history():
    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump([], file, indent=4, ensure_ascii=False)
