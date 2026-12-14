
import tensorflow as tf

from prepare_dataset import test_ds, class_names

MODEL_PATH = "models/best_mango_model.keras"

print("\nMANGO DISEASE MODEL EVALUATION")
print("=" * 45)

# Load the trained model
model = tf.keras.models.load_model(MODEL_PATH)

print("\nModel loaded successfully!")

# Evaluate using test dataset
test_loss, test_accuracy = model.evaluate(test_ds)

print("\nTEST RESULTS")
print("-" * 45)

print(f"Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"Test Loss: {test_loss:.4f}")

print("\nNumber of classes:", len(class_names))
print("Classes:", class_names)

print("\nModel evaluation completed successfully!")
