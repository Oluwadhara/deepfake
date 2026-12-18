from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report

# Load model
model = load_model("deepfake_detector_model.h5")

# Evaluate
loss, accuracy = model.evaluate(X_test, y_test)
print("Test Accuracy:", accuracy)

# Predictions
y_pred = model.predict(X_test)
y_pred_classes = (y_pred > 0.5).astype(int)

# Metrics
print(classification_report(y_test, y_pred_classes))