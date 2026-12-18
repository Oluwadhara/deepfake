import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import roc_curve, auc, confusion_matrix

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

# =========================
# CONFIG
# =========================

REAL_PATH = "dataset/faces/real"
FAKE_PATH = "dataset/faces/fake"

IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 25

# =========================
# FFT FEATURE EXTRACTION
# =========================

def apply_fft(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)

    magnitude = np.abs(fshift)
    magnitude = np.log(magnitude + 1)

    magnitude = cv2.resize(magnitude, (IMG_SIZE, IMG_SIZE))

    # Standardization (important)
    magnitude = (magnitude - np.mean(magnitude)) / (np.std(magnitude) + 1e-8)

    return magnitude


# =========================
# LOAD FILE PATHS
# =========================

print("Scanning dataset...")

real_files = [os.path.join(REAL_PATH,f) for f in os.listdir(REAL_PATH)]
fake_files = [os.path.join(FAKE_PATH,f) for f in os.listdir(FAKE_PATH)]

X_files = real_files + fake_files
y_labels = [0]*len(real_files) + [1]*len(fake_files)

print("Real images:",len(real_files))
print("Fake images:",len(fake_files))


# =========================
# TRAIN TEST SPLIT
# =========================

train_files, test_files, y_train, y_test = train_test_split(
    X_files, y_labels,
    test_size=0.2,
    random_state=42,
    stratify=y_labels
)

# =========================
# DATA GENERATOR
# =========================

def data_generator(file_list, labels, batch_size):

    while True:

        idx = np.random.permutation(len(file_list))

        for i in range(0, len(file_list), batch_size):

            batch_idx = idx[i:i+batch_size]

            batch_x = []
            batch_y = []

            for j in batch_idx:

                image = cv2.imread(file_list[j])

                if image is None:
                    continue

                fft_img = apply_fft(image)

                batch_x.append(fft_img)
                batch_y.append(labels[j])

            batch_x = np.array(batch_x).reshape(-1, IMG_SIZE, IMG_SIZE, 1)
            batch_y = np.array(batch_y)

            yield batch_x, batch_y


train_gen = data_generator(train_files, y_train, BATCH_SIZE)
test_gen = data_generator(test_files, y_test, BATCH_SIZE)


# =========================
# CNN MODEL
# =========================

model = Sequential([

    Conv2D(32,(3,3),activation='relu',input_shape=(IMG_SIZE,IMG_SIZE,1)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64,(3,3),activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128,(3,3),activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(256,(3,3),activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),

    Dense(256,activation='relu'),
    Dropout(0.5),

    Dense(1,activation='sigmoid')

])

model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# TRAIN MODEL
# =========================

print("Training model...")

steps_per_epoch = len(train_files)//BATCH_SIZE
validation_steps = len(test_files)//BATCH_SIZE

history = model.fit(
    train_gen,
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=test_gen,
    validation_steps=validation_steps
)

# =========================
# TRAINING CURVES
# =========================

plt.figure()
plt.plot(history.history['accuracy'], label="Train Accuracy")
plt.plot(history.history['val_accuracy'], label="Validation Accuracy")
plt.title("Training vs Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

plt.figure()
plt.plot(history.history['loss'], label="Train Loss")
plt.plot(history.history['val_loss'], label="Validation Loss")
plt.title("Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.show()


# =========================
# EVALUATE MODEL
# =========================

print("Evaluating model...")

y_pred_prob = []
y_true = []

for i in tqdm(range(validation_steps)):

    X_batch,y_batch = next(test_gen)

    preds = model.predict(X_batch)

    y_pred_prob.extend(preds)
    y_true.extend(y_batch)

y_pred_prob = np.array(y_pred_prob)
y_pred = (y_pred_prob > 0.5).astype(int)

# =========================
# METRICS
# =========================

accuracy = accuracy_score(y_true,y_pred)
precision = precision_score(y_true,y_pred)
recall = recall_score(y_true,y_pred)
f1 = f1_score(y_true,y_pred)

print("\n===== MODEL PERFORMANCE =====")
print("Accuracy :",accuracy)
print("Precision:",precision)
print("Recall   :",recall)
print("F1 Score :",f1)


# =========================
# CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Real","Fake"],
            yticklabels=["Real","Fake"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()


# =========================
# ROC CURVE
# =========================

fpr,tpr,_ = roc_curve(y_true,y_pred_prob)
roc_auc = auc(fpr,tpr)

plt.figure()

plt.plot(fpr,tpr,label="ROC curve (AUC = %0.2f)" % roc_auc)
plt.plot([0,1],[0,1],'--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend(loc="lower right")

plt.show()

model.save("deepfake_detector_model.h5")
print("Model saved successfully")