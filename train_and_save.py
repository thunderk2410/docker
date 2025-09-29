# train_and_save.py
import os
import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow.keras import layers, models

MODEL_PATH = "relief_model.keras"

def build_model(input_shape=(256, 256, 1)):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation='relu', padding='same'),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation='relu', padding='same'),
        layers.UpSampling2D(),
        layers.Conv2D(64, 3, activation='relu', padding='same'),
        layers.UpSampling2D(),
        layers.Conv2D(1, 3, activation='sigmoid', padding='same')
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

def generate_synthetic_dataset(num_samples=500, size=(256, 256)):
    X, Y = [], []
    for _ in range(num_samples):
        img = Image.new('L', size, color=255)
        draw = ImageDraw.Draw(img)
        for _ in range(np.random.randint(1, 5)):
            x0, y0 = np.random.randint(0, size[0]//2, 2)
            x1, y1 = np.random.randint(size[0]//2, size[0], 2)
            gray = np.random.randint(0, 255)
            draw.rectangle([x0, y0, x1, y1], fill=int(gray))
        img_np = np.array(img) / 255.0
        height_map = img_np * 1.5
        X.append(img_np)
        Y.append(height_map)
    X = np.array(X)[..., None].astype('float32')
    Y = np.array(Y)[..., None].astype('float32')
    return X, Y

def main():
    if os.path.exists(MODEL_PATH):
        print("✅ Model already exists.")
        return
    model = build_model()
    X_train, Y_train = generate_synthetic_dataset(200)
    X_val, Y_val = generate_synthetic_dataset(40)
    model.fit(X_train, Y_train, validation_data=(X_val, Y_val),
              epochs=6, batch_size=32)
    model.save(MODEL_PATH)
    print("🎉 Model saved to", MODEL_PATH)

if __name__ == "__main__":
    main()
