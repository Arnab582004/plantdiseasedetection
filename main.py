import os
import numpy as np
import pandas as pd
import random
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import json

train_dir = r"C:\Users\Arnab\Downloads\Train"
val_dir   = r"C:\Users\Arnab\Downloads\Validation"
test_dir  = r"C:\Users\Arnab\Downloads\Test"


img_size = (224, 224)
batch_size = 32

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)
val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical"
)
val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode="categorical"
)
num_classes = len(train_gen.class_indices)
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dense(num_classes, activation='softmax')
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

checkpoint = ModelCheckpoint("plant_disease_model.h5", save_best_only=True, monitor='val_accuracy', mode='max')
early_stop = EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True)

epochs = 10
model.fit(train_gen, validation_data=val_gen, epochs=epochs, callbacks=[checkpoint, early_stop])

selected_files = []
for cls in ['Healthy', 'Powdery', 'Rust']:
    cls_path = os.path.join(test_dir, cls)
    imgs = os.listdir(cls_path)[:9]  
    selected_files += [os.path.join(cls, f) for f in imgs]

from tensorflow.keras.preprocessing.image import load_img, img_to_array

def load_images(files):
    X = []
    for f in files:
        img = load_img(os.path.join(test_dir, f), target_size=img_size)
        X.append(img_to_array(img)/255.0)
    return np.array(X)

X_test = load_images(selected_files)

preds = model.predict(X_test)
pred_classes_idx = np.argmax(preds, axis=1)
inv_map = {v:k for k,v in train_gen.class_indices.items()}
pred_labels = [inv_map[i] for i in pred_classes_idx]

color_map = {"Healthy": "green", "Powdery": "yellow", "Rust": "red"}
grid_size = 7
grid_data = []

total_cells = grid_size * grid_size
if len(pred_labels) < total_cells:
    pred_labels_extended = random.choices(pred_labels, k=total_cells)
else:
    pred_labels_extended = pred_labels[:total_cells]


grid_data = []
for i in range(grid_size):
    row = []
    for j in range(grid_size):
        idx = i*grid_size + j
        row.append(color_map[pred_labels_extended[idx]])
    grid_data.append(row)

with open("grid_map.json", "w") as f:
    json.dump(grid_data, f, indent=2)

print("✅ 7x7 Grid JSON generated for website:")
print(json.dumps(grid_data, indent=2))




