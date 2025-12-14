import os
import shutil
import random
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

print("="*70)
print("PAKRECIPE - TRAINING MODEL (12 DISHES)")
print("="*70)

TRAIN_PATH = 'data/train'
VAL_PATH = 'data/val'

# YOUR EXACT 12 DISHES
DISHES = [
    'aloo_gobi', 'biryani', 'butter_chicken', 'chapati', 'chicken_tikka',
    'dal_makhani', 'gajar_halwa', 'gulab_jamun', 'jalebi', 'kofta',
    'lassi', 'ras_malai'
]

print("\n📂 Step 1: Checking organized dataset...")

# Verify data exists
if not os.path.exists(TRAIN_PATH):
    print(f"❌ {TRAIN_PATH} not found! Run python organize_dataset.py first!")
    exit()

if not os.path.exists(VAL_PATH):
    print(f"❌ {VAL_PATH} not found! Run python organize_dataset.py first!")
    exit()

print(f"✅ Train folder: {TRAIN_PATH}")
print(f"✅ Val folder: {VAL_PATH}")

print("\n🔄 Step 2: Creating data generators...")

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    zoom_range=0.2
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=(224, 224),
    batch_size=16,  # Smaller batch for 12 classes
    class_mode='categorical'
)

val_gen = val_datagen.flow_from_directory(
    VAL_PATH,
    target_size=(224, 224),
    batch_size=16,
    class_mode='categorical'
)

print(f"✅ Training samples: {train_gen.samples} images ({len(train_gen.class_indices)} classes)")
print(f"✅ Validation samples: {val_gen.samples} images")
print(f"✅ Classes: {list(train_gen.class_indices.keys())}")

print("\n🧠 Step 3: Building model...")

tf.keras.backend.clear_session()

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(12, activation='softmax')  # 12 DISHES!
])

model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✅ Model built! 12 classes ready.")

print("\n⏳ Step 4: Training...")

os.makedirs('models', exist_ok=True)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True),
    ModelCheckpoint('models/pakrecipe_model.keras', 
                   monitor='val_accuracy', 
                   save_best_only=True, verbose=1)
]

print("="*70)
print("TRAINING STARTS NOW!")
print("="*70)

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=50,
    callbacks=callbacks,
    verbose=1
)

best_acc = max(history.history['val_accuracy'])
print("\n" + "="*70)
print("✅ TRAINING COMPLETE!")
print(f"🏆 Best Validation Accuracy: {best_acc*100:.2f}%")
print("💾 Model saved: models/pakrecipe_model.keras")
print("="*70)
