import os
import shutil
import random

KAGGLE_DATASET_PATH = r"D:\BAHRIA\SEMESTER 06\Artificial Intelligence\Project\Indian Food Images\Indian Food Images"

# YOUR EXACT 12 DISHES FROM SCREENSHOT
DISHES = [
    'aloo_gobi', 'biryani', 'butter_chicken', 'chapati', 'chicken_tikka',
    'dal_makhani', 'gajar_halwa', 'gulab_jamun', 'jalebi', 'kofta',
    'lassi', 'ras_malai'
]

TRAIN_PATH = 'data/train'
VAL_PATH = 'data/val'

print("🔄 Organizing YOUR 12 Pakistani Dishes...")
print(f"Source: {KAGGLE_DATASET_PATH}")

# Clear previous data
if os.path.exists(TRAIN_PATH):
    shutil.rmtree(TRAIN_PATH)
if os.path.exists(VAL_PATH):
    shutil.rmtree(VAL_PATH)

os.makedirs(TRAIN_PATH, exist_ok=True)
os.makedirs(VAL_PATH, exist_ok=True)

organized_dishes = 0
total_train = 0
total_val = 0

for dish in DISHES:
    source_folder = os.path.join(KAGGLE_DATASET_PATH, dish)
    
    if not os.path.exists(source_folder):
        print(f"❌ {dish} not found")
        continue
    
    all_images = [f for f in os.listdir(source_folder) 
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if len(all_images) < 10:
        print(f"⚠️  {dish}: too few images ({len(all_images)})")
        continue
    
    random.shuffle(all_images)
    split = int(0.8 * len(all_images))
    
    train_dish_path = os.path.join(TRAIN_PATH, dish)
    val_dish_path = os.path.join(VAL_PATH, dish)
    os.makedirs(train_dish_path, exist_ok=True)
    os.makedirs(val_dish_path, exist_ok=True)
    
    for img in all_images[:split]:
        shutil.copy(os.path.join(source_folder, img), 
                   os.path.join(train_dish_path, img))
    
    for img in all_images[split:]:
        shutil.copy(os.path.join(source_folder, img), 
                   os.path.join(val_dish_path, img))
    
    print(f"✅ {dish:15s} | Train: {len(all_images[:split]):3d} | Val: {len(all_images[split:]):3d}")
    organized_dishes += 1
    total_train += len(all_images[:split])
    total_val += len(all_images[split:])

print(f"\n Organized {organized_dishes}/12 dishes!")
print(f" Total: Train={total_train} | Val={total_val}")
print("🚀 Ready! Run: python train_model.py")
