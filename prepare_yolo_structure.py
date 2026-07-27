import os
import shutil
import random

# Configuration
SOURCE_DATA_DIR = 'dataset'
YOLO_DATA_DIR = 'yolov8_dataset'
TRAIN_RATIO = 0.8

def prepare_yolo_dataset():
    if not os.path.exists(SOURCE_DATA_DIR):
        print(f"Error: Source directory '{SOURCE_DATA_DIR}' not found.")
        return

    # Create destination structure
    for split in ['train', 'val']:
        split_path = os.path.join(YOLO_DATA_DIR, split)
        if not os.path.exists(split_path):
            os.makedirs(split_path)

    classes = [d for d in os.listdir(SOURCE_DATA_DIR) if os.path.isdir(os.path.join(SOURCE_DATA_DIR, d))]
    
    if len(classes) < 2:
        print(f"Warning: Found only {len(classes)} class(es): {classes}")
        print("YOLOv8 classification requires at least 2 classes (e.g., 'yellow' and 'green').")
        print("Proceeding anyway, but training might fail or be trivial.")

    print(f"Processing classes: {classes}")

    for cls in classes:
        src_cls_dir = os.path.join(SOURCE_DATA_DIR, cls)
        
        # Get all images
        images = [f for f in os.listdir(src_cls_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
        random.shuffle(images)
        
        split_idx = int(len(images) * TRAIN_RATIO)
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]
        
        # Copy to yolov8_dataset/train/class_name and yolov8_dataset/val/class_name
        for split, imgs in zip(['train', 'val'], [train_imgs, val_imgs]):
            dst_cls_dir = os.path.join(YOLO_DATA_DIR, split, cls)
            if not os.path.exists(dst_cls_dir):
                os.makedirs(dst_cls_dir)
            
            for img in imgs:
                shutil.copy2(os.path.join(src_cls_dir, img), os.path.join(dst_cls_dir, img))
                
        print(f"Class '{cls}': {len(train_imgs)} train, {len(val_imgs)} val images prepared.")

    print(f"\nDataset prepared at '{os.path.abspath(YOLO_DATA_DIR)}'")

if __name__ == '__main__':
    prepare_yolo_dataset()
