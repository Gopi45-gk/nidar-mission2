from ultralytics import YOLO
import os

def train_fresh_high_accuracy():
    # Use yolov8s.pt (Small) - Better accuracy than Nano, reasonable speed for laptop
    # If the user has a powerful GPU, we could use 'yolov8m.pt', but 's' is a significant step up from 'n'
    model = YOLO('yolov8s.pt') 
    
    # Absolute path to the fixed data yaml
    data_path = os.path.abspath(r'datasets/yellow_plants/data_fixed.yaml')
    
    if not os.path.exists(data_path):
        print(f"Error: YAML file not found at {data_path}")
        return

    print(f"Starting fresh HIGH ACCURACY training on {data_path}")
    
    model.train(
        data=data_path,
        epochs=50,          # Train longer for accuracy
        imgsz=640,          # Standard high res
        batch=8,            # Smaller batch to prevent OOM with the larger model
        workers=0,          # Fix for Windows
        name='yellow_leaf_high_acc', # Run name
        exist_ok=True,      # Overwrite existing run of same name
        patience=15,        # Wait longer before early stopping
        augment=True,       # Enable augmentation (Mosaic, etc.)
        lr0=0.01,           # Initial learning rate
        optimizer='auto'
    )
    
    print("Training finished. Best model saved in runs/detect/yellow_leaf_high_acc/weights/best.pt")

if __name__ == '__main__':
    train_fresh_high_accuracy()
