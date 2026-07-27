from ultralytics import YOLO
import os

def train_detection():
    # Load the model
    # Using yolov8n.pt (Nano) for speed
    model_name = 'yolov8n.pt' 
    if not os.path.exists(model_name):
        print(f"{model_name} not found, downloading...")
        # Ultralytics will auto-download if passed to YOLO()
        
    model = YOLO(model_name)  

    # Define path to data.yaml
    data_yaml_path = os.path.abspath(r'data_root.yaml')
    
    print(f"Training using dataset: {data_yaml_path}")

    # Train the model
    # epochs=20: sufficient for a good start
    # imgsz=640: standard for detection
    results = model.train(
        data=data_yaml_path,
        epochs=10,
        imgsz=640,
        batch=16,
        workers=0, # Fix for Windows multiprocessing issues
        name='yellow_leaf_detection' # Save results in runs/detect/yellow_leaf_detection
    )

    print("\nTraining completed.")
    print(f"Best model saved at: {results.save_dir}")

    # Validate
    metrics = model.val()
    print(f"mAP50-95: {metrics.box.map}")

    # Export
    success = model.export(format='onnx')
    print(f"Model exported: {success}")

if __name__ == '__main__':
    train_detection()
