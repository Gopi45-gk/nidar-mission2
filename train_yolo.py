from ultralytics import YOLO
import os

def train_yolo():
    # Load a pre-trained YOLOv8 classification model
    # yolov8n-cls.pt is the 'nano' version, fastest and smallest.
    model = YOLO('yolov8n-cls.pt')  

    dataset_path = os.path.abspath('yolov8_dataset')
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print("Error: 'yolov8_dataset' not found. Please run 'prepare_yolo_structure.py' first.")
        return

    print(f"Training on dataset at: {dataset_path}")

    # Train the model
    # epochs=10: Number of training rounds
    # imgsz=224: Image size (standard for classification)
    results = model.train(data=dataset_path, epochs=10, imgsz=224)

    print("\nTraining completed.")
    print(f"Best model saved at: {results.save_dir}")

    # Validate
    metrics = model.val()
    print(f"Top-1 Accuracy: {metrics.top1}")

    # Export to ONNX (optional, good for deployment)
    success = model.export(format='onnx')
    print(f"Model exported: {success}")

if __name__ == '__main__':
    train_yolo()
