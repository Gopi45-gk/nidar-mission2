from ultralytics import YOLO
import os
import traceback

def train_detection():
    try:
        # Load the model -> Use Nano for speed/debugging
        model = YOLO('yolov8n.pt')  

        # Define path to data.yaml
        data_yaml_path = os.path.abspath(r'data_root.yaml')
        
        print(f"Training using dataset: {data_yaml_path}")
        print("Starting training...")

        # Train the model
        results = model.train(
            data=data_yaml_path,
            epochs=5,
            imgsz=640,
            batch=8, # Minimize memory usage
            workers=0, 
            name='yellow_leaf_debug',
            exist_ok=True,
            verbose=True
        )

        print("\nTraining completed.")
        
    except Exception as e:
        print("\nCRITICAL ERROR DURING TRAINING:")
        print(traceback.format_exc())

if __name__ == '__main__':
    train_detection()
