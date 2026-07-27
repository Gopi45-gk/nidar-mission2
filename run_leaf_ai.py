from ultralytics import YOLO
import cv2
import numpy as np

def test_live_detection():
    # Load the TRAINED model (we will update this path once training finishes)
    # For now, we point to where it WILL be, or the latest run.
    # If training is still running, this script will fail until it's done or we use a checkpoint.
    # We'll try to find the latest best.pt
    
    import glob
    import os
    
    # Logic to find the latest trained model
    weights_dir = os.path.join("runs", "detect")
    runs = sorted(glob.glob(os.path.join(weights_dir, "*")), key=os.path.getmtime, reverse=True)
    
    if not runs:
        print("No training runs found yet. Please wait for training to complete.")
        return

    # Prefer the 'high accuracy' run if it exists
    high_acc_run = os.path.join(weights_dir, "yellow_leaf_high_acc")
    if os.path.exists(high_acc_run):
        latest_run = high_acc_run
    else:
        latest_run = runs[0]
    model_path = os.path.join(latest_run, "weights", "best.pt")
    
    if not os.path.exists(model_path):
        print(f"Metrics found but no 'best.pt' in {latest_run}/weights yet. Using 'last.pt' if available...")
        model_path = os.path.join(latest_run, "weights", "last.pt")
        if not os.path.exists(model_path):
             print("No weights found yet. Training might be just starting.")
             return

    print(f"Loading custom model from: {model_path}")
    model = YOLO(model_path)

    # URL or Camera Check
    url = "http://100.108.248.250:8080/video"
    print(f"Connecting to {url}...")
    cap = cv2.VideoCapture(url)
    
    if not cap.isOpened():
         # Fallback
         cap = cv2.VideoCapture(0)

    cv2.namedWindow("Yellow Leaf AI Detection", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Inference
        # conf=0.4: Only show predictions with >40% confidence to reduce false positives
        results = model.predict(frame, conf=0.4, verbose=False)
        
        # Plot results
        res_plotted = results[0].plot()
        
        cv2.imshow("Yellow Leaf AI Detection", res_plotted)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_live_detection()
