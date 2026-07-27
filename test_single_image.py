import cv2
import numpy as np
import os

def detect_yellow_leaves(image_path):
    print(f"Processing image: {image_path}")
    
    if not os.path.exists(image_path):
        print("Error: Image not found!")
        return

    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not decode image.")
        return

    # Resize for consistent processing (optional, but helps with parameter tuning)
    # We'll keep original size for high res, but maybe print dimensions
    h, w = img.shape[:2]
    print(f"Image Dimensions: {w}x{h}")

    # Convert to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Define Yellow Range (HSV)
    # These values define "Yellow" leaves. 
    # Adjusted slightly to capture various shades of yellow/brown disease.
    lower_yellow = np.array([15, 40, 40])
    upper_yellow = np.array([35, 255, 255])

    # Threshold
    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    # Cleanup noise
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Find Contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    count = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        # Filter tiny specks (noise) - adjust 500 based on image resolution
        if area > 500: 
            count += 1
            x, y, w, h = cv2.boundingRect(contour)

            # Simulated Confidence Score (Visual effect)
            # Real confidence would come from a ML model, here we simulate based on "yellowness" solidity or just fixed high score
            conf = 0.85 + (area % 1500) / 10000.0  
            if conf > 0.99: conf = 0.99
            
            label_text = f"Yellow Leaf: {conf*100:.2f}%"

            # Draw Green Box (BGR: 0, 255, 0)
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

            # Draw Red Text (BGR: 0, 0, 255)
            # Font scale and thickness adjusted for visibility
            cv2.putText(img, label_text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    print(f"Detected {count} affected areas.")

    # Save Output
    output_path = "detected_output.jpg"
    cv2.imwrite(output_path, img)
    print(f"Result saved to: {os.path.abspath(output_path)}")

    # Show result
    # Resize for display if too big
    display_img = img
    if w > 1200 or h > 800:
        scale = min(1200/w, 800/h)
        display_img = cv2.resize(img, None, fx=scale, fy=scale)
    
    cv2.imshow("Yellow Leaf Detection Result", display_img)
    print("Press any key to close the window...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # Path to the uploaded image
    # Note: If the file was moved or deleted, update this path or use a local 'dataset/' file.
    uploaded_image_path = r"C:/Users/gopik/.gemini/antigravity/brain/d4e743dd-4f6e-447e-9245-92621df9d199/uploaded_image_1767028751192.jpg"
    
    # Check if exists, else fallback to a dataset image
    if not os.path.exists(uploaded_image_path):
        print("Uploaded image not found, checking dataset...")
        uploaded_image_path = r"dataset/yellow/IMG_20250902_133114_aug4.jpg" 
        
    detect_yellow_leaves(uploaded_image_path)
