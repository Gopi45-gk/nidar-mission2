import cv2
import numpy as np
import os
import glob

def batch_detect_leaves():
    # Input/Output paths
    input_dir = 'dataset/yellow'
    output_dir = 'dataset/detected_results'
    
    if not os.path.exists(input_dir):
        print(f"Error: Input directory '{input_dir}' not found.")
        return

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    # Get all image files
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp']
    image_files = []
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(input_dir, ext)))
    
    print(f"Found {len(image_files)} images in '{input_dir}'. Processing...")

    # Color Settings (Golden Yellow)
    # Matches the settings from test_leaf_model.py which the user liked
    LOWER_YELLOW = np.array([15, 40, 40])
    UPPER_YELLOW = np.array([35, 255, 255])
    MIN_AREA = 1000

    processed_count = 0
    detected_count = 0

    for img_path in image_files:
        filename = os.path.basename(img_path)
        img = cv2.imread(img_path)
        
        if img is None:
            continue

        # Resize for faster processing if image is huge (some are >6MB)
        # But we want to save the original resolution with boxes? 
        # Drawing on full res is better for quality, but slower. Let's process full res.
        
        h, w = img.shape[:2]
        
        # Preprocessing
        # Use a copy for processing to avoid modifying original until we confirm detection
        process_img = img.copy()
        
        # Optional: Resize specifically for the mask generation if too large, then scale rects back
        # This speeds up the morphology significantly on 4k images.
        scale = 1.0
        if w > 2000:
            scale = 2000.0 / w
            process_img = cv2.resize(img, (0,0), fx=scale, fy=scale)
        
        blurred = cv2.GaussianBlur(process_img, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_YELLOW, UPPER_YELLOW)

        # Morphology
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        found_leaf = False
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Scale area threshold if we downscaled
            threshold = MIN_AREA * (scale * scale)
            
            if area > threshold:
                # Get bounding box in processed coordinates
                x, y, w_rect, h_rect = cv2.boundingRect(contour)
                
                aspect = float(w_rect)/h_rect
                
                # Check Aspect Ratio (0.2 to 4.0)
                if aspect < 0.2 or aspect > 4.0: 
                    continue
                
                # Check Solidity
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                if hull_area == 0: continue
                solidity = float(area) / hull_area
                
                if solidity > 0.6:
                    found_leaf = True
                    
                    # Convert coordinates back to original image size
                    orig_x = int(x / scale)
                    orig_y = int(y / scale)
                    orig_w = int(w_rect / scale)
                    orig_h = int(h_rect / scale)
                    
                    # Draw on ORIGINAL image
                    cv2.rectangle(img, (orig_x, orig_y), (orig_x + orig_w, orig_y + orig_h), (0, 255, 255), 4)
                    label = "Yellow Leaf"
                    cv2.putText(img, label, (orig_x, orig_y - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4)
        
        if found_leaf:
            save_path = os.path.join(output_dir, filename)
            cv2.imwrite(save_path, img)
            detected_count += 1
            print(f"Detected yellow leaf in: {filename}")
        
        processed_count += 1
        if processed_count % 10 == 0:
            print(f"Processed {processed_count}/{len(image_files)}...")

    print("------------------------------------------------")
    print(f"Processing Complete.")
    print(f"Total Images: {len(image_files)}")
    print(f"Images with Yellow Leaves Detected: {detected_count}")
    print(f"Results saved to: {os.path.abspath(output_dir)}")
    print("------------------------------------------------")

if __name__ == '__main__':
    batch_detect_leaves()
