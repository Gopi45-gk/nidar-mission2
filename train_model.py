import cv2
import numpy as np

def run_precision_yellow_detection():
    print("Initializing Precision Yellow Leaf Detection...")
    
    # 1. Camera Setup
    # Using IP Camera URL
    ip_camera_url = "http://100.92.66.139:8080/video"
    cap = cv2.VideoCapture(ip_camera_url)

    if not cap.isOpened():
        print(f"Error: Could not connect to IP Camera at {ip_camera_url}")
        print("Trying local webcam (Index 0)...")
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Error: Could not open any camera.")
            return

    # ---------------------------------------------------------
    # STRICT SETTINGS FOR "ONLY YELLOW LEAVES"
    # ---------------------------------------------------------
    # Color: Golden Yellow Only. 
    # Excludes: Green (Hue > 30), Orange/Skin (Hue < 20), Pale/White (Sat < 90)
    LOWER_YELLOW = np.array([20, 100, 100])
    UPPER_YELLOW = np.array([32, 255, 255])
    
    # Minimum Size: Ignore small dots
    MIN_AREA = 1000 
    # ---------------------------------------------------------

    print("System Active. Searching for Yellow Leaves...")
    print("Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret: break

        # 1. Preprocessing (Blur removes noise)
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)

        # 2. Color Filter (BGR -> HSV)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER_YELLOW, UPPER_YELLOW)

        # 3. Clean Mask (Remove noise)
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
        
        # 4. Find Objects
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            
            # --- ACCURACY FILTERS ---
            if area > MIN_AREA:
                x, y, w, h = cv2.boundingRect(contour)
                
                # Check 1: Aspect Ratio 
                # Leaves are roughly 1:1 to 1:3 ratio. 
                # Long thin strips (like pipes/sticks) are rejected.
                aspect = float(w)/h
                if aspect < 0.2 or aspect > 4.0: 
                    continue 

                # Check 2: Solidity (Crucial for "Leaves")
                # A leaf is a solid object. A patch of grass is "messy" (lots of holes).
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                solidity = float(area) / hull_area
                
                # If the yellow area is significantly smaller than its convex hull,
                # it's likely a scattered pattern (grass tips), not a single leaf.
                if solidity > 0.6: 
                    # PASSED ALL CHECKS: It is a Yellow Leaf.
                    
                    # Draw Bounding Box (Green or Yellow)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 3)
                    
                    # Label
                    cv2.putText(frame, "Yellow Leaf", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Show Output
        cv2.imshow("Yellow Leaf Detection (Strict Mode)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_precision_yellow_detection()
