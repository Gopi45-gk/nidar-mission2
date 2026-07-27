import cv2
import numpy as np

def NOTHING(x):
    pass

def test_camera():
    print("Initializing Precision Yellow Leaf Detection...")
    print("Press 'c' to toggle Calibration Mode (Trackbars).")
    print("Press 'q' to exit.")

    # ---------------------------------------------------------
    # INITIAL SETTINGS (Can be tuned in Calibration Mode)
    # ---------------------------------------------------------
    # Color: Golden Yellow
    LOWER_YELLOW = np.array([20, 100, 100])
    UPPER_YELLOW = np.array([32, 255, 255])
    MIN_AREA = 1000 
    SOLIDITY_THRES = 0.6
    
    # Calibration Mode State
    calibration_mode = False
    window_name = "Precision Yellow Leaf Detection"
    cv2.namedWindow(window_name)

    # Open webcam
    # IP Camera URL provided by user
    ip_camera_url = "http://100.101.107.187:8080/video"
    cap = cv2.VideoCapture(ip_camera_url)

    if not cap.isOpened() or not cap.read()[0]:
        print(f"Could not connect to IP Camera at {ip_camera_url}. Trying local webcams...")
        cap.release()
        cap = cv2.VideoCapture(1, cv2.CAP_DSHOW) 
        if not cap.isOpened() or not cap.read()[0]:
            cap.release()
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print("Error: Could not open any webcam.")
            return

    # Trackbars (Created once, hidden/shown logic handled by recreating window or ignoring)
    # Note: OpenCV doesn't easily hide trackbars, so we'll just read them if mode is on.
    # To avoid clutter, we only create them if requested, but simpler to have them always or toggle logic.
    # Let's create a separate window for settings if calibration is on.
    
    settings_window = "Settings"

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Can't receive frame.")
            break

        # 1. Preprocessing
        # Bilateral Filter preserves edges better than Gaussian
        blurred = cv2.bilateralFilter(frame, 9, 75, 75)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # 2. Get Thresholds (From Trackbars or Defaults)
        if calibration_mode:
            if cv2.getWindowProperty(settings_window, cv2.WND_PROP_VISIBLE) < 1:
                cv2.namedWindow(settings_window)
                cv2.createTrackbar("H Min", settings_window, LOWER_YELLOW[0], 179, NOTHING)
                cv2.createTrackbar("H Max", settings_window, UPPER_YELLOW[0], 179, NOTHING)
                cv2.createTrackbar("S Min", settings_window, LOWER_YELLOW[1], 255, NOTHING)
                cv2.createTrackbar("S Max", settings_window, UPPER_YELLOW[1], 255, NOTHING)
                cv2.createTrackbar("V Min", settings_window, LOWER_YELLOW[2], 255, NOTHING)
                cv2.createTrackbar("V Max", settings_window, UPPER_YELLOW[2], 255, NOTHING)
                cv2.createTrackbar("Min Area", settings_window, MIN_AREA, 10000, NOTHING)
                cv2.createTrackbar("Solidity", settings_window, int(SOLIDITY_THRES*100), 100, NOTHING)

            h_min = cv2.getTrackbarPos("H Min", settings_window)
            h_max = cv2.getTrackbarPos("H Max", settings_window)
            s_min = cv2.getTrackbarPos("S Min", settings_window)
            s_max = cv2.getTrackbarPos("S Max", settings_window)
            v_min = cv2.getTrackbarPos("V Min", settings_window)
            v_max = cv2.getTrackbarPos("V Max", settings_window)
            min_area_val = cv2.getTrackbarPos("Min Area", settings_window)
            solidity_val = cv2.getTrackbarPos("Solidity", settings_window) / 100.0

            curr_lower = np.array([h_min, s_min, v_min])
            curr_upper = np.array([h_max, s_max, v_max])
        else:
            if cv2.getWindowProperty(settings_window, cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow(settings_window)
            # Refined for Higher Accuracy
            curr_lower = np.array([22, 110, 110]) # Slightly tighter range
            curr_upper = np.array([32, 255, 255])
            min_area_val = 1500 # Ignore smaller noise
            solidity_val = 0.7 # Requires more "solid" shapes
            
            # Use defaults if trackbar not open, but here we override for accuracy
         
        # 3. Create Mask
        mask = cv2.inRange(hsv, curr_lower, curr_upper)

        # 4. Clean Mask (Morphology)
        # Close gaps then open to remove noise
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2) # More aggressive opening
        
        # 5. Find Objects
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area > min_area_val:
                x, y, w, h = cv2.boundingRect(contour)
                aspect = float(w)/h
                
                # Aspect Ratio Check (Stricter)
                if aspect < 0.3 or aspect > 3.0: 
                    continue 

                # Solidity Check
                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                if hull_area == 0: continue
                solidity = float(area) / hull_area
                
                if solidity > solidity_val: 
                    # PASSED
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
                    label = f"Yellow Leaf: {int(area)}"
                    cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Show Output
        cv2.imshow(window_name, frame)
        
        if calibration_mode:
            # Show the mask to understand what the computer sees
            cv2.imshow("Mask (Debug)", mask)
        else:
            if cv2.getWindowProperty("Mask (Debug)", cv2.WND_PROP_VISIBLE) >= 1:
                cv2.destroyWindow("Mask (Debug)")

        # Controls
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            calibration_mode = not calibration_mode
            print(f"Calibration Mode: {'ON' if calibration_mode else 'OFF'}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    test_camera()
