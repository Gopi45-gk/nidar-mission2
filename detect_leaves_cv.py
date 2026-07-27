import cv2
import numpy as np

def detect_yellow_leaves():
    url = "http://100.101.107.187:8080/video"
    print(f"Connecting to {url}...")
    
    cap = cv2.VideoCapture(url)
    
    if not cap.isOpened():
        print("Failed to open camera. Trying without /video endpoint...")
        cap = cv2.VideoCapture("http://100.101.107.187:8080")
        if not cap.isOpened():
            print("Could not connect to camera.")
            return

    print("Camera connected. Press 'q' to exit.")

    # Define range of yellow color in HSV
    # H: 20-35 (Yellow-ish)
    lower_yellow = np.array([15, 60, 60])  # Lower bound (more lenient on orange/green side, and brightness)
    upper_yellow = np.array([40, 255, 255]) # Upper bound

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        # Resize for performance and easier viewing
        frame = cv2.resize(frame, (640, 480))
        
        # Convert BGR to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Threshold the HSV image to get only yellow colors
        mask = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        # Morphological operations to remove noise
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 500: # Filter small noise
                x, y, w, h = cv2.boundingRect(contour)
                
                # Draw Box
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
                cv2.putText(frame, "Yellow Leaf", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Show result
        cv2.imshow("Yellow Leaf Detection (CV)", frame)
        # cv2.imshow("Mask", mask) # Optional debug

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_yellow_leaves()
