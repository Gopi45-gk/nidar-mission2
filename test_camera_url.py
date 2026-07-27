import cv2

def test_url_camera():

    url = "http://192.168.137.56:8080/video" # IP provided by user
    print(f"Attempting to connect to {url}...")
    
    cap = cv2.VideoCapture(url)
    
    if not cap.isOpened():
        print(f"Failed {url}. Trying base...")
        cap = cv2.VideoCapture("http://192.168.137.56:8080")
    
    if not cap.isOpened():
        print("Failed to open video stream at /video. Trying base URL...")
        url_video = "http://100.108.248.250:8080/video"
        cap = cv2.VideoCapture(url_video)
        
    if not cap.isOpened():
        print("Error: Could not open video stream from URL.")
        return

    print(f"Camera stream opened successfully from {url}. Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to read frame")
            break

        cv2.imshow('IP Camera Test', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_url_camera()
