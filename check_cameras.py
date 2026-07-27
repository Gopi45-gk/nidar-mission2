import cv2

def list_ports():
    print("Checking for available cameras (this may take a moment)...")
    available_ports = []
    # Check indices 0 through 5
    for i in range(5):
        try:
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    print(f"Camera found at index {i}")
                    available_ports.append(i)
                else:
                    print(f"Camera index {i} opened but failed to read frame.")
                cap.release()
            else:
                pass
                # print(f"No camera at index {i}")
        except Exception as e:
            print(f"Error checking index {i}: {e}")
            
    if not available_ports:
        print("No cameras found.")
    else:
        print(f"Available camera indices: {available_ports}")
        print("Use index 0 for built-in webcam (usually) and higher numbers for external/USB cameras.")

if __name__ == '__main__':
    list_ports()
