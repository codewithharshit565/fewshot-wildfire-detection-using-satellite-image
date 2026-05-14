import cv2
import numpy as np

def detect_fire_smoke(image):
    # Convert to HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Fire color range (approx)
    lower_fire = np.array([0, 100, 100])
    upper_fire = np.array([35, 255, 255])

    # Smoke color range (gray)
    lower_smoke = np.array([0, 0, 50])
    upper_smoke = np.array([180, 50, 200])

    fire_mask = cv2.inRange(hsv, lower_fire, upper_fire)
    smoke_mask = cv2.inRange(hsv, lower_smoke, upper_smoke)

    fire_pixels = cv2.countNonZero(fire_mask)
    smoke_pixels = cv2.countNonZero(smoke_mask)

    if fire_pixels > 500:
        return "🔥 Fire Detected"
    elif smoke_pixels > 500:
        return "🌫 Smoke Detected"
    else:
        return "✅ No Fire"