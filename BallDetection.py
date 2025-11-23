import cv2
import numpy as np

VIDEO_PATH = "MyWork\\ballDetection.mp4"

cap = cv2.VideoCapture(VIDEO_PATH)
ball_path = []   # store all detected positions

# Kalman filter initialization
kalman = cv2.KalmanFilter(4, 2)  # 4 state variables (x, y, dx, dy), 2 measurements (x, y)
kalman.measurementMatrix = np.array([[1,0,0,0],
                                     [0,1,0,0]], np.float32)
kalman.transitionMatrix = np.array([[1,0,1,0],
                                    [0,1,0,1],
                                    [0,0,1,0],
                                    [0,0,0,1]], np.float32)
kalman.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
kalman.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5

# Function to check circle-like contour
def is_circle(contour, tolerance=0.3):
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return False
    circularity = 4 * np.pi * (area / (perimeter ** 2))
    return 1 - tolerance <= circularity <= 1 + tolerance

# Function for linear interpolation (for smooth path)
def interpolate_points(p1, p2, steps=5):
    points = []
    for i in range(steps):
        t = i / steps
        x = int(p1[0] * (1 - t) + p2[0] * t)
        y = int(p1[1] * (1 - t) + p2[1] * t)
        points.append((x, y))
    return points

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)
    
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_green = np.array([35, 60, 50])
    upper_green = np.array([80, 255, 255])
    
    mask = cv2.inRange(hsv, lower_green, upper_green)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))
    mask = cv2.dilate(mask, np.ones((2,2), np.uint8), iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ball_center = None

    # Detect ball from mask contours
    for cnt in contours:
        if cv2.contourArea(cnt) < 30:
            continue

        if is_circle(cnt):
            (x, y), r = cv2.minEnclosingCircle(cnt)
            ball_center = (int(x), int(y))
            # Kalman correction step
            measured = np.array([[np.float32(ball_center[0])],
                                 [np.float32(ball_center[1])]])
            kalman.correct(measured)
            break

    # Kalman prediction (even if ball is not detected)
    predicted = kalman.predict()
    pred_center = (int(predicted[0]), int(predicted[1]))

    # Store only predicted points in path
    ball_path.append(pred_center)

    # Draw trajectory (RED) smoothly
    for i in range(1, len(ball_path)):
        p1 = ball_path[i-1]
        p2 = ball_path[i]
        interp_points = interpolate_points(p1, p2, steps=5)
        for pt in interp_points:
            cv2.circle(frame, pt, 3, (0, 0, 255), -1)  # red path

    # Highlight current ball position (GREEN if detected, else predicted)
    if ball_center is not None:
        cv2.circle(frame, ball_center, 10, (0, 255, 0), 2)
        cv2.putText(frame, "Current Position", (ball_center[0]+10, ball_center[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    else:
        cv2.circle(frame, pred_center, 10, (0, 255, 255), 2)
        cv2.putText(frame, "Predicted Position", (pred_center[0]+10, pred_center[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("DRS Ball Tracking", frame)
    cv2.imshow("Mask", mask)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
