import cv2
import numpy as np
from detectors.face_eye_detector import FaceEyeDetector
from detectors.eye_state_detector import is_eye_closed
from utils.phone_usage_detector import PhoneUsageDetector  # Make sure this path is correct

# Eye landmark indices (MediaPipe's 468-point model)
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

def extract_eye_points(landmarks, indices, width, height):
    return np.array([[landmarks[i].x * width, landmarks[i].y * height] for i in indices], dtype=np.float32)

def run_detector():
    detector = FaceEyeDetector()
    phone_usage_detector = PhoneUsageDetector()  # ✅ Initialize phone usage detector
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("[ERROR] Cannot access webcam")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        height, width = frame.shape[:2]

        # Detect face and get landmarks
        result = detector.detect_with_landmarks(frame)
        annotated_frame = result['frame']
        landmarks = result['landmarks']
        hand_landmarks = result.get('hand_landmarks')  # ✅ You must return hand_landmarks from face_eye_detector

        if landmarks is not None:
            # Get eye landmark coordinates
            left_eye = extract_eye_points(landmarks, LEFT_EYE_IDX, width, height)
            right_eye = extract_eye_points(landmarks, RIGHT_EYE_IDX, width, height)

            # Check if eyes are closed using EAR
            left_closed, left_ear = is_eye_closed(left_eye)
            right_closed, right_ear = is_eye_closed(right_eye)

            # Show EAR and eye state on screen
            status = f"LEFT: {'Closed' if left_closed else 'Open'} ({left_ear:.2f}) | RIGHT: {'Closed' if right_closed else 'Open'} ({right_ear:.2f})"
            cv2.putText(annotated_frame, status, (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            # Draw circles on both eyes
            for pt in np.vstack((left_eye, right_eye)):
                cv2.circle(annotated_frame, tuple(pt.astype(int)), 2, (0, 255, 255), -1)

            # ✅ Detect phone usage
            is_phone, phone_msg = phone_usage_detector.detect_phone_usage(landmarks, hand_landmarks)
            if is_phone:
                cv2.putText(annotated_frame, phone_msg, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

        cv2.imshow("Driver Monitor - Face & Eye State", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("[INFO] Starting Driver Activity Tracker (Phase 1 - Eye State + Phone Detection)")
    run_detector()
