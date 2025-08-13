import math

class PhoneUsageDetector:
    def __init__(self):
        self.right_ear_idx = 234
        self.left_ear_idx = 454

    def calculate_distance(self, p1, p2):
        return math.sqrt(
            (p1.x - p2.x)**2 + (p1.y - p2.y)**2 + (p1.z - p2.z)**2
        )

    def detect_phone_usage(self, face_landmarks, hand_landmarks):
        if face_landmarks is None or hand_landmarks is None:
            return False, ""

        right_ear = face_landmarks.landmark[self.right_ear_idx]
        left_ear = face_landmarks.landmark[self.left_ear_idx]

        wrist = hand_landmarks.landmark[0]
        index_tip = hand_landmarks.landmark[8]

        dist_right = self.calculate_distance(wrist, right_ear)
        dist_left = self.calculate_distance(wrist, left_ear)

        print(f"Right ear dist: {dist_right:.2f}, Left ear dist: {dist_left:.2f}")

        if dist_right < 0.2 or dist_left < 0.2:
            return True, "Phone Call Detected 📞"

        return False, ""
