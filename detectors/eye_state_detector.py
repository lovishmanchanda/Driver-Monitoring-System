import numpy as np

def compute_ear(eye_landmarks):
    """Compute the Eye Aspect Ratio (EAR) from 6 eye landmarks."""
    p2_minus_p6 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
    p3_minus_p5 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
    p1_minus_p4 = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
    
    ear = (p2_minus_p6 + p3_minus_p5) / (2.0 * p1_minus_p4)
    return ear

def is_eye_closed(eye_landmarks, threshold=0.2):
    """Return True if eye is closed based on EAR threshold."""
    ear = compute_ear(eye_landmarks)
    return ear < threshold, ear
