import cv2
import mediapipe as mp
import numpy as np
import time
from .distraction_detector import HeadPoseEstimator



class FaceEyeDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(static_image_mode=False,
                                                    max_num_faces=1,
                                                    refine_landmarks=True,  # Iris tracking
                                                    min_detection_confidence=0.5,
                                                    min_tracking_confidence=0.5)
        self.mp_drawing = mp.solutions.drawing_utils
        self.drawing_spec = self.mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

        # 👁️ Blink tracking state
        self.blink_count = 0
        self.eye_closed = False

        # ⚠️ Drowsiness tracking
        self.drowsy_frame_count = 0
        self.DROWSINESS_THRESHOLD_FRAMES = 30  # ~1 sec if 30 fps

        # Distraction detection parameters
        self.head_pose_warning_shown = False
        self.dist_frame_count = 0
        self.DISTRACTION_THRESHOLD_FRAMES = 30  # ~1 sec at 30 FPS
        self.head_pose_estimator = HeadPoseEstimator()

        # 👁️ Iris movement tracking
        self.prev_left_iris_center = None
        self.prev_right_iris_center = None
        self.phone_use_frame_count = 0
        self.side_look_frame_count = 0
        self.ACTION_THRESHOLD_FRAMES = 20

    def _euclidean_distance(self, p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def _calculate_ear(self, eye_landmarks):
        A = self._euclidean_distance(eye_landmarks[1], eye_landmarks[5])
        B = self._euclidean_distance(eye_landmarks[2], eye_landmarks[4])
        C = self._euclidean_distance(eye_landmarks[0], eye_landmarks[3])
        ear = (A + B) / (2.0 * C)
        return ear

    def _calculate_center(self, points):
        return np.mean(points, axis=0).astype("int")

    def detect(self, frame):
        # Basic face mesh overlay
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                self.mp_drawing.draw_landmarks(
                    image=frame,
                    landmark_list=face_landmarks,
                    connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=self.drawing_spec)
        return frame

    def detect_with_landmarks(self, frame):
        start_time = time.time()

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            h, w, _ = frame.shape
            mesh_points = np.array([
                [int(point.x * w), int(point.y * h)]
                for point in landmarks
            ])

            # ✅ Draw full face mesh
            self.mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=results.multi_face_landmarks[0],
                connections=self.mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.drawing_spec)

            # ✅ Draw iris mesh in yellow
            self.mp_drawing.draw_landmarks(
                image=frame,
                landmark_list=results.multi_face_landmarks[0],
                connections=self.mp_face_mesh.FACEMESH_IRISES,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=1))

            # 👁️ EAR-based blink detection
            LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
            RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

            left_eye = [mesh_points[i] for i in LEFT_EYE_IDX]
            right_eye = [mesh_points[i] for i in RIGHT_EYE_IDX]

            left_ear = self._calculate_ear(left_eye)
            right_ear = self._calculate_ear(right_eye)
            ear = (left_ear + right_ear) / 2.0

            for pt in left_eye + right_eye:
                cv2.circle(frame, tuple(pt), 2, (0, 255, 0), -1)

            # Show EAR
            cv2.putText(frame, f"EAR: {ear:.2f}", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            EAR_THRESHOLD = 0.21
            if ear < EAR_THRESHOLD:
                self.drowsy_frame_count += 1
                if not self.eye_closed:
                    self.blink_count += 1
                    self.eye_closed = True
            else:
                self.eye_closed = False
                self.drowsy_frame_count = 0

            # Show blink count
            cv2.putText(frame, f"Blinks: {self.blink_count}", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            # ⚠️ Drowsiness Warning
            if self.drowsy_frame_count >= self.DROWSINESS_THRESHOLD_FRAMES:
                cv2.putText(frame, "DROWSINESS DETECTED ⚠️", (30, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

            # 👁️ Iris center detection
            LEFT_IRIS = [474, 475, 476, 477]
            RIGHT_IRIS = [469, 470, 471, 472]

            left_iris_pts = np.array([mesh_points[i] for i in LEFT_IRIS])
            right_iris_pts = np.array([mesh_points[i] for i in RIGHT_IRIS])

            left_center = self._calculate_center(left_iris_pts)
            right_center = self._calculate_center(right_iris_pts)

            cv2.circle(frame, tuple(left_center), 2, (0, 0, 255), -1)   # Red dot on left pupil
            cv2.circle(frame, tuple(right_center), 2, (0, 0, 255), -1)  # Red dot on right pupil

            # 👀 Track iris movement for phone usage
            iris_movement_threshold = 15  # Tune this if needed

            if self.prev_left_iris_center is not None and self.prev_right_iris_center is not None:
                left_shift = np.linalg.norm(np.array(left_center) - np.array(self.prev_left_iris_center))
                right_shift = np.linalg.norm(np.array(right_center) - np.array(self.prev_right_iris_center))

                if left_shift > iris_movement_threshold or right_shift > iris_movement_threshold:
                    self.phone_use_frame_count += 1
                else:
                    self.phone_use_frame_count = max(0, self.phone_use_frame_count - 1)

                if self.phone_use_frame_count >= self.ACTION_THRESHOLD_FRAMES:
                    cv2.putText(frame, "PHONE USAGE DETECTED 📱", (30, 180),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

            # Update previous iris centers
            self.prev_left_iris_center = left_center
            self.prev_right_iris_center = right_center


            # Show FPS (frame rate)
            end_time = time.time()
            delta = end_time - start_time
            fps = 1 / delta if delta > 0 else 0

            cv2.putText(frame, f"FPS: {fps:.1f}", (500, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 🧠 Head Pose / Distraction detection
            distraction = self.head_pose_estimator.is_distracted(mesh_points)

            if distraction:
                self.dist_frame_count += 1
            else:
                self.dist_frame_count = 0

            if self.dist_frame_count >= self.DISTRACTION_THRESHOLD_FRAMES:
                cv2.putText(frame, "DISTRACTED: Not looking at road!", (30, 140),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)


            return {
                'frame': frame,
                'landmarks': landmarks,
                'left_iris_center': tuple(left_center),
                'right_iris_center': tuple(right_center),
                'ear': ear,
                'blink_count': self.blink_count
            }

        else:
            return {'frame': frame, 'landmarks': None}


