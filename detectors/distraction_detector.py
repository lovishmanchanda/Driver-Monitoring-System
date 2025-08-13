import numpy as np

class HeadPoseEstimator:
    def __init__(self):
        print("[INFO] HeadPoseEstimator initialized (placeholder)")

    def is_distracted(self, mesh_points):
        """
        Dummy distraction check based on head tilt. Replace with real logic later.
        For now, just returns False always.
        """
        if mesh_points is None:
            return False

        # Future: Add 3D pose estimation using solvePnP or rotation matrix.
        # For now, simulate detection
        return False
