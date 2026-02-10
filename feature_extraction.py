import cv2
import numpy as np

class SimpleFaceExtractor:
    """
    Windows-safe facial feature extractor using OpenCV.
    Returns fixed-length feature vectors for stable baseline computation.
    """

    MAX_EYES = 2          # Maximum number of eyes considered
    FEATURES_PER_EYE = 4  # x, y, width, height normalized
    FACE_SIZE_FEATURES = 2  # width & height normalized
    TOTAL_FEATURES = MAX_EYES * FEATURES_PER_EYE + FACE_SIZE_FEATURES

    def __init__(self):
        # Load Haar cascades
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

    def extract_features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        if len(faces) == 0:
            # No face detected, return zero vector
            return np.zeros(self.TOTAL_FEATURES, dtype=np.float32)

        # Choose largest face
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        roi = gray[y:y+h, x:x+w]

        features = []

        eyes = self.eye_cascade.detectMultiScale(roi)
        for (ex, ey, ew, eh) in eyes[:self.MAX_EYES]:
            features.extend([ex / w, ey / h, ew / w, eh / h])

        # Pad if fewer than MAX_EYES
        while len(features) < self.MAX_EYES * self.FEATURES_PER_EYE:
            features.extend([0.0] * self.FEATURES_PER_EYE)

        # Add face size features
        features.extend([w / 640, h / 480])

        vec = np.array(features, dtype=np.float32)

        # Normalize to unit vector if non-zero
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm

        return vec