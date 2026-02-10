import cv2
from model.feature_extraction import SimpleFaceExtractor

extractor = SimpleFaceExtractor()
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Correct method call
    features = extractor.extract_features(frame)

    if features is not None:
        cv2.putText(
            frame,
            f"Features: {len(features)}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("Live Face Features", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()