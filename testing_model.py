import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from xgboost import XGBClassifier
from collections import deque, Counter

model = XGBClassifier()
model.load_model("gesture_model_xgb.json")

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    running_mode=vision.RunningMode.VIDEO,
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
detector = vision.HandLandmarker.create_from_options(options)

history_left = deque(maxlen=7)
history_right = deque(maxlen=7)


def get_smoothed_prediction(history, new_pred):
  """Добавляет новое предсказание в буфер и возвращает самую частую цифру (моду)."""
  history.append(new_pred)
  # Находим значение, которое встречается чаще всего в окне
  most_common = Counter(history).most_common(1)
  return most_common[0][0]

HAND_CONNECTIONS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
]


def draw_landmarks_opencv(image, detection_result):
  """Отрисовка точек и скелета руки через OpenCV."""
  if not detection_result.hand_landmarks:
    return image

  h, w, _ = image.shape
  for hand_landmarks in detection_result.hand_landmarks:
    points = []
    for lm in hand_landmarks:
      cx, cy = int(lm.x * w), int(lm.y * h)
      points.append((cx, cy))
      cv2.circle(image, (cx, cy), 5, (0, 0, 255), -1)

    for connection in HAND_CONNECTIONS:
      pt1 = points[connection[0]]
      pt2 = points[connection[1]]
      cv2.line(image, pt1, pt2, (0, 255, 0), 2)

  return image


def extract_features(hand_landmarks):
  """Извлечение 73 признаков (63 координаты + 5 расстояний + 5 углов)."""
  raw_points = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])

  wrist = raw_points[0]
  centered_points = raw_points - wrist
  max_distance = np.linalg.norm(centered_points[9])

  if max_distance > 0:
    normalized_points = centered_points / max_distance
  else:
    normalized_points = centered_points

  coords = normalized_points.flatten()

  FINGER_TIPS = [4, 8, 12, 16, 20]
  distances = [
      np.linalg.norm(normalized_points[tip] - normalized_points[0])
      for tip in FINGER_TIPS
  ]

  FINGER_JOINTS = [(0, 2, 4), (0, 6, 8), (0, 10, 12), (0, 14, 16), (0, 18, 20)]
  angles = []
  for p1, p2, p3 in FINGER_JOINTS:
    v1 = normalized_points[p1] - normalized_points[p2]
    v2 = normalized_points[p3] - normalized_points[p2]
    norm_v1, norm_v2 = np.linalg.norm(v1), np.linalg.norm(v2)

    if norm_v1 > 0 and norm_v2 > 0:
      cos_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
      angle = np.arccos(np.clip(cos_angle, -1.0, 1.0))
    else:
      angle = 0.0
    angles.append(angle)

  features = np.hstack([coords, distances, angles])
  return features.reshape(1, -1)


cap = cv2.VideoCapture(0)
frame_timestamp_ms = 0

while cap.isOpened():
  ret, frame = cap.read()
  if not ret:
    break

  frame = cv2.flip(frame, 1)

  mp_image = mp.Image(
      image_format=mp.ImageFormat.SRGB,
      data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
  )

  frame_timestamp_ms += 33
  detection_result = detector.detect_for_video(mp_image, frame_timestamp_ms)

  frame = draw_landmarks_opencv(frame, detection_result)

  total_fingers = 0

  # Исправленный доступ к элементам результата детектора MediaPipe Tasks
  if detection_result.hand_landmarks and detection_result.handedness:
    for hand_landmarks, handedness in zip(
        detection_result.hand_landmarks, detection_result.handedness
    ):
      hand_label = handedness[0].category_name  # 'Left' или 'Right'
      if hand_label == 'Left':
          hand_label = 'Right'
      else:
          hand_label = 'Left'

      features = extract_features(hand_landmarks)

      # Предсказание
      fingers_count = int(model.predict(features)[0])

      if hand_label == "Left":
        smoothed_prediction = get_smoothed_prediction(
            history_left, fingers_count
        )
      else:
        smoothed_prediction = get_smoothed_prediction(
            history_right, fingers_count
        )

      total_fingers += smoothed_prediction

      wrist_x = int(hand_landmarks[0].x * frame.shape[1])
      wrist_y = int(hand_landmarks[0].y * frame.shape[0])

      cv2.putText(
          frame,
          f"{hand_label}: {smoothed_prediction}",
          (wrist_x - 30, wrist_y - 20),
          cv2.FONT_HERSHEY_SIMPLEX,
          0.7,
          (255, 255, 0),
          2,
      )

  cv2.putText(
      frame,
      f"Total Fingers: {total_fingers}",
      (20, 50),
      cv2.FONT_HERSHEY_SIMPLEX,
      1,
      (0, 255, 0),
      3,
  )

  cv2.imshow("Two Hands Finger Counter", frame)
  if cv2.waitKey(1) & 0xFF == ord("q"):
    break

cap.release()
cv2.destroyAllWindows()