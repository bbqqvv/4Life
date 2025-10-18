import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO

# 1. Load model YOLO (người)
model = YOLO("yolo11n")  # model nhỏ, nhanh

# 2. Load 1 frame
frame = cv2.imread(r"D:\MLProject\mapping 2D\grocery_store.png")

# 3. Detect người
results = model(frame)
people_boxes = []
for r in results[0].boxes:
    if int(r.cls) == 0:  # class 0 = person
        x1, y1, x2, y2 = r.xyxy[0].cpu().numpy()
        cx, cy = (x1+x2)/2, (y1+y2)/2
        people_boxes.append((cx, cy))

print("Người detect được:", people_boxes)

# 4. Chọn 4 điểm mốc trong ảnh (góc phòng)
# Ví dụ: [(100,500), (800,500), (800,100), (100,100)]
src_points = np.array([[100,500], [800,500], [800,100], [100,100]], dtype=np.float32)

# 5. Định nghĩa map 2D (ví dụ phòng 1000x600 pixel)
dst_points = np.array([[0,0], [1000,0], [1000,600], [0,600]], dtype=np.float32)

# 6. Tính homography
H, _ = cv2.findHomography(src_points, dst_points)

# 7. Mapping tọa độ người sang map
mapped_people = []
for (cx, cy) in people_boxes:
    pt = np.array([[[cx, cy]]], dtype=np.float32)
    dst = cv2.perspectiveTransform(pt, H)
    mapped_people.append((int(dst[0][0][0]), int(dst[0][0][1])))

print("Người trên map:", mapped_people)

# 8. Visualization Map
map_img = np.ones((600,1000,3), dtype=np.uint8) * 220  # background xám
for (mx, my) in mapped_people:
    cv2.circle(map_img, (mx,my), 10, (0,0,255), -1)  # chấm đỏ

# Hiển thị
plt.subplot(1,2,1)
plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
plt.title("Original Frame")

plt.subplot(1,2,2)
plt.imshow(cv2.cvtColor(map_img, cv2.COLOR_BGR2RGB))
plt.title("2D Map")

plt.show()
