import cv2
import numpy as np

# Params
img_path = r"D:\MLProject\mapping 2D\grocery_store_v2.png"
img = cv2.imread(img_path)

height, width = img.shape[:2]
print(height, width)

new_width, new_height = 1280, 720
resized_img = cv2.resize(img, (new_width, new_height))

window_name = "Image Map"
cv2.namedWindow(window_name)

# Biến lưu
mouse_position = None
polygon_points = []
circle_points = []
homographies = []  # Lưu (polygon, M, size, warped_img)

def mouse_event(event, x, y, flags, param):
    global mouse_position, resized_img, circle_points, polygon_points, homographies
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Click: {x}, {y}")
        selected_poly = check_polygon_area((x, y))
        if selected_poly is not None:
            print("Điểm nằm trong polygon, sẽ transform")
            transform_point((x, y), selected_poly)
            return

        # Nếu chưa -> chọn điểm để tạo polygon
        circle_points.append((x, y))
        if len(circle_points) == 4:
            new_poly = circle_points.copy()
            print(f"Polygons: {new_poly}")
            polygon_points.append(new_poly)
            circle_points = []
            homography_transform(new_poly)

    if event == cv2.EVENT_MOUSEMOVE:
        mouse_position = (x, y)

def homography_calculate(pts_src):
    pts_src = np.array(pts_src, dtype=np.float32)
    width_top = np.linalg.norm(pts_src[0] - pts_src[1])
    width_bottom = np.linalg.norm(pts_src[3] - pts_src[2])
    max_width = int(max(width_top, width_bottom))
    height_left = np.linalg.norm(pts_src[0] - pts_src[3])
    height_right = np.linalg.norm(pts_src[1] - pts_src[2])
    max_height = int(max(height_left, height_right))

    pts_dst = np.array([
        [0, 0],
        [max_width - 1, 0],
        [max_width - 1, max_height - 1],
        [0, max_height - 1]
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(pts_src, pts_dst)
    warped = cv2.warpPerspective(img, M, (max_width, max_height))
    return M, (max_width, max_height), warped

def update_event(img, circle_points, mouse_position):
    img_display = img.copy()
    for poly in polygon_points:
        cv2.polylines(img_display, [np.array(poly, dtype=np.int32)],
                      isClosed=True, color=(0, 255, 255), thickness=2)
    for point in circle_points:
        cv2.circle(img_display, point, 3, (255, 0, 0), -1)

    if mouse_position:
        text = f"({mouse_position[0]}, {mouse_position[1]})"
        cv2.putText(img_display, text, (10, new_height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow(window_name, img_display)

cv2.setMouseCallback(window_name, mouse_event)

def homography_transform(poly):
    M, size, warped = homography_calculate(poly)
    homographies.append((np.array(poly, dtype=np.int32), M, size, warped))
    cv2.imshow(f"Warped {len(homographies)}", warped)
    print("Đã lưu homography.")

def check_polygon_area(point):
    for idx, (area, M, size, warped_img) in enumerate(homographies):
        result = cv2.pointPolygonTest(area, point, False)
        if result >= 0:
            return (idx, area, M, size, warped_img)
    return None

def transform_point(point, poly_data):
    idx, area, M, size, warped_img = poly_data
    pts = np.array([[point]], dtype=np.float32)
    transformed = cv2.perspectiveTransform(pts, M)
    tx, ty = transformed[0][0]

    # Vì đây là tọa độ theo hệ warped image
    print(f"Tọa độ trong ảnh warped (gốc ở 0,0): ({tx:.1f}, {ty:.1f})")

    # Vẽ điểm lên ảnh warped
    warped_copy = warped_img.copy()
    cv2.circle(warped_copy, (int(tx), int(ty)), 5, (0, 0, 255), -1)

    # Hiển thị tọa độ ngay trên ảnh warped
    cv2.putText(warped_copy, f"({int(tx)}, {int(ty)})", (int(tx)+10, int(ty)-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    cv2.imshow(f"Warped {idx+1}", warped_copy)


# Main loop
while True:
    update_event(resized_img, circle_points, mouse_position)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cv2.destroyAllWindows()
