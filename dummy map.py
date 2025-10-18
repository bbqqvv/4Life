import cv2
import numpy as np
import json
import os
from ultralytics import YOLO


class HomographyMappingSystem:
    def __init__(self, img_path, config_file="homography_config.json"):
        self.img_path = img_path
        self.config_file = config_file
        self.img = cv2.imread(img_path)

        # Resize parameters
        self.original_height, self.original_width = self.img.shape[:2]
        self.new_width, self.new_height = 1280, 720
        self.resized_img = cv2.resize(self.img, (self.new_width, self.new_height))

        # Scale factors for coordinate conversion
        self.scale_x = self.original_width / self.new_width
        self.scale_y = self.original_height / self.new_height

        # UI variables
        self.mouse_position = None
        self.circle_points = []
        self.current_polygon_name = ""

        # Mapping data
        self.polygons = {}  # Enhanced structure with custom positions
        self.floor_plan_size = (800, 600)  # Floor plan canvas size

        # Floor plan interaction variables
        self.floor_plan_mouse_pos = None
        self.selected_polygon = None
        self.polygon_rects = {}  # Store rectangle coordinates for each polygon on floor plan

        # Drag & Resize state
        self.drag_state = {
            "mode": None,  # None, "drag", "resize"
            "polygon": None,
            "start_pos": None,
            "original_rect": None,
            "resize_corner": None  # "tl", "tr", "bl", "br"
        }

        # YOLO model (optional)
        self.yolo_model = None

        # Store detected people for continuous display
        self.detected_people = []

        # Windows
        self.window_name = "Homography Mapping Setup"
        self.floor_plan_window = "Interactive Floor Plan"
        cv2.namedWindow(self.window_name)
        cv2.namedWindow(self.floor_plan_window)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)
        cv2.setMouseCallback(self.floor_plan_window, self.floor_plan_mouse_callback)

        # Load existing config if exists
        self.load_config()

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Click: {x}, {y}")

            # Check if clicking inside existing polygon for testing
            selected_poly = self.check_point_in_polygon((x, y))
            if selected_poly:
                print(f"Testing transformation in polygon: {selected_poly}")
                self.transform_and_visualize((x, y), selected_poly)
                return

            # Add point for new polygon creation
            if self.current_polygon_name:
                self.circle_points.append((x, y))
                print(f"Added point {len(self.circle_points)}/4 for {self.current_polygon_name}")

                if len(self.circle_points) == 4:
                    self.create_polygon(self.current_polygon_name, self.circle_points.copy())
                    self.circle_points = []
                    self.current_polygon_name = ""

        elif event == cv2.EVENT_MOUSEMOVE:
            self.mouse_position = (x, y)

    def floor_plan_mouse_callback(self, event, x, y, flags, param):
        """Handle mouse events on floor plan window"""
        if event == cv2.EVENT_LBUTTONDOWN:
            print(f"Floor plan click: {x}, {y}")

            # Check for resize handle first
            resize_info = self.check_resize_handle((x, y))
            if resize_info:
                self.start_resize(resize_info, (x, y))
                return

            # Check which polygon was clicked for dragging
            clicked_polygon = self.check_floor_plan_click((x, y))
            if clicked_polygon:
                self.start_drag(clicked_polygon, (x, y))
            else:
                self.selected_polygon = None
                self.update_floor_plan_display()

        elif event == cv2.EVENT_LBUTTONUP:
            if self.drag_state["mode"]:
                self.end_drag_or_resize()

        elif event == cv2.EVENT_RBUTTONDOWN:
            # Right click for delete
            clicked_polygon = self.check_floor_plan_click((x, y))
            if clicked_polygon:
                self.delete_polygon(clicked_polygon)

        elif event == cv2.EVENT_MOUSEMOVE:
            self.floor_plan_mouse_pos = (x, y)

            if self.drag_state["mode"] == "drag":
                self.update_drag((x, y))
            elif self.drag_state["mode"] == "resize":
                self.update_resize((x, y))
            else:
                # Check for hover effect
                hover_polygon = self.check_floor_plan_click((x, y))
                if hover_polygon != self.selected_polygon:
                    self.update_floor_plan_display()

    def check_resize_handle(self, point):
        """Check if click is on a resize handle (corner) of selected polygon"""
        if not self.selected_polygon or self.selected_polygon not in self.polygon_rects:
            return None

        x, y = point
        rect_x, rect_y, rect_w, rect_h = self.polygon_rects[self.selected_polygon]

        handle_size = 8  # Size of resize handles

        # Check each corner
        corners = {
            "tl": (rect_x, rect_y),  # top-left
            "tr": (rect_x + rect_w, rect_y),  # top-right
            "bl": (rect_x, rect_y + rect_h),  # bottom-left
            "br": (rect_x + rect_w, rect_y + rect_h)  # bottom-right
        }

        for corner_name, (cx, cy) in corners.items():
            if abs(x - cx) <= handle_size and abs(y - cy) <= handle_size:
                return {"polygon": self.selected_polygon, "corner": corner_name}

        return None

    def start_drag(self, polygon_name, start_pos):
        """Start dragging a polygon"""
        self.selected_polygon = polygon_name
        self.drag_state = {
            "mode": "drag",
            "polygon": polygon_name,
            "start_pos": start_pos,
            "original_rect": self.polygon_rects[polygon_name],
            "resize_corner": None
        }
        print(f"Started dragging: {polygon_name}")

    def start_resize(self, resize_info, start_pos):
        """Start resizing a polygon"""
        self.selected_polygon = resize_info["polygon"]
        self.drag_state = {
            "mode": "resize",
            "polygon": resize_info["polygon"],
            "start_pos": start_pos,
            "original_rect": self.polygon_rects[resize_info["polygon"]],
            "resize_corner": resize_info["corner"]
        }
        print(f"Started resizing: {resize_info['polygon']} - {resize_info['corner']}")

    def update_drag(self, current_pos):
        """Update polygon position during drag"""
        if self.drag_state["mode"] != "drag":
            return

        start_x, start_y = self.drag_state["start_pos"]
        current_x, current_y = current_pos

        # Calculate offset
        dx = current_x - start_x
        dy = current_y - start_y

        # Update polygon position
        original_rect = self.drag_state["original_rect"]
        new_rect = (
            original_rect[0] + dx,
            original_rect[1] + dy,
            original_rect[2],
            original_rect[3]
        )

        # Keep within bounds
        new_rect = self.constrain_to_bounds(new_rect)

        # Update stored position
        self.polygon_rects[self.drag_state["polygon"]] = new_rect

        # Update display
        self.update_floor_plan_display()

    def update_resize(self, current_pos):
        """Update polygon size during resize"""
        if self.drag_state["mode"] != "resize":
            return

        current_x, current_y = current_pos
        original_rect = self.drag_state["original_rect"]
        corner = self.drag_state["resize_corner"]

        rect_x, rect_y, rect_w, rect_h = original_rect

        # Calculate new rectangle based on which corner is being dragged
        if corner == "tl":  # top-left
            new_x = min(current_x, rect_x + rect_w - 20)
            new_y = min(current_y, rect_y + rect_h - 20)
            new_w = rect_x + rect_w - new_x
            new_h = rect_y + rect_h - new_y
            new_rect = (new_x, new_y, new_w, new_h)
        elif corner == "tr":  # top-right
            new_y = min(current_y, rect_y + rect_h - 20)
            new_w = max(current_x - rect_x, 20)
            new_h = rect_y + rect_h - new_y
            new_rect = (rect_x, new_y, new_w, new_h)
        elif corner == "bl":  # bottom-left
            new_x = min(current_x, rect_x + rect_w - 20)
            new_w = rect_x + rect_w - new_x
            new_h = max(current_y - rect_y, 20)
            new_rect = (new_x, rect_y, new_w, new_h)
        elif corner == "br":  # bottom-right
            new_w = max(current_x - rect_x, 20)
            new_h = max(current_y - rect_y, 20)
            new_rect = (rect_x, rect_y, new_w, new_h)

        # Keep within bounds
        new_rect = self.constrain_to_bounds(new_rect)

        # Update stored position
        self.polygon_rects[self.drag_state["polygon"]] = new_rect

        # Update real-world size based on new rectangle size
        self.update_real_world_size(self.drag_state["polygon"], new_rect)

        # Update display
        self.update_floor_plan_display()

    def constrain_to_bounds(self, rect):
        """Keep rectangle within floor plan bounds"""
        x, y, w, h = rect

        # Minimum size
        w = max(w, 20)
        h = max(h, 20)

        # Keep within floor plan
        x = max(0, min(x, self.floor_plan_size[0] - w))
        y = max(0, min(y, self.floor_plan_size[1] - h))

        return (x, y, w, h)

    def update_real_world_size(self, polygon_name, new_rect):
        """Update real-world dimensions based on new rectangle size"""
        if polygon_name not in self.polygons:
            return

        # Calculate scale factor (pixels per meter)
        scale_factor = 50  # This can be adjusted

        new_w_meters = new_rect[2] / scale_factor
        new_h_meters = new_rect[3] / scale_factor

        # Update the polygon data
        self.polygons[polygon_name]["real_world_size"] = (new_w_meters, new_h_meters)

        print(f"Updated {polygon_name} size: {new_w_meters:.2f}m x {new_h_meters:.2f}m")

    def end_drag_or_resize(self):
        """End drag or resize operation"""
        if self.drag_state["polygon"]:
            # Save the new position/size to polygon data
            polygon_name = self.drag_state["polygon"]
            new_rect = self.polygon_rects[polygon_name]

            # Store custom position in polygon data
            if polygon_name in self.polygons:
                self.polygons[polygon_name]["floor_plan_pos"] = (new_rect[0], new_rect[1])
                if self.drag_state["mode"] == "resize":
                    # Real-world size already updated in update_resize
                    pass

            print(f"Finished {self.drag_state['mode']}: {polygon_name}")

        # Reset drag state
        self.drag_state = {
            "mode": None,
            "polygon": None,
            "start_pos": None,
            "original_rect": None,
            "resize_corner": None
        }

        # Save configuration
        self.save_config()

    def delete_polygon(self, polygon_name):
        """Delete a polygon"""
        if polygon_name in self.polygons:
            print(f"Deleting polygon: {polygon_name}")

            # Remove from data structures
            del self.polygons[polygon_name]
            if polygon_name in self.polygon_rects:
                del self.polygon_rects[polygon_name]

            # Clear selection if deleted polygon was selected
            if self.selected_polygon == polygon_name:
                self.selected_polygon = None

            # Close warped window if open
            try:
                cv2.destroyWindow(f"Selected - {polygon_name}")
                cv2.destroyWindow(f"Warped - {polygon_name}")
            except:
                pass

            # Update display
            self.update_floor_plan_display()

            # Save configuration
            self.save_config()
        else:
            print(f"Polygon {polygon_name} not found")

    def create_polygon(self, name, points):
        """Create a new polygon with homography transformation"""
        print(f"Creating polygon '{name}' with points: {points}")

        # Calculate homography
        pts_src = np.array(points, dtype=np.float32)

        # Calculate dimensions of the warped rectangle
        width_top = np.linalg.norm(pts_src[0] - pts_src[1])
        width_bottom = np.linalg.norm(pts_src[3] - pts_src[2])
        max_width = int(max(width_top, width_bottom))

        height_left = np.linalg.norm(pts_src[0] - pts_src[3])
        height_right = np.linalg.norm(pts_src[1] - pts_src[2])
        max_height = int(max(height_left, height_right))

        # Destination points (rectangle)
        pts_dst = np.array([
            [0, 0],
            [max_width - 1, 0],
            [max_width - 1, max_height - 1],
            [0, max_height - 1]
        ], dtype=np.float32)

        # Calculate homography matrix
        M = cv2.getPerspectiveTransform(pts_src, pts_dst)

        # Warp the image
        warped = cv2.warpPerspective(self.img, M, (max_width, max_height))

        # Ask user for real-world dimensions
        real_width = float(input(f"Enter real-world width for '{name}' in meters: "))
        real_height = float(input(f"Enter real-world height for '{name}' in meters: "))

        # Store polygon data with custom positioning
        self.polygons[name] = {
            "points": points,
            "homography": M.tolist(),  # Convert to list for JSON serialization
            "warped_size": (max_width, max_height),
            "real_world_size": (real_width, real_height),
            "floor_plan_pos": None  # Will be auto-calculated first time
        }

        # Show warped image
        cv2.imshow(f"Warped - {name}", warped)
        print(f"Polygon '{name}' created successfully!")

        # Update floor plan display
        self.update_floor_plan_display()

        # Save configuration
        self.save_config()

    def check_point_in_polygon(self, point):
        """Check if point is inside any polygon"""
        for name, poly_data in self.polygons.items():
            points = np.array(poly_data["points"], dtype=np.int32)
            result = cv2.pointPolygonTest(points, point, False)
            if result >= 0:
                return name
        return None

    def check_floor_plan_click(self, point):
        """Check which polygon rectangle was clicked on floor plan"""
        x, y = point
        for name, rect_coords in self.polygon_rects.items():
            rect_x, rect_y, rect_w, rect_h = rect_coords
            if rect_x <= x <= rect_x + rect_w and rect_y <= y <= rect_y + rect_h:
                return name
        return None

    def transform_and_visualize(self, point, polygon_name):
        """Transform point and visualize on both warped and floor plan"""
        poly_data = self.polygons[polygon_name]
        M = np.array(poly_data["homography"])

        # Transform to warped coordinates
        pts = np.array([[point]], dtype=np.float32)
        warped_coords = cv2.perspectiveTransform(pts, M)
        wx, wy = warped_coords[0][0]

        # Convert to real-world coordinates
        warped_size = poly_data["warped_size"]
        real_size = poly_data["real_world_size"]

        # Scale from warped pixels to real-world meters
        real_x = (wx / warped_size[0]) * real_size[0]
        real_y = (wy / warped_size[1]) * real_size[1]

        print(f"Original: {point}")
        print(f"Warped: ({wx:.1f}, {wy:.1f}) pixels")
        print(f"Real-world: ({real_x:.2f}m, {real_y:.2f}m)")

        # Visualize on floor plan
        self.visualize_on_floor_plan(polygon_name, (real_x, real_y))

    def create_interactive_floor_plan(self, highlight_polygon=None, people_positions=None):
        """Create interactive floor plan with drag/resize capabilities"""
        floor_plan = np.ones((self.floor_plan_size[1], self.floor_plan_size[0], 3), dtype=np.uint8) * 255

        # Draw grid
        grid_size = 50
        for i in range(0, self.floor_plan_size[0], grid_size):
            cv2.line(floor_plan, (i, 0), (i, self.floor_plan_size[1]), (200, 200, 200), 1)
        for i in range(0, self.floor_plan_size[1], grid_size):
            cv2.line(floor_plan, (0, i), (self.floor_plan_size[0], i), (200, 200, 200), 1)

        # Update polygon positions if needed
        self.update_polygon_positions()

        # Draw polygon boundaries on floor plan
        for name, poly_data in self.polygons.items():
            real_size = poly_data["real_world_size"]

            # Get rectangle coordinates
            if name in self.polygon_rects:
                rect_x, rect_y, rect_w, rect_h = self.polygon_rects[name]
            else:
                # Auto-position if not set
                rect_x, rect_y = self.calculate_auto_position(name)
                rect_w = max(int(real_size[0] * 50), 100)
                rect_h = max(int(real_size[1] * 50), 80)
                self.polygon_rects[name] = (rect_x, rect_y, rect_w, rect_h)

            # Choose color based on selection/hover/drag state
            base_color = (255, 200, 100) if "aisle" in name.lower() or "place" in name.lower() else (100, 255, 100)

            if self.drag_state["mode"] and self.drag_state["polygon"] == name:
                color = (150, 150, 255)  # Light purple while dragging/resizing
                border_color = (0, 0, 255)  # Blue border
                border_thickness = 3
            elif name == self.selected_polygon:
                color = (0, 255, 255)  # Yellow for selected
                border_color = (0, 0, 255)  # Red border
                border_thickness = 3
            elif name == highlight_polygon:
                color = tuple(min(255, int(c * 1.2)) for c in base_color)  # Brighter for hover
                border_color = (0, 0, 0)
                border_thickness = 2
            else:
                color = base_color
                border_color = (0, 0, 0)
                border_thickness = 2

            # Draw rectangle
            cv2.rectangle(floor_plan, (rect_x, rect_y), (rect_x + rect_w, rect_y + rect_h), color, -1)
            cv2.rectangle(floor_plan, (rect_x, rect_y), (rect_x + rect_w, rect_y + rect_h), border_color,
                          border_thickness)

            # Draw resize handles if selected
            if name == self.selected_polygon and not self.drag_state["mode"]:
                self.draw_resize_handles(floor_plan, (rect_x, rect_y, rect_w, rect_h))

            # Label
            label_y = rect_y - 10 if rect_y > 20 else rect_y + rect_h + 20
            cv2.putText(floor_plan, name, (rect_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Size info
            size_text = f"{real_size[0]:.1f}x{real_size[1]:.1f}m"
            cv2.putText(floor_plan, size_text, (rect_x + 5, rect_y + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)

        # Draw people if provided
        if people_positions:
            for i, person in enumerate(people_positions):
                polygon_name = person["polygon"]
                real_coords = person["real_coords"]
                confidence = person["confidence"]

                if polygon_name in self.polygon_rects:
                    rect_x, rect_y, rect_w, rect_h = self.polygon_rects[polygon_name]

                    # Position person within the polygon rectangle based on real coordinates
                    polygon_real_size = self.polygons[polygon_name]["real_world_size"]
                    rel_x = min(max(real_coords[0] / polygon_real_size[0], 0), 1)
                    rel_y = min(max(real_coords[1] / polygon_real_size[1], 0), 1)

                    point_x = rect_x + int(rel_x * rect_w)
                    point_y = rect_y + int(rel_y * rect_h)

                    # Ensure point is within rectangle bounds
                    point_x = max(rect_x + 8, min(rect_x + rect_w - 8, point_x))
                    point_y = max(rect_y + 8, min(rect_y + rect_h - 8, point_y))

                    # Draw person as colored circle with confidence-based color
                    if confidence > 0.8:
                        person_color = (0, 0, 255)  # Red for high confidence
                    elif confidence > 0.6:
                        person_color = (0, 165, 255)  # Orange for medium confidence
                    else:
                        person_color = (0, 255, 255)  # Yellow for low confidence

                    cv2.circle(floor_plan, (point_x, point_y), 10, person_color, -1)
                    cv2.circle(floor_plan, (point_x, point_y), 10, (0, 0, 0), 2)  # Black border

                    # Person label
                    cv2.putText(floor_plan, f"P{i + 1}", (point_x - 8, point_y + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

                    # Show confidence and coordinates near the person
                    info_text = f"C:{confidence:.2f}"
                    cv2.putText(floor_plan, info_text, (point_x + 15, point_y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)

                    coord_text = f"({real_coords[0]:.1f},{real_coords[1]:.1f}m)"
                    cv2.putText(floor_plan, coord_text, (point_x + 15, point_y + 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 0), 1)

        # Instructions (updated with people info)
        instructions = [
            "Left click: Select/Drag polygon",
            "Drag corners: Resize polygon",
            "Right click: Delete polygon",
            f"Selected: {self.selected_polygon or 'None'}",
            f"Mode: {self.drag_state['mode'] or 'None'}",
            f"People detected: {len(people_positions) if people_positions else 0}"
        ]

        for i, instruction in enumerate(instructions):
            cv2.putText(floor_plan, instruction, (10, self.floor_plan_size[1] - 110 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)

        return floor_plan

    def draw_resize_handles(self, img, rect):
        """Draw resize handles (corners) for selected polygon"""
        rect_x, rect_y, rect_w, rect_h = rect
        handle_size = 6

        # Corner positions
        corners = [
            (rect_x, rect_y),  # top-left
            (rect_x + rect_w, rect_y),  # top-right
            (rect_x, rect_y + rect_h),  # bottom-left
            (rect_x + rect_w, rect_y + rect_h)  # bottom-right
        ]

        for cx, cy in corners:
            cv2.rectangle(img,
                          (cx - handle_size // 2, cy - handle_size // 2),
                          (cx + handle_size // 2, cy + handle_size // 2),
                          (255, 255, 255), -1)
            cv2.rectangle(img,
                          (cx - handle_size // 2, cy - handle_size // 2),
                          (cx + handle_size // 2, cy + handle_size // 2),
                          (0, 0, 0), 1)

    def update_polygon_positions(self):
        """Update polygon positions, auto-calculate if needed"""
        for name, poly_data in self.polygons.items():
            if name not in self.polygon_rects:
                # Calculate position if not set
                if poly_data.get("floor_plan_pos"):
                    # Use saved custom position
                    pos_x, pos_y = poly_data["floor_plan_pos"]
                    real_size = poly_data["real_world_size"]
                    rect_w = max(int(real_size[0] * 50), 100)
                    rect_h = max(int(real_size[1] * 50), 80)
                    self.polygon_rects[name] = (pos_x, pos_y, rect_w, rect_h)
                else:
                    # Auto-calculate position
                    rect_x, rect_y = self.calculate_auto_position(name)
                    real_size = poly_data["real_world_size"]
                    rect_w = max(int(real_size[0] * 50), 100)
                    rect_h = max(int(real_size[1] * 50), 80)
                    self.polygon_rects[name] = (rect_x, rect_y, rect_w, rect_h)

    def calculate_auto_position(self, polygon_name):
        """Calculate automatic position for new polygons"""
        if "aisle" in polygon_name.lower() or "place" in polygon_name.lower():
            # Left side
            existing_left = [name for name in self.polygon_rects.keys()
                             if "aisle" in name.lower() or "place" in name.lower()]
            return 50, 50 + len(existing_left) * 130
        else:
            # Right side
            existing_right = [name for name in self.polygon_rects.keys()
                              if not ("aisle" in name.lower() or "place" in name.lower())]
            return 450, 50 + len(existing_right) * 130

    def update_floor_plan_display(self):
        """Update the floor plan display"""
        hover_polygon = None
        if self.floor_plan_mouse_pos:
            hover_polygon = self.check_floor_plan_click(self.floor_plan_mouse_pos)

        # Use detected people if available
        people_to_show = self.detected_people if hasattr(self, 'detected_people') and self.detected_people else None
        floor_plan = self.create_interactive_floor_plan(highlight_polygon=hover_polygon,
                                                        people_positions=people_to_show)
        cv2.imshow(self.floor_plan_window, floor_plan)

    def update_floor_plan_with_people(self):
        """Update floor plan specifically with detected people"""
        floor_plan = self.create_interactive_floor_plan(people_positions=self.detected_people)
        cv2.imshow(self.floor_plan_window, floor_plan)
        print("Floor plan updated with detected people positions!")

    def visualize_on_floor_plan(self, polygon_name, real_coords):
        """Create a floor plan visualization with highlighting"""
        floor_plan = self.create_interactive_floor_plan(highlight_polygon=polygon_name)

        # Add the specific point
        if polygon_name in self.polygon_rects:
            rect_x, rect_y, rect_w, rect_h = self.polygon_rects[polygon_name]
            point_x = rect_x + int((real_coords[0] / self.polygons[polygon_name]["real_world_size"][0]) * rect_w)
            point_y = rect_y + int((real_coords[1] / self.polygons[polygon_name]["real_world_size"][1]) * rect_h)

            # Ensure point is within bounds
            point_x = max(rect_x + 5, min(rect_x + rect_w - 5, point_x))
            point_y = max(rect_y + 5, min(rect_y + rect_h - 5, point_y))

            cv2.circle(floor_plan, (point_x, point_y), 8, (0, 0, 255), -1)
            cv2.putText(floor_plan, f"({real_coords[0]:.2f}, {real_coords[1]:.2f})",
                        (point_x + 10, point_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        cv2.imshow(self.floor_plan_window, floor_plan)

    def load_yolo_model(self, model_path="yolov8n.pt"):
        """Load YOLO model for person detection"""
        try:
            print(f"Loading YOLO model: {model_path}")
            self.yolo_model = YOLO(model_path)
            print(f"YOLO model loaded successfully: {model_path}")

            # Test detection to make sure it works
            print("Testing YOLO model...")
            test_results = self.yolo_model(self.resized_img, verbose=False,iou=0.6,conf=0.08)
            total_detections = sum(len(result.boxes) if result.boxes is not None else 0 for result in test_results)
            print(f"YOLO test: Found {total_detections} total detections")

        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            print("Person detection will be disabled")
            self.yolo_model = None

    def detect_and_map_people(self, confidence_threshold=0.5):
        """Detect people using YOLO and map their positions"""
        if self.yolo_model is None:
            print("YOLO model not loaded. Please call load_yolo_model() first.")
            return []

        print("Detecting people from resized image...")

        # Run detection on RESIZED image (consistent with polygon coordinates)
        results = self.yolo_model(self.resized_img, verbose=False)

        # Process detections
        people_positions = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Check if detection is a person (class 0 in COCO) and confidence > threshold
                    if int(box.cls[0]) == 0 and float(box.conf[0]) > confidence_threshold:  # person class
                        # Get bounding box coordinates (already in resized image coordinates)
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                        # Calculate center point of bounding box
                        center_x = int((x1 + x2) / 2)
                        center_y = int((y1 + y2) / 2)

                        confidence = float(box.conf[0])

                        print(f"Detected person at ({center_x}, {center_y}) with confidence {confidence:.3f}")

                        # Check which polygon this person is in (coordinates already match resized image)
                        polygon_name = self.check_point_in_polygon((center_x, center_y))
                        if polygon_name:
                            print(f"  Person is in polygon: {polygon_name}")

                            # Transform to real-world coordinates
                            poly_data = self.polygons[polygon_name]
                            M = np.array(poly_data["homography"])

                            # Transform point through homography
                            pts = np.array([[[center_x, center_y]]], dtype=np.float32)
                            warped_coords = cv2.perspectiveTransform(pts, M)
                            wx, wy = warped_coords[0][0]

                            # Convert warped pixel coordinates to real-world meters
                            warped_size = poly_data["warped_size"]
                            real_size = poly_data["real_world_size"]
                            real_x = (wx / warped_size[0]) * real_size[0]
                            real_y = (wy / warped_size[1]) * real_size[1]

                            print(f"  Warped coordinates: ({wx:.1f}, {wy:.1f}) pixels")
                            print(f"  Real-world coordinates: ({real_x:.2f}, {real_y:.2f}) meters")

                            people_positions.append({
                                "polygon": polygon_name,
                                "real_coords": (real_x, real_y),
                                "warped_coords": (wx, wy),
                                "resized_coords": (center_x, center_y),
                                "bbox": (x1, y1, x2, y2),
                                "confidence": confidence
                            })
                        else:
                            print(f"  Person at ({center_x}, {center_y}) is not inside any polygon")
                    else:
                        if int(box.cls[0]) == 0:  # Person but low confidence
                            conf = float(box.conf[0])
                            print(
                                f"Person detected with low confidence ({conf:.3f} < {confidence_threshold}), skipping")

        print(f"Total people detected in polygons: {len(people_positions)}")
        return people_positions

    def visualize_detection_on_main_image(self, people_positions):
        """Show detection results on the main resized image"""
        detection_img = self.resized_img.copy()

        # Draw existing polygons
        for name, poly_data in self.polygons.items():
            points = np.array(poly_data["points"], dtype=np.int32)
            cv2.polylines(detection_img, [points], isClosed=True, color=(0, 255, 255), thickness=2)

            # Label the polygon
            center = np.mean(points, axis=0).astype(int)
            cv2.putText(detection_img, name, tuple(center),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Draw detected people
        for i, person in enumerate(people_positions):
            x, y = person["resized_coords"]
            bbox = person["bbox"]
            confidence = person["confidence"]
            polygon = person["polygon"]
            real_coords = person["real_coords"]

            # Draw bounding box
            x1, y1, x2, y2 = [int(coord) for coord in bbox]
            cv2.rectangle(detection_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw center point
            cv2.circle(detection_img, (x, y), 5, (255, 0, 0), -1)

            # Add labels
            label = f"P{i + 1}: {confidence:.2f}"
            cv2.putText(detection_img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Add real-world coordinates
            coords_text = f"({real_coords[0]:.1f}, {real_coords[1]:.1f}m)"
            cv2.putText(detection_img, coords_text, (x1, y2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

            # Add polygon name
            cv2.putText(detection_img, polygon, (x1, y2 + 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        # Show detection image
        cv2.imshow("People Detection Results", detection_img)
        print(f"Detection visualization shown. Press any key to close.")

    def update_display(self):
        """Update the main display window"""
        display_img = self.resized_img.copy()

        # Draw existing polygons
        for name, poly_data in self.polygons.items():
            points = np.array(poly_data["points"], dtype=np.int32)
            cv2.polylines(display_img, [points], isClosed=True, color=(0, 255, 255), thickness=2)

            # Label the polygon
            center = np.mean(points, axis=0).astype(int)
            cv2.putText(display_img, name, tuple(center),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        # Draw current polygon points
        for point in self.circle_points:
            cv2.circle(display_img, point, 5, (255, 0, 0), -1)

        # Draw mouse position
        if self.mouse_position:
            cv2.putText(display_img, f"{self.mouse_position}",
                        (10, self.new_height - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Instructions
        instructions = [
            "ESC: Exit",
            "n: New polygon",
            "s: Save config",
            "d: Detect people (if YOLO loaded)",
            "r: Reset polygon positions",
            f"Current: {self.current_polygon_name if self.current_polygon_name else 'None'}"
        ]

        for i, instruction in enumerate(instructions):
            cv2.putText(display_img, instruction, (10, 30 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow(self.window_name, display_img)

    def save_config(self):
        """Save configuration to JSON file"""
        config = {
            "img_path": self.img_path,
            "img_dimensions": {"width": self.original_width, "height": self.original_height},
            "floor_plan_size": self.floor_plan_size,
            "polygons": self.polygons
        }

        with open(self.config_file, 'w') as f:
            json.dump(config, f, indent=2)
        print(f"Configuration saved to {self.config_file}")

    def load_config(self):
        """Load configuration from JSON file"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r') as f:
                    config = json.load(f)

                self.polygons = config.get("polygons", {})
                self.floor_plan_size = tuple(config.get("floor_plan_size", (800, 600)))
                print(f"Configuration loaded from {self.config_file}")
                print(f"Found {len(self.polygons)} saved polygons")
            except Exception as e:
                print(f"Error loading config: {e}")

    def visualize_all_people_on_floor_plan(self, people_positions):
        """Visualize all detected people on interactive floor plan"""
        floor_plan = self.create_interactive_floor_plan(people_positions=people_positions)
        cv2.imshow(self.floor_plan_window, floor_plan)

    def update_floor_plan_with_people(self):
        """Update floor plan specifically with detected people"""
        if hasattr(self, 'detected_people') and self.detected_people:
            floor_plan = self.create_interactive_floor_plan(people_positions=self.detected_people)
            cv2.imshow(self.floor_plan_window, floor_plan)
            print("Floor plan updated with detected people positions!")
        else:
            self.update_floor_plan_display()

    def reset_polygon_positions(self):
        """Reset all polygons to default positions"""
        self.polygon_rects = {}
        for name in self.polygons.keys():
            if "floor_plan_pos" in self.polygons[name]:
                self.polygons[name]["floor_plan_pos"] = None
        self.update_floor_plan_display()
        self.save_config()

    def run(self):
        """Main application loop"""
        print("=== Homography Mapping System ===")
        print("Instructions:")
        print("- Press 'n' to start creating a new polygon")
        print("- Click 4 points clockwise to define polygon")
        print("- Click inside existing polygons to test transformation")
        print("- Press 'd' to detect people (requires YOLO)")
        print("- Press 's' to save configuration")
        print("- Press ESC to exit")
        print("- FLOOR PLAN: Left click=Select/Drag, Drag corners=Resize, Right click=Delete")
        print("- Press 'r' to reset all polygon positions")

        # Initialize floor plan display
        self.update_floor_plan_display()

        while True:
            self.update_display()
            key = cv2.waitKey(1) & 0xFF

            if key == 27:  # ESC
                break
            elif key == ord('n'):  # New polygon
                name = input("Enter polygon name (e.g., 'aisle_1', 'checkout_1'): ")
                if name:
                    self.current_polygon_name = name
                    self.circle_points = []
                    print(f"Creating new polygon: {name}. Click 4 points clockwise.")
            elif key == ord('s'):  # Save
                self.save_config()
            elif key == ord('r'):  # Reset positions
                self.reset_polygon_positions()
                print("Reset all polygon positions to default")
            elif key == ord('d'):  # Detect people
                print("Starting people detection...")
                people = self.detect_and_map_people(confidence_threshold=0.5)
                if people and len(people) > 0:
                    print(f"\nSuccessfully detected {len(people)} people:")
                    for i, person in enumerate(people):
                        print(f"  Person {i + 1}:")
                        print(f"    Location: {person['polygon']}")
                        print(
                            f"    Real-world coords: ({person['real_coords'][0]:.2f}m, {person['real_coords'][1]:.2f}m)")
                        print(f"    Confidence: {person['confidence']:.3f}")
                        print(f"    Bounding box: {[int(x) for x in person['bbox']]}")

                    # Store detected people for continuous display
                    self.detected_people = people

                    # Update floor plan with detected people
                    self.update_floor_plan_with_people()

                    # Also show detection on main image
                    self.visualize_detection_on_main_image(people)

                    print(f"\n2D Floor Plan updated with {len(people)} detected people!")
                    print("The floor plan now shows real-time people positions.")
                else:
                    # Clear previous detections
                    self.detected_people = []
                    self.update_floor_plan_display()

                    print("No people detected in polygons")
                    print("Possible reasons:")
                    print("1. No people visible in the image")
                    print("2. People are outside the defined polygons")
                    print("3. Detection confidence is too low (< 0.5)")
                    print("4. YOLO model not properly loaded")

        cv2.destroyAllWindows()


# Usage example
if __name__ == "__main__":
    # Initialize the system
    system = HomographyMappingSystem(r"D:\MLProject\mapping 2D\grocery_store_v3.png")

    # Optional: Load YOLO model for people detection
    system.load_yolo_model("yolo11n.pt")

    # Run the application
    system.run()