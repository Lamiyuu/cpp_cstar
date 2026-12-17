import glob
import math
import os
import random

from core_math import (
    get_car_corners,
    point_in_polygon,
    point_to_segment_dist,
)


# ==========================================
# HÀM HÌNH HỌC: KIỂM TRA GIAO CẮT CẠNH OBB
# ==========================================
def _ccw(ax, ay, bx, by, cx, cy):
    return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)


def segments_intersect(p1, p2, p3, p4):
    """Kiểm tra 2 đoạn thẳng p1-p2 và p3-p4 có cắt nhau không."""
    return (
        _ccw(p1[0], p1[1], p3[0], p3[1], p4[0], p4[1])
        != _ccw(p2[0], p2[1], p3[0], p3[1], p4[0], p4[1])
        and _ccw(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
        != _ccw(p1[0], p1[1], p2[0], p2[1], p4[0], p4[1])
    )


def _car_edges_hit_polygon(car_corners, poly, c_min_x, c_max_x, c_min_y, c_max_y):
    """
    Kiểm tra 4 cạnh thân xe OBB có cắt bất kỳ cạnh nào của đa giác poly không.
    Có lọc nhanh AABB theo từng cạnh để giữ tốc độ cao trên bản đồ nhiều đỉnh.
    """
    n_p = len(poly)
    for j in range(n_p):
        p3 = poly[j]
        p4 = poly[(j + 1) % n_p]
        if (
            (p3[0] < c_min_x and p4[0] < c_min_x)
            or (p3[0] > c_max_x and p4[0] > c_max_x)
            or (p3[1] < c_min_y and p4[1] < c_min_y)
            or (p3[1] > c_max_y and p4[1] > c_max_y)
        ):
            continue
        for i in range(4):
            c1 = car_corners[i]
            c2 = car_corners[(i + 1) % 4]
            if segments_intersect(c1, c2, p3, p4):
                return True
    return False


def _poly_bbox(poly):
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), max(xs), min(ys), max(ys)


def _point_to_car_obb_dist(px, py, car_corners):
    """Khoảng cách ngắn nhất từ điểm (px, py) tới khung thân xe OBB (0 nếu nằm trong xe)."""
    if point_in_polygon((px, py), car_corners):
        return 0.0
    min_d = float("inf")
    for i in range(4):
        ax, ay = car_corners[i]
        bx, by = car_corners[(i + 1) % 4]
        d = point_to_segment_dist(px, py, ax, ay, bx, by)
        if d < min_d:
            min_d = d
    return min_d


# ==========================================
# ĐỌC DỮ LIỆU BẢN ĐỒ TỪ THƯ MỤC DATASET (AC300)
# ==========================================
def _parse_polygon_file(filepath):
    """
    Đọc danh sách đa giác từ file bản đồ AC300 (hỗ trợ cả file không đuôi
    outer_polygon / holes lẫn định dạng .txt / .csv / .poly).
    """
    polys = []
    curr = []
    if not os.path.isfile(filepath):
        return polys

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("//"):
                if len(curr) >= 3:
                    polys.append(curr)
                curr = []
                continue

            cleaned = (
                line.replace(",", " ")
                .replace(";", " ")
                .replace("(", " ")
                .replace(")", " ")
                .replace("[", " ")
                .replace("]", " ")
            )
            nums = []
            for tok in cleaned.split():
                try:
                    nums.append(float(tok))
                except ValueError:
                    pass

            if not nums:
                continue
            if len(nums) == 1:
                # Dòng chứa số lượng đỉnh hoặc số lượng đa giác
                if len(curr) >= 3:
                    polys.append(curr)
                curr = []
            elif len(nums) == 2:
                curr.append((nums[0], nums[1]))
            elif len(nums) >= 6 and len(nums) % 2 == 0:
                # Toàn bộ đa giác nằm trên cùng một dòng
                if len(curr) >= 3:
                    polys.append(curr)
                    curr = []
                polys.append([(nums[i], nums[i + 1]) for i in range(0, len(nums), 2)])
            else:
                # Trường hợp có thêm chỉ số ở đầu dòng (ví dụ: id x y)
                curr.append((nums[-2], nums[-1]))

    if len(curr) >= 3:
        polys.append(curr)
    return polys


def load_data(folder):
    """
    Đọc outer_poly và danh sách real_holes từ thư mục bản đồ AC300.
    Ưu tiên file không đuôi 'outer_polygon' và 'holes', có fallback cho .txt/.csv/.poly.
    """
    outer_poly = []
    real_holes = []

    if not folder or not os.path.isdir(folder):
        return outer_poly, real_holes

    # 1. Ưu tiên đọc trực tiếp file chuẩn của AC300 (không đuôi)
    outer_direct = os.path.join(folder, "outer_polygon")
    holes_direct = os.path.join(folder, "holes")

    if os.path.isfile(outer_direct):
        parsed = _parse_polygon_file(outer_direct)
        if parsed:
            outer_poly = parsed[0]
            if len(parsed) > 1:
                real_holes.extend(parsed[1:])

    if os.path.isfile(holes_direct):
        real_holes.extend(_parse_polygon_file(holes_direct))

    if outer_poly:
        return outer_poly, real_holes

    # 2. Fallback: tìm các file viền ngoài (outer / boundary / .poly)
    outer_candidates = []
    for pat in ("*outer*", "*boundary*", "*.poly"):
        outer_candidates.extend(
            p for p in sorted(glob.glob(os.path.join(folder, pat))) if os.path.isfile(p)
        )

    if outer_candidates:
        parsed = _parse_polygon_file(outer_candidates[0])
        if parsed:
            outer_poly = parsed[0]
            if len(parsed) > 1:
                real_holes.extend(parsed[1:])

    # 3. Tìm các file vật cản (hole / obs)
    hole_candidates = []
    for pat in ("*hole*", "*obs*"):
        hole_candidates.extend(
            p for p in sorted(glob.glob(os.path.join(folder, pat))) if os.path.isfile(p)
        )

    for hf in hole_candidates:
        if hf in outer_candidates:
            continue
        real_holes.extend(_parse_polygon_file(hf))

    # 4. Fallback cuối: thư mục chỉ có 1 file .txt/.csv chung
    if not outer_poly:
        all_files = sorted(
            glob.glob(os.path.join(folder, "*.txt")) + glob.glob(os.path.join(folder, "*.csv"))
        )
        for fp in all_files:
            parsed = _parse_polygon_file(fp)
            if parsed:
                outer_poly = parsed[0]
                if len(parsed) > 1:
                    real_holes.extend(parsed[1:])
                break

    return outer_poly, real_holes


# ==========================================
# VẬT CẢN ĐỘNG (NGƯỜI ĐI BỘ / SINH VIÊN)
# ==========================================
class DynamicObstacle:
    def __init__(self, x, y, radius, vx, vy):
        self.x = float(x)
        self.y = float(y)
        self.radius = float(radius)
        self.vx = float(vx)
        self.vy = float(vy)

    def move(
        self,
        dt,
        bounds,
        outer_poly,
        real_holes,
        robot_state=None,
        safe_car_radius=4.0,
        goal_pos=None,
        goal_radius=5.0,
    ):
        nx = self.x + self.vx * dt
        ny = self.y + self.vy * dt
        min_x, max_x, min_y, max_y = bounds

        hit_x = (nx - self.radius < min_x) or (nx + self.radius > max_x)
        hit_y = (ny - self.radius < min_y) or (ny + self.radius > max_y)

        if hit_x:
            self.vx = -self.vx
            nx = self.x + self.vx * dt
        if hit_y:
            self.vy = -self.vy
            ny = self.y + self.vy * dt

        blocked = False
        if outer_poly and not point_in_polygon((nx, ny), outer_poly):
            blocked = True

        if not blocked and real_holes:
            for h in real_holes:
                if point_in_polygon((nx, ny), h):
                    blocked = True
                    break
                n_h = len(h)
                for i in range(n_h):
                    ax, ay = h[i]
                    bx, by = h[(i + 1) % n_h]
                    if point_to_segment_dist(nx, ny, ax, ay, bx, by) < self.radius:
                        blocked = True
                        break
                if blocked:
                    break

        if not blocked and robot_state is not None:
            if math.hypot(nx - robot_state[0], ny - robot_state[1]) < (safe_car_radius + self.radius):
                blocked = True

        if not blocked and goal_pos is not None:
            if math.hypot(nx - goal_pos[0], ny - goal_pos[1]) < (goal_radius + self.radius):
                blocked = True

        if blocked:
            self.vx = -self.vx
            self.vy = -self.vy
        else:
            self.x = nx
            self.y = ny


def get_valid_random_pos(outer_poly, holes, bounds, margin=5.0, max_attempts=500):
    """Sinh một tọa độ (x, y) ngẫu nhiên hợp lệ nằm trong outer_poly và cách xa holes."""
    min_x, max_x, min_y, max_y = bounds
    for _ in range(max_attempts):
        rx = random.uniform(min_x + margin, max_x - margin)
        ry = random.uniform(min_y + margin, max_y - margin)
        if outer_poly and not point_in_polygon((rx, ry), outer_poly):
            continue
        if any(point_in_polygon((rx, ry), h) for h in holes):
            continue
        return (rx, ry)
    return ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5)


# ==========================================
# KIỂM TRA VA CHẠM CHÍNH XÁC (GÓC + CẠNH OBB)
# ==========================================
def check_collision_with_index(x, y, yaw, outer, holes, dyn_obs=None, t_lookahead=0.0):
    """
    Kiểm tra va chạm giữa thân xe OBB tại (x, y, yaw) với:
      - Tường bao & vạch kẻ gắn liền tường bao (outer) -> trả về (True, -1)
      - Các đa giác vật cản bên trong (holes[idx])     -> trả về (True, idx)
      - Vật cản động (dyn_obs) tại t=0 và t_lookahead  -> trả về (True, -3)
    Trả về (False, None) nếu an toàn.
    """
    car_corners = get_car_corners(x, y, yaw)
    xs = (car_corners[0][0], car_corners[1][0], car_corners[2][0], car_corners[3][0])
    ys = (car_corners[0][1], car_corners[1][1], car_corners[2][1], car_corners[3][1])
    c_min_x, c_max_x = min(xs), max(xs)
    c_min_y, c_max_y = min(ys), max(ys)

    # 1. Kiểm tra tường bao (outer): cả 4 góc và giao cắt 4 cạnh thân xe
    if outer:
        for corner in car_corners:
            if not point_in_polygon(corner, outer):
                return True, -1
        if _car_edges_hit_polygon(car_corners, outer, c_min_x, c_max_x, c_min_y, c_max_y):
            return True, -1

    # 2. Kiểm tra vật cản tĩnh / đảo đỗ xe (holes)
    if holes:
        for idx, h in enumerate(holes):
            if not h:
                continue
            h_min_x, h_max_x, h_min_y, h_max_y = _poly_bbox(h)
            if c_max_x < h_min_x or c_min_x > h_max_x or c_max_y < h_min_y or c_min_y > h_max_y:
                continue

            for corner in car_corners:
                if point_in_polygon(corner, h):
                    return True, idx

            if _car_edges_hit_polygon(car_corners, h, c_min_x, c_max_x, c_min_y, c_max_y):
                return True, idx

            # Trường hợp vật cản rất nhỏ nằm trọn bên trong thân xe
            if point_in_polygon(h[0], car_corners):
                return True, idx

    # 3. Kiểm tra vật cản động (hiện tại và dự đoán sau t_lookahead giây)
    if dyn_obs:
        for obs in dyn_obs:
            if _point_to_car_obb_dist(obs.x, obs.y, car_corners) <= obs.radius:
                return True, -3
            if t_lookahead > 0.0:
                fx = obs.x + obs.vx * t_lookahead
                fy = obs.y + obs.vy * t_lookahead
                if _point_to_car_obb_dist(fx, fy, car_corners) <= obs.radius:
                    return True, -3

    return False, None


def check_path_collision(path_x, path_y, path_yaw, outer, holes, dyn_obs=None):
    """Kiểm tra va chạm toàn bộ quỹ đạo — duyệt từng điểm một (không nhảy cách)."""
    for i in range(len(path_x)):
        collided, _ = check_collision_with_index(
            path_x[i], path_y[i], path_yaw[i], outer, holes, dyn_obs, 1.5
        )
        if collided:
            return True
    return False