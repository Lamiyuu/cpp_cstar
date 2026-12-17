import glob
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import pygame

from config import (
    BLACK,
    BLUE,
    CAR_COLOR,
    CAR_L,
    CAR_WIDTH,
    DUBINS_COLOR,
    FPS,
    GOAL_RADIUS,
    GREEN,
    LOOKAHEAD_STEPS,
    RED,
    REVERSE_COLOR,
    VELOCITY_MAX,
    WHITE,
    WINDOW_SIZE,
)
from core_math import (
    get_car_corners,
    normalize_angle,
    point_in_polygon,
    point_to_segment_dist,
)
from energy_tracker import EnergyTracker
from environment import DynamicObstacle, check_collision_with_index
from planners import (
    KinematicMCPP,
    KinematicRRT,
    amugopia_sabo_ordering,
    get_topological_path,
)
from rrt_planners import (
    APFRRTStar,
    BiAPFRRTStar,
    BiRRTStar,
    MSBiRRTStar,
    RRTStar,
)

# ==========================================
# CẤU HÌNH BÃI ĐỖ XE & KỊCH BẢN JSON
# ==========================================
ALGO_MODES = [
    "MCPP_Original",
    "RRT_Original",
    "MS-BI-RRT*",
    "RRT*",
    "BI-RRT*",
    "APF-RRT*",
    "BI-APF-RRT*",
]

PARKING_SCENARIO_FILE = "parking_scenarios.json"
MAX_PLANNER_NODES = 6000

# Cấu hình resize (max_px) & kích thước vật lý (m) riêng cho từng ảnh bãi đỗ xe
# Đã đo theo độ rộng ô đỗ thực tế để xe dài 5m x rộng 2m đỗ vừa vặn
PARKING_IMAGE_PROFILES = {
    "parking_lot_1": {"resize_max_px": 1000, "logical_size": 75.0, "threshold": 215},
    "parking_lot_2": {"resize_max_px": 1000, "logical_size": 105.0, "threshold": 215},
}
DEFAULT_PARKING_PROFILE = {"resize_max_px": 1000, "logical_size": 90.0, "threshold": 215}
REAL_MAP_LOGICAL_SIZE = 500.0


def load_parking_scenarios(filepath=PARKING_SCENARIO_FILE):
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def save_parking_scenarios(data, filepath=PARKING_SCENARIO_FILE):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


# ==========================================
# ĐỌC ẢNH, RESIZE RIÊNG CHO 2 BÃI ĐỖ & TRÍCH XUẤT VẬT CẢN
# ==========================================
def load_map_from_image(image_path, logical_size=None, create_surface=True):
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Lỗi: Không tìm thấy file {image_path}")
        return [], [], None, 0.0, 0.0, False

    base_name = os.path.basename(image_path).lower()
    stem_name = os.path.splitext(base_name)[0]
    is_parking = "parking" in base_name

    # Áp dụng resize & ngưỡng lọc riêng cho các ảnh bãi đỗ xe
    if is_parking:
        profile = PARKING_IMAGE_PROFILES.get(stem_name, DEFAULT_PARKING_PROFILE)
        target_max_px = profile["resize_max_px"]
        if logical_size is None:
            logical_size = profile["logical_size"]
        thresh_val = profile["threshold"]

        h0, w0 = img.shape[:2]
        if max(w0, h0) != target_max_px:
            ratio = target_max_px / max(w0, h0)
            new_w = int(round(w0 * ratio))
            new_h = int(round(h0 * ratio))
            interp = cv2.INTER_AREA if ratio < 1.0 else cv2.INTER_LINEAR
            img = cv2.resize(img, (new_w, new_h), interpolation=interp)
    else:
        if logical_size is None:
            logical_size = REAL_MAP_LOGICAL_SIZE
        thresh_val = 200

    orig_h, orig_w = img.shape[:2]
    pixel_to_logic = logical_size / max(orig_w, orig_h)
    logic_w = orig_w * pixel_to_logic
    logic_h = orig_h * pixel_to_logic

    # Lọc vùng trắng đi được, dùng RETR_CCOMP để tách viền tường bao và các đảo đỗ xe giữa bãi
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask_white = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)

    # [PATCH 1] Thu hẹp vùng trắng 1px (tương đương làm dày vạch đen 2px) để vạch kẻ không bị đứt mỏng
    if is_parking:
        kernel = np.ones((3, 3), np.uint8)
        mask_white = cv2.erode(mask_white, kernel, iterations=1)

    contours, hierarchy = cv2.findContours(mask_white, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        print(f"❌ Lỗi: Không tìm thấy vùng đi được trong {image_path}")
        return [], [], None, 0.0, 0.0, is_parking

    top_level = [
        (i, cv2.contourArea(contours[i]))
        for i in range(len(contours))
        if hierarchy[0][i][3] == -1
    ]
    top_level.sort(key=lambda item: -item[1])
    main_idx = top_level[0][0]

    eps_main = 0.0005 * cv2.arcLength(contours[main_idx], True)
    approx_main = cv2.approxPolyDP(contours[main_idx], eps_main, True)
    outer_poly = [
        (float(pt[0][0]) * pixel_to_logic, logic_h - float(pt[0][1]) * pixel_to_logic)
        for pt in approx_main
    ]

    min_hole_area = 60 if is_parking else 100
    real_holes = []
    for i in range(len(contours)):
        if hierarchy[0][i][3] == main_idx and cv2.contourArea(contours[i]) > min_hole_area:
            eps = 0.001 * cv2.arcLength(contours[i], True)
            approx = cv2.approxPolyDP(contours[i], eps, True)
            hole = [
                (float(pt[0][0]) * pixel_to_logic, logic_h - float(pt[0][1]) * pixel_to_logic)
                for pt in approx
            ]
            if len(hole) >= 3:
                real_holes.append(hole)

    bg_surface = None
    if create_surface:
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        bg_surface = pygame.surfarray.make_surface(np.transpose(img_rgb, (1, 0, 2)))

    print(
        f"✅ Nạp [{os.path.basename(image_path)}] ({'Bãi đỗ xe' if is_parking else 'Map thực tế'}) | "
        f"Ảnh xử lý: {orig_w}x{orig_h}px -> {logic_w:.1f}x{logic_h:.1f}m | "
        f"Viền bao: {len(outer_poly)} đỉnh | Đảo vật cản: {len(real_holes)}"
    )
    return outer_poly, real_holes, bg_surface, logic_w, logic_h, is_parking


def get_planner_node_count(planner_obj):
    if planner_obj is None:
        return 0
    total = 0
    if hasattr(planner_obj, "node_list"):
        total += len(planner_obj.node_list)
    if hasattr(planner_obj, "node_list_start"):
        total += len(planner_obj.node_list_start)
    if hasattr(planner_obj, "node_list_goal"):
        total += len(planner_obj.node_list_goal)
    return total


def build_image_planner(algo_mode, start_state, target_goal, outer_poly, planner_holes_geom, bounds, is_parking_map):
    target_xy = (target_goal[0], target_goal[1])
    has_custom_yaw = len(target_goal) >= 3 and target_goal[2] is not None

    waypoints = None
    # CHỈ chạy A* xương sống cho MCPP_Original
    if algo_mode == "MCPP_Original":
        grid_res = 1.2 if is_parking_map else 2.0

        # [PATCH 2] Tính clearance tới cả các cạnh của outer_poly (tường bao & vạch ô đỗ ven tường)
        def get_clearance_for_astar(pt):
            min_d = 999.0
            if outer_poly:
                if not point_in_polygon(pt, outer_poly):
                    return 0.0
                n_o = len(outer_poly)
                for i in range(n_o):
                    ax, ay = outer_poly[i]
                    bx, by = outer_poly[(i + 1) % n_o]
                    d = point_to_segment_dist(pt[0], pt[1], ax, ay, bx, by)
                    if d < min_d:
                        min_d = d
            for h in planner_holes_geom:
                if point_in_polygon(pt, h):
                    return 0.0
                n_h = len(h)
                for i in range(n_h):
                    ax, ay = h[i]
                    bx, by = h[(i + 1) % n_h]
                    d = point_to_segment_dist(pt[0], pt[1], ax, ay, bx, by)
                    if d < min_d:
                        min_d = d
            return min_d

        waypoints = get_topological_path(
            start_state[:2], target_xy, bounds, get_clearance_for_astar, grid_res=grid_res
        )

    if has_custom_yaw:
        goal_yaw = target_goal[2]
    elif waypoints and len(waypoints) >= 2:
        goal_yaw = math.atan2(waypoints[-1][1] - waypoints[-2][1], waypoints[-1][0] - waypoints[-2][0])
    else:
        goal_yaw = math.atan2(target_xy[1] - start_state[1], target_xy[0] - start_state[0])

    if algo_mode == "MCPP_Original":
        return KinematicMCPP(
            start_state, np.array(target_xy), goal_yaw, outer_poly, planner_holes_geom, bounds, waypoints, None
        )
    if algo_mode == "RRT_Original":
        return KinematicRRT(
            start_state, np.array(target_xy), goal_yaw, outer_poly, planner_holes_geom, bounds, None, waypoints=None
        )

    planner_map = {
        "RRT*": RRTStar,
        "BI-RRT*": BiRRTStar,
        "APF-RRT*": APFRRTStar,
        "BI-APF-RRT*": BiAPFRRTStar,
        "MS-BI-RRT*": MSBiRRTStar,
    }
    return planner_map[algo_mode](
        start_state, target_xy, goal_yaw, outer_poly, planner_holes_geom, bounds
    )


# ==========================================
# CHƯƠNG TRÌNH CHÍNH (TẠO KỊCH BẢN & TEST TRỰC QUAN)
# ==========================================
def main():
    pygame.init()
    os.makedirs("Results", exist_ok=True)
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("Parking Lot & Real Map Testbed")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Consolas", 14)

    map_images = sorted(glob.glob("*.jpg") + glob.glob("*.png"))

    current_map_idx = 0
    algo_idx = 0
    algo_mode = ALGO_MODES[algo_idx]

    outer_poly = []
    real_holes = []
    known_hole_indices = set()
    planner_holes_geom = []
    current_state = (0.0, 0.0, 0.0)
    planner = None

    planned_path = []
    flat_planned_path = []
    path_index = 0
    path_history = []
    dyn_obstacles = []

    bg_surface = None
    scaled_bg = None
    logic_w = 0.0
    logic_h = 0.0
    is_parking_map = False
    sensor_radius = 15.0
    enable_dynamic_obs = False

    multi_goals = []
    ordered_goals = []
    current_stage_idx = 0
    stage_yaw_errors = []

    sim_report = None
    drag_start_world = None
    stage_t0 = time.time()

    click_step = 0
    is_planning = False
    is_crashed = False
    is_finished_all = False
    is_stuck_warning = False
    scale = 1.0
    offset_x, offset_y = 40.0, 40.0
    top_left_x, top_left_y = 40, 40

    def get_current_map_key():
        return os.path.basename(map_images[current_map_idx]) if map_images else "Dummy_Map"

    def to_scr(pos):
        return int(pos[0] * scale + offset_x), int(WINDOW_SIZE - (pos[1] * scale + offset_y))

    def from_scr(sx, sy):
        return (sx - offset_x) / scale, (WINDOW_SIZE - sy - offset_y) / scale

    def draw_car(state, color=CAR_COLOR):
        x, y, yaw = state
        scr_corners = [to_scr(p) for p in get_car_corners(x, y, yaw)]
        pygame.draw.polygon(screen, color, scr_corners)
        pygame.draw.polygon(screen, BLACK, scr_corners, 1)
        fx = x + CAR_L * math.cos(yaw)
        fy = y + CAR_L * math.sin(yaw)
        pygame.draw.line(screen, BLACK, to_scr((x, y)), to_scr((fx, fy)), 2)

    def spawn_dynamic_obstacle(robot_state=None):
        if not is_parking_map and logic_w >= 480.0:
            zone_min_x, zone_max_x = 41.0, 479.0
            zone_min_y, zone_max_y = 25.0, 51.0
            obs_radius, obs_speed, safe_dist = 4.0, 5.0, 60.0
        else:
            zone_min_x, zone_max_x = logic_w * 0.1, logic_w * 0.9
            zone_min_y, zone_max_y = logic_h * 0.15, logic_h * 0.85
            obs_radius, obs_speed, safe_dist = 1.2, 2.0, 18.0

        for _ in range(120):
            if not is_parking_map and logic_w >= 480.0:
                if random.choice([True, False]):
                    sy = zone_min_y + 1.0
                    angle = random.uniform(math.pi / 2 - 0.2, math.pi / 2 + 0.2)
                else:
                    sy = zone_max_y - 1.0
                    angle = random.uniform(3 * math.pi / 2 - 0.2, 3 * math.pi / 2 + 0.2)
                sx = random.uniform(zone_min_x, zone_max_x)
            else:
                sx = random.uniform(zone_min_x, zone_max_x)
                sy = random.uniform(zone_min_y, zone_max_y)
                angle = random.uniform(0.0, 2.0 * math.pi)

            if outer_poly and not point_in_polygon((sx, sy), outer_poly):
                continue
            if any(point_in_polygon((sx, sy), h) for h in real_holes):
                continue
            if robot_state is not None and math.hypot(sx - robot_state[0], sy - robot_state[1]) < safe_dist:
                continue

            spd = random.uniform(obs_speed * 0.7, obs_speed * 1.2)
            return DynamicObstacle(sx, sy, obs_radius, math.cos(angle) * spd, math.sin(angle) * spd)
        return None

    def populate_dynamic_obstacles():
        dyn_obstacles.clear()
        if not enable_dynamic_obs or logic_w <= 0 or logic_h <= 0:
            return
        num_obs = 4 if is_parking_map else 15
        for _ in range(num_obs):
            obs = spawn_dynamic_obstacle(current_state if click_step >= 1 else None)
            if obs is not None:
                dyn_obstacles.append(obs)

    def scan_radar_at(rx, ry):
        found_new = False
        for i, h in enumerate(real_holes):
            if i in known_hole_indices:
                continue
            n_h = len(h)
            for j in range(n_h):
                ax, ay = h[j]
                bx, by = h[(j + 1) % n_h]
                if point_to_segment_dist(rx, ry, ax, ay, bx, by) <= sensor_radius:
                    known_hole_indices.add(i)
                    planner_holes_geom.append(h)
                    found_new = True
                    break
        return found_new

    def save_current_scenario():
        if click_step < 1 or not multi_goals:
            print("⚠️ Chưa có đủ Start và Goals để lưu kịch bản!")
            return
        map_key = get_current_map_key()
        data = load_parking_scenarios()
        data[map_key] = {
            "start": [round(current_state[0], 2), round(current_state[1], 2), round(current_state[2], 4)],
            "goals": [
                [round(g[0], 2), round(g[1], 2), round(g[2] if len(g) >= 3 and g[2] is not None else 0.0, 4)]
                for g in multi_goals
            ],
        }
        save_parking_scenarios(data)
        print(f"💾 Đã lưu kịch bản cho [{map_key}] vào {PARKING_SCENARIO_FILE}")

    def start_mission():
        nonlocal click_step, current_stage_idx, is_planning, planner, stage_t0, is_stuck_warning
        click_step = 2
        stage_yaw_errors.clear()
        scan_radar_at(current_state[0], current_state[1])
        if sim_report:
            sim_report.add_waypoint(current_state[0], current_state[1], current_state[2], direction=None)
        ordered_goals.clear()
        ordered_goals.extend(amugopia_sabo_ordering((current_state[0], current_state[1]), multi_goals))
        current_stage_idx = 0
        is_planning = True
        is_stuck_warning = False
        stage_t0 = time.time()
        bounds = [0.0, logic_w, 0.0, logic_h]
        planner = build_image_planner(
            algo_mode, current_state, ordered_goals[current_stage_idx], outer_poly, planner_holes_geom, bounds, is_parking_map
        )

    def reset_sim(new_map=False, auto_load_scenario=True):
        nonlocal outer_poly, real_holes, current_state, known_hole_indices, planner_holes_geom
        nonlocal planner, planned_path, flat_planned_path, path_index, is_planning, scale
        nonlocal path_history, click_step, is_crashed, multi_goals, ordered_goals
        nonlocal current_stage_idx, is_finished_all, bg_surface, logic_w, logic_h
        nonlocal sim_report, scaled_bg, top_left_x, top_left_y, offset_x, offset_y
        nonlocal is_parking_map, sensor_radius, enable_dynamic_obs, drag_start_world, is_stuck_warning

        sim_report = EnergyTracker()
        drag_start_world = None
        is_stuck_warning = False
        stage_yaw_errors.clear()

        use_dummy = True
        if map_images:
            image_path = map_images[current_map_idx]
            outer_poly, real_holes, bg_surface, logic_w, logic_h, is_parking_map = load_map_from_image(image_path)
            if outer_poly:
                use_dummy = False

        if use_dummy:
            outer_poly = [(0, 0), (WINDOW_SIZE, 0), (WINDOW_SIZE, WINDOW_SIZE), (0, WINDOW_SIZE)]
            real_holes = [[(300, 300), (500, 300), (500, 500), (300, 500)]]
            logic_w, logic_h = float(WINDOW_SIZE), float(WINDOW_SIZE)
            bg_surface = None
            is_parking_map = False

        # [PATCH 3] Giảm tầm nhìn Radar bãi đỗ xuống 15.0m (đường kính 30m) khớp tỷ lệ bản đồ 75-105m
        sensor_radius = 15.0 if is_parking_map else 50.0
        if new_map:
            enable_dynamic_obs = not is_parking_map

        scale_x = (WINDOW_SIZE - 80) / logic_w if logic_w > 0 else 1.0
        scale_y = (WINDOW_SIZE - 80) / logic_h if logic_h > 0 else 1.0
        scale = min(scale_x, scale_y)

        offset_x = (WINDOW_SIZE - (logic_w * scale)) / 2.0
        offset_y = (WINDOW_SIZE - (logic_h * scale)) / 2.0

        if bg_surface is not None:
            scaled_bg = pygame.transform.smoothscale(bg_surface, (int(logic_w * scale), int(logic_h * scale)))
            top_left_x, top_left_y = int(offset_x), int(offset_y)
        else:
            scaled_bg = None

        click_step = 0
        is_planning = False
        planner = None
        is_crashed = False
        is_finished_all = False
        current_state = (0.0, 0.0, 0.0)

        multi_goals.clear()
        ordered_goals.clear()
        current_stage_idx = 0
        known_hole_indices.clear()
        planner_holes_geom.clear()
        planned_path.clear()
        flat_planned_path.clear()
        path_history.clear()
        path_index = 0

        if new_map:
            populate_dynamic_obstacles()

        # Tự động nạp kịch bản đã lưu từ parking_scenarios.json (nếu có)
        if auto_load_scenario:
            scenarios = load_parking_scenarios()
            map_key = get_current_map_key()
            if map_key in scenarios:
                sc = scenarios[map_key]
                current_state = tuple(sc["start"])
                multi_goals.extend(tuple(g) for g in sc["goals"])
                click_step = 1
                print(f"📂 Đã nạp kịch bản [{map_key}] ({len(multi_goals)} điểm đỗ). Nhấn [ENTER] để chạy hoặc [C] để vẽ mới.")

    reset_sim(new_map=True)
    running = True

    while running:
        clock.tick(FPS)
        dt_frame = 1.0 / FPS
        bounds = [0.0, logic_w, 0.0, logic_h]
        safe_car_radius = math.hypot(CAR_L * 0.5 + 1.0, CAR_WIDTH * 0.5)

        is_stage_finished = False
        path_planning_failed = False
        dynamic_obstacle_incoming = False

        if click_step == 2 and not is_planning and not is_finished_all:
            if flat_planned_path and path_index >= len(flat_planned_path):
                current_target = ordered_goals[current_stage_idx]
                reach_tol = 12.0 if is_parking_map else 60.0
                if math.hypot(current_state[0] - current_target[0], current_state[1] - current_target[1]) < reach_tol:
                    is_stage_finished = True
                else:
                    path_planning_failed = True

        if click_step >= 1 and not is_stage_finished and not is_crashed:
            hit_now, _ = check_collision_with_index(
                current_state[0], current_state[1], current_state[2], outer_poly, real_holes, dyn_obstacles, t_lookahead=0.0
            )
            if hit_now:
                is_crashed = True
                print("💥 CRASH DETECTED!")

        time_is_flowing = (click_step == 2 and not is_planning and not is_crashed and not is_finished_all)
        if time_is_flowing and enable_dynamic_obs:
            for obs in dyn_obstacles[:]:
                old_vx, old_vy = obs.vx, obs.vy
                active_goal = ordered_goals[current_stage_idx][:2] if current_stage_idx < len(ordered_goals) else None
                obs.move(dt_frame, bounds, outer_poly, real_holes, current_state, safe_car_radius, active_goal, GOAL_RADIUS)

                if not is_parking_map and logic_w >= 480.0:
                    is_out = obs.y < 24.0 or obs.y > 52.0
                    is_bounced = (obs.vx * old_vx < 0) or (obs.vy * old_vy < 0)
                    if is_out or is_bounced:
                        dyn_obstacles.remove(obs)
                        new_obs = spawn_dynamic_obstacle(current_state)
                        if new_obs:
                            dyn_obstacles.append(new_obs)

        visible_dyn_obs = []
        new_obstacle_discovered = False
        if click_step >= 1 and not is_stage_finished and not is_crashed:
            rx, ry = current_state[0], current_state[1]
            for obs in dyn_obstacles:
                if math.hypot(obs.x - rx, obs.y - ry) <= (sensor_radius + obs.radius):
                    visible_dyn_obs.append(obs)
            new_obstacle_discovered = scan_radar_at(rx, ry)

        if new_obstacle_discovered and click_step >= 2 and not is_planning and not is_crashed and not is_finished_all:
            if flat_planned_path and path_index < len(flat_planned_path):
                path_is_blocked = any(
                    check_collision_with_index(pt[0], pt[1], pt[2], outer_poly, planner_holes_geom, None)[0]
                    for pt in flat_planned_path[path_index:]
                )
                if path_is_blocked:
                    if sim_report:
                        sim_report.add_obstacle()
                        sim_report.add_replan()
                    is_planning = True
                    planned_path.clear()
                    flat_planned_path.clear()
                    path_index = 0
                    stage_t0 = time.time()
                    planner = build_image_planner(
                        algo_mode, current_state, ordered_goals[current_stage_idx], outer_poly, planner_holes_geom, bounds, is_parking_map
                    )

        # --- SỰ KIỆN CHUỘT & BÀN PHÍM ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_n and map_images:
                    current_map_idx = (current_map_idx + 1) % len(map_images)
                    reset_sim(new_map=True)
                elif event.key == pygame.K_r:
                    reset_sim(new_map=False)
                elif event.key == pygame.K_s:
                    save_current_scenario()
                elif event.key == pygame.K_c:
                    map_key = get_current_map_key()
                    data = load_parking_scenarios()
                    if map_key in data:
                        del data[map_key]
                        save_parking_scenarios(data)
                        print(f"🗑️ Đã xóa kịch bản của [{map_key}].")
                    reset_sim(new_map=False, auto_load_scenario=False)
                elif event.key == pygame.K_d:
                    enable_dynamic_obs = not enable_dynamic_obs
                    populate_dynamic_obstacles()
                    print(f"🚶 Vật cản động: {'BẬT' if enable_dynamic_obs else 'TẮT'}")
                elif event.key == pygame.K_TAB:
                    algo_idx = (algo_idx + 1) % len(ALGO_MODES)
                    algo_mode = ALGO_MODES[algo_idx]
                    print(f"🔄 Chuyển thuật toán: {algo_mode}")
                    reset_sim(new_map=False)
                elif event.key == pygame.K_RETURN and click_step == 1 and multi_goals:
                    save_current_scenario()
                    start_mission()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if not is_crashed and click_step in (0, 1):
                    drag_start_world = from_scr(event.pos[0], event.pos[1])
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if not is_crashed and drag_start_world is not None:
                    release_world = from_scr(event.pos[0], event.pos[1])
                    dx = release_world[0] - drag_start_world[0]
                    dy = release_world[1] - drag_start_world[1]
                    chosen_yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 0.8 else 0.0
                    if click_step == 0:
                        current_state = (drag_start_world[0], drag_start_world[1], chosen_yaw)
                        click_step = 1
                    elif click_step == 1:
                        multi_goals.append((drag_start_world[0], drag_start_world[1], chosen_yaw))
                    drag_start_world = None

        # --- TÌM ĐƯỜNG & DI CHUYỂN ---
        if not is_crashed:
            if is_planning and click_step == 2:
                n_nodes = get_planner_node_count(planner)
                if getattr(planner, "exhausted", False) or n_nodes >= MAX_PLANNER_NODES:
                    is_stuck_warning = True
                else:
                    if isinstance(planner, KinematicRRT):
                        path_segments = None
                        for _ in range(25):
                            path_segments = planner.plan_step()
                            if path_segments:
                                break
                    elif isinstance(planner, KinematicMCPP):
                        path_segments = planner.plan_step(iterations=100)
                    else:
                        path_segments = planner.plan_step(iterations=30)

                    if path_segments:
                        planned_path.clear()
                        planned_path.extend(path_segments)
                        flat_planned_path.clear()
                        for seg in path_segments:
                            is_dubins = seg.get("is_dubins", False)
                            direction = seg.get("direction", 1)
                            for p in seg["points"]:
                                flat_planned_path.append((p[0], p[1], p[2], direction, is_dubins))
                        is_planning = False
                        path_index = 0
                        print(
                            f"✅ [{algo_mode}] Tìm xong chặng {current_stage_idx + 1} "
                            f"sau {time.time() - stage_t0:.2f}s ({get_planner_node_count(planner)} nodes)"
                        )

            elif not is_planning and flat_planned_path and path_index < len(flat_planned_path) and click_step == 2:
                if visible_dyn_obs:
                    look_limit = min(path_index + LOOKAHEAD_STEPS * 2, len(flat_planned_path))
                    for i in range(path_index, look_limit):
                        fs = flat_planned_path[i]
                        collided, hit_idx = check_collision_with_index(
                            fs[0], fs[1], fs[2], outer_poly, real_holes, visible_dyn_obs, t_lookahead=1.5
                        )
                        if collided and hit_idx == -3:
                            dynamic_obstacle_incoming = True
                            break

                if not dynamic_obstacle_incoming:
                    fs = flat_planned_path[path_index]
                    current_state = (fs[0], fs[1], fs[2])
                    if sim_report:
                        sim_report.add_waypoint(fs[0], fs[1], fs[2], direction=fs[3])
                    path_history.append((current_state[0], current_state[1]))
                    path_index += 1

        if is_stage_finished and not is_finished_all:
            goal_yaw = ordered_goals[current_stage_idx][2]
            yaw_err = math.degrees(abs(normalize_angle(current_state[2] - goal_yaw)))
            stage_yaw_errors.append(yaw_err)
            print(f"🅿️ Xong chặng {current_stage_idx + 1} | Sai số góc đỗ: {yaw_err:.1f}°")

            if current_stage_idx < len(ordered_goals) - 1:
                current_stage_idx += 1
                current_state = (flat_planned_path[-1][0], flat_planned_path[-1][1], flat_planned_path[-1][2])
                stage_t0 = time.time()
                planner = build_image_planner(
                    algo_mode, current_state, ordered_goals[current_stage_idx], outer_poly, planner_holes_geom, bounds, is_parking_map
                )
                planned_path.clear()
                flat_planned_path.clear()
                path_index = 0
                is_planning = True
            else:
                is_finished_all = True
                if sim_report:
                    map_name = get_current_map_key()
                    safe_algo = algo_mode.replace("*", "Star")
                    sim_report.export_report(f"Results/Report_{safe_algo}_{map_name}.txt")
                    sim_report.export_csv(
                        map_name=f"{safe_algo}_{map_name}",
                        filename="Results/Bao_Cao_Nang_Luong_ImageMap.csv",
                    )

        elif path_planning_failed and not is_crashed:
            rev_dist = VELOCITY_MAX * dt_frame * 3.5
            nx = current_state[0] - rev_dist * math.cos(current_state[2])
            ny = current_state[1] - rev_dist * math.sin(current_state[2])
            if not check_collision_with_index(nx, ny, current_state[2], outer_poly, real_holes, None)[0]:
                current_state = (nx, ny, current_state[2])
                if sim_report:
                    sim_report.add_waypoint(nx, ny, current_state[2], direction=-1)
            is_planning = True
            planned_path.clear()
            flat_planned_path.clear()
            path_index = 0
            stage_t0 = time.time()
            planner = build_image_planner(
                algo_mode, current_state, ordered_goals[current_stage_idx], outer_poly, planner_holes_geom, bounds, is_parking_map
            )

        # --- VẼ GIAO DIỆN ---
        if is_crashed:
            ui_status, ui_color = "CRASHED! PRESS [R] TO RESTART", BLACK
        elif is_stuck_warning:
            ui_status, ui_color = f"STUCK ({get_planner_node_count(planner)} nodes) - [R] Reset / [TAB] Algo", RED
        elif click_step == 0:
            ui_status, ui_color = "CLICK & DRAG START POS + HEADING", BLUE
        elif click_step == 1:
            ui_status, ui_color = "DRAG PARKING GOALS -> [ENTER] Run | [S] Save | [C] Clear", BLUE
        elif is_finished_all:
            avg_err = sum(stage_yaw_errors) / len(stage_yaw_errors) if stage_yaw_errors else 0.0
            ui_status, ui_color = f"COMPLETE! Avg Parking Angle Error: {avg_err:.1f} deg", GREEN
        elif path_planning_failed:
            ui_status, ui_color = "PLAN FAILED! REVERSING...", (255, 140, 0)
        elif is_planning:
            ui_status = f"PLANNING STAGE {current_stage_idx + 1}/{len(ordered_goals)} ({get_planner_node_count(planner)} nodes)..."
            ui_color = RED
        elif dynamic_obstacle_incoming:
            ui_status, ui_color = "BRAKING FOR DYNAMIC OBSTACLE...", (255, 140, 0)
        else:
            ui_status, ui_color = f"MOVING TO GOAL {current_stage_idx + 1}", GREEN

        screen.fill(WHITE)
        if scaled_bg is not None:
            screen.blit(scaled_bg, (top_left_x, top_left_y))
        elif outer_poly:
            pygame.draw.polygon(screen, BLACK, [to_scr(p) for p in outer_poly], 2)

        for i, h in enumerate(real_holes):
            if i in known_hole_indices:
                pygame.draw.polygon(screen, RED, [to_scr(p) for p in h], 2)

        if click_step >= 1 and not is_finished_all and not is_crashed:
            pygame.draw.circle(screen, (180, 220, 255), to_scr(current_state[:2]), int(sensor_radius * scale), 1)

        for obs in dyn_obstacles:
            if click_step >= 1 and obs in visible_dyn_obs:
                pygame.draw.circle(screen, (255, 140, 0), to_scr((obs.x, obs.y)), max(3, int(obs.radius * scale)))
                fut_x, fut_y = obs.x + obs.vx * 1.5, obs.y + obs.vy * 1.5
                pygame.draw.line(screen, (255, 190, 90), to_scr((obs.x, obs.y)), to_scr((fut_x, fut_y)), 2)
            else:
                pygame.draw.circle(screen, (190, 190, 190), to_scr((obs.x, obs.y)), max(3, int(obs.radius * scale)))

        if algo_mode == "MCPP_Original" and click_step >= 2 and planner and getattr(planner, "waypoints", None):
            wp_scr = [to_scr(wp[:2]) for wp in planner.waypoints]
            if len(wp_scr) > 1:
                pygame.draw.lines(screen, (255, 165, 0), False, wp_scr, 2)

        if is_planning and click_step == 2 and not is_crashed and planner:
            trees_to_draw = []
            if hasattr(planner, "node_list"):
                trees_to_draw.append((planner.node_list, (190, 190, 255)))
            if hasattr(planner, "node_list_start"):
                trees_to_draw.append((planner.node_list_start, (160, 205, 255)))
            if hasattr(planner, "node_list_goal"):
                trees_to_draw.append((planner.node_list_goal, (255, 175, 205)))

            for tree, col in trees_to_draw:
                for node in tree[-500:]:
                    parent = getattr(node, "parent", None) or getattr(node, "parent_node", None)
                    if parent:
                        nx, ny = node.state[:2] if hasattr(node, "state") else (node.x, node.y)
                        px, py = parent.state[:2] if hasattr(parent, "state") else (parent.x, parent.y)
                        pygame.draw.line(screen, col, to_scr((px, py)), to_scr((nx, ny)), 1)

        if not is_planning and planned_path and click_step == 2:
            for seg in planned_path:
                pts = seg["points"]
                if len(pts) > 1:
                    pts_scr = [to_scr((p[0], p[1])) for p in pts]
                    col = DUBINS_COLOR if seg.get("is_dubins") else (REVERSE_COLOR if seg.get("direction") == -1 else GREEN)
                    w = 3 if seg.get("is_dubins") else 2
                    pygame.draw.lines(screen, col, False, pts_scr, w)

        if len(path_history) > 1:
            pygame.draw.lines(screen, BLACK, False, [to_scr(p) for p in path_history], 1)

        if drag_start_world is not None:
            mx_scr, my_scr = pygame.mouse.get_pos()
            pygame.draw.circle(screen, RED, to_scr(drag_start_world), 5)
            pygame.draw.line(screen, RED, to_scr(drag_start_world), (mx_scr, my_scr), 2)

        if click_step >= 1:
            arrow_len = 4.0 if is_parking_map else 12.0
            for i, goal in enumerate(multi_goals):
                g_scr = to_scr((goal[0], goal[1]))
                try:
                    is_visited = ordered_goals.index(goal) < current_stage_idx
                except ValueError:
                    is_visited = False

                color = (150, 150, 150) if is_visited else BLUE
                pygame.draw.circle(screen, color, g_scr, max(5, int(GOAL_RADIUS * scale * 0.55)))
                gx_end = goal[0] + arrow_len * math.cos(goal[2])
                gy_end = goal[1] + arrow_len * math.sin(goal[2])
                pygame.draw.line(screen, RED if not is_visited else (120, 120, 120), g_scr, to_scr((gx_end, gy_end)), 2)
                screen.blit(font.render(str(i + 1), True, WHITE), (g_scr[0] - 4, g_scr[1] - 7))

            draw_car(current_state, BLACK if is_crashed else CAR_COLOR)

        map_label = get_current_map_key()
        dyn_lbl = "ON" if enable_dynamic_obs else "OFF"
        hdr = f"Algo: {algo_mode} | Map: {map_label} | Dyn[D]: {dyn_lbl} | [TAB] Algo | [N] Map | [S] Save | [C] Clear"
        screen.blit(font.render(hdr, True, BLUE), (10, 8))
        screen.blit(font.render(f"Status: {ui_status}", True, ui_color), (10, 28))
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()