import glob
import json
import math
import os
import random
import sys
import time

import numpy as np
import pygame

from config import (
    BLACK,
    BLUE,
    CAR_COLOR,
    CAR_L,
    DATASET_DIR,
    DUBINS_COLOR,
    FPS,
    GHOST_GRAY,
    GOAL_RADIUS,
    GREEN,
    RED,
    REVERSE_COLOR,
    SENSOR_RADIUS,
    WHITE,
    WINDOW_SIZE,
)
from core_math import (
    get_car_corners,
    point_in_polygon,
    point_to_segment_dist,
)
from energy_tracker import EnergyTracker
from environment import check_collision_with_index, load_data
from hansa_star_planner import get_hansa_topological_path
from hepp_planner import HEPPPlanner
from planners import (
    KinematicMCPP,
    amugopia_sabo_ordering,
    get_topological_path,
)

# =====================================================================
# CẤU HÌNH MÔ PHỎNG ĐỒNG BỘ VỚI main.py (CHẠY ĐỦ 20 MAP AC12_*)
# =====================================================================
ALGO_MODES = [
    "HEPP_2026",
    "HANSA*-KMCPP",
    "MCPP_Original",
]

SCENARIO_FILE = "scenarios_ac300.json"
MAP_PATTERN = "AC12_*"          # Chạy đủ toàn bộ 20 map AC12_0000 .. AC12_0019 (không lọc riêng map 11)
TARGET_MAPS = None              # None = chạy đủ 20 map; hoặc điền ["AC12_0000", "AC12_0011"] để test lẻ

AUTO_NEXT_MAP = True            # True: tự chạy lần lượt hết 20 map
AUTO_NEXT_ALGO = False          # True: xong 20 map tự chuyển sang thuật toán kế tiếp
MAP_SWITCH_DELAY_MS = 1200      # Dừng 1.2s giữa các map để quan sát quỹ đạo cuối
FIXED_SEED = 1001               # Đồng bộ seed cố định (giống Run 1 của main.py)

# Ngưỡng chống treo đồng bộ với main.py
MAX_PLAN_TIME_PER_STAGE = 15.0
MAX_RUN_TIME = 90.0
MAX_PLANNER_NODES = 6000


# ==========================================
# HÀM ĐO ĐỘ AN TOÀN THỰC TẾ d_true(t) (ĐỒNG BỘ main.py)
# ==========================================
def poly_to_poly_dist(poly1, poly2):
    """Khoảng cách Euclid ngắn nhất giữa 2 đa giác không giao nhau."""
    min_d = float("inf")
    n1 = len(poly1)
    n2 = len(poly2)

    for px, py in poly1:
        for j in range(n2):
            ax, ay = poly2[j]
            bx, by = poly2[(j + 1) % n2]
            d = point_to_segment_dist(px, py, ax, ay, bx, by)
            if d < min_d:
                min_d = d

    for px, py in poly2:
        for i in range(n1):
            ax, ay = poly1[i]
            bx, by = poly1[(i + 1) % n1]
            d = point_to_segment_dist(px, py, ax, ay, bx, by)
            if d < min_d:
                min_d = d

    return min_d


def compute_true_clearance(x, y, yaw, outer_poly, real_holes):
    """Tính d_true(t) từ thân xe OBB tới toàn bộ vật cản thật và tường bao."""
    hit_now, _ = check_collision_with_index(
        x, y, yaw, outer_poly, real_holes, None, t_lookahead=0.0
    )
    if hit_now:
        return 0.0

    car_corners = get_car_corners(x, y, yaw)
    min_dist = float("inf")

    for h in real_holes:
        d = poly_to_poly_dist(car_corners, h)
        if d < min_dist:
            min_dist = d

    if outer_poly:
        d_wall = poly_to_poly_dist(car_corners, outer_poly)
        if d_wall < min_dist:
            min_dist = d_wall

    return min_dist if min_dist != float("inf") else 0.0


def get_planner_node_count(planner_obj):
    if planner_obj is None:
        return 0
    if hasattr(planner_obj, "node_list"):
        return len(planner_obj.node_list)
    return 0


def load_scenarios():
    if os.path.exists(SCENARIO_FILE):
        try:
            with open(SCENARIO_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


# ==========================================
# CHƯƠNG TRÌNH MÔ PHỎNG CHÍNH
# ==========================================
def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("Mo phong 2026: HEPP & HANSA*-KMCPP (20 Maps AC12_*)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Consolas", 14)

    all_map_folders = sorted(glob.glob(os.path.join(DATASET_DIR, MAP_PATTERN)))
    all_map_folders = [f for f in all_map_folders if os.path.isdir(f)]
    saved_scenarios = load_scenarios()

    map_folders = [
        f for f in all_map_folders
        if (not saved_scenarios or os.path.basename(f) in saved_scenarios)
        and (TARGET_MAPS is None or os.path.basename(f) in TARGET_MAPS)
    ]

    if not map_folders:
        map_folders = all_map_folders

    if not map_folders:
        print(f"Canh bao: Khong tim thay thu muc '{MAP_PATTERN}' trong '{DATASET_DIR}'.")
    else:
        print(
            f"San sang chay {len(map_folders)} map ({MAP_PATTERN}): "
            f"{os.path.basename(map_folders[0])} -> {os.path.basename(map_folders[-1])}"
        )

    algo_idx = 0
    map_idx = 0
    algo_mode = ALGO_MODES[algo_idx]
    auto_next = AUTO_NEXT_MAP
    paused = False
    all_maps_completed = False
    algo_summary_stats = []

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
    d_true_history = []

    multi_goals = []
    ordered_goals = []
    current_stage_idx = 0

    sim_report = None
    drag_start_world = None

    click_step = 0
    is_planning = False
    is_crashed = False
    is_finished_all = False
    is_timeout = False
    timeout_reason = ""
    scale = 1.0

    run_start_wall_time = time.time()
    stage_plan_start_time = time.time()

    # Đồng bộ 100% phép chiếu tọa độ với main.py
    def to_scr(pos):
        return int(pos[0] * scale) + 40, int(WINDOW_SIZE - (pos[1] * scale) - 40)

    def from_scr(sx, sy):
        return (sx - 40) / scale, (WINDOW_SIZE - sy - 40) / scale

    def draw_car(state, color=CAR_COLOR):
        x, y, yaw = state
        scr_corners = [to_scr(p) for p in get_car_corners(x, y, yaw)]
        pygame.draw.polygon(screen, color, scr_corners)
        pygame.draw.polygon(screen, BLACK, scr_corners, 1)
        fx = x + CAR_L * math.cos(yaw)
        fy = y + CAR_L * math.sin(yaw)
        pygame.draw.line(screen, BLACK, to_scr((x, y)), to_scr((fx, fy)), 2)

    def get_current_map_key():
        return os.path.basename(map_folders[map_idx]) if map_folders else "Dummy_Map"

    # Đồng bộ 100% get_map_bounds() với main.py
    def get_map_bounds():
        if not outer_poly:
            return [0.0, 100.0, 0.0, 100.0]
        mx = max(max(p[0] for p in outer_poly), max(p[1] for p in outer_poly))
        return [0.0, mx, 0.0, mx]

    def scan_radar_at(rx, ry):
        found_new = False
        for i, h in enumerate(real_holes):
            if i in known_hole_indices:
                continue
            n_h = len(h)
            for j in range(n_h):
                ax, ay = h[j]
                bx, by = h[(j + 1) % n_h]
                if point_to_segment_dist(rx, ry, ax, ay, bx, by) <= SENSOR_RADIUS:
                    known_hole_indices.add(i)
                    planner_holes_geom.append(h)
                    found_new = True
                    break
        return found_new

    def plan_next_stage(start_state, target_goal):
        nonlocal stage_plan_start_time
        stage_plan_start_time = time.time()

        bounds = get_map_bounds()
        target_xy = (target_goal[0], target_goal[1])
        has_custom_yaw = len(target_goal) >= 3 and target_goal[2] is not None

        # Đồng bộ grid_res = 2.0 với main.py để so sánh công bằng trên cùng độ phân giải lưới
        grid_res = 2.0

        if algo_mode == "HEPP_2026":
            goal_yaw = (
                target_goal[2]
                if has_custom_yaw
                else math.atan2(target_xy[1] - start_state[1], target_xy[0] - start_state[0])
            )
            return HEPPPlanner(
                start_state, target_xy, goal_yaw, outer_poly, planner_holes_geom, bounds, None, grid_res=grid_res
            )

        if algo_mode == "HANSA*-KMCPP":
            waypoints = get_hansa_topological_path(
                start_state[:2], target_xy, bounds, outer_poly, planner_holes_geom, grid_res=grid_res
            )
        else:
            def get_clearance_for_astar(pt):
                if outer_poly and not point_in_polygon(pt, outer_poly):
                    return 0.0
                min_d = 999.0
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
            goal_yaw = math.atan2(
                waypoints[-1][1] - waypoints[-2][1], waypoints[-1][0] - waypoints[-2][0]
            )
        else:
            goal_yaw = math.atan2(target_xy[1] - start_state[1], target_xy[0] - start_state[0])

        return KinematicMCPP(
            start_state, np.array(target_xy), goal_yaw, outer_poly, planner_holes_geom, bounds, waypoints, None
        )

    def reset_sim(load_saved=True):
        nonlocal outer_poly, real_holes, current_state, planner, scale
        nonlocal path_index, current_stage_idx, click_step, drag_start_world
        nonlocal sim_report, is_planning, is_crashed, is_finished_all, is_timeout, timeout_reason
        nonlocal paused, all_maps_completed, run_start_wall_time, stage_plan_start_time

        random.seed(FIXED_SEED)
        np.random.seed(FIXED_SEED)

        paused = False
        all_maps_completed = False
        is_timeout = False
        timeout_reason = ""
        sim_report = EnergyTracker()
        drag_start_world = None
        run_start_wall_time = time.time()
        stage_plan_start_time = time.time()

        d_true_history.clear()
        known_hole_indices.clear()
        planner_holes_geom.clear()
        planned_path.clear()
        flat_planned_path.clear()
        path_history.clear()
        multi_goals.clear()
        ordered_goals.clear()
        path_index = 0
        current_stage_idx = 0
        click_step = 0
        is_planning = False
        is_crashed = False
        is_finished_all = False
        planner = None

        use_dummy = True
        if map_folders:
            outer_poly, real_holes = load_data(map_folders[map_idx])
            if outer_poly:
                use_dummy = False

        if use_dummy:
            print(f"Canh bao: Khong doc duoc map {get_current_map_key()}, dung dummy map.")
            outer_poly = [(0, 0), (100, 0), (100, 100), (0, 100)]
            real_holes = [[(40, 40), (60, 40), (60, 60), (40, 60)]]

        bounds = get_map_bounds()
        scale = (WINDOW_SIZE - 80) / bounds[1]

        if load_saved:
            scenarios = load_scenarios()
            map_key = get_current_map_key()
            if map_key in scenarios:
                sc = scenarios[map_key]
                current_state = tuple(sc["start"])
                multi_goals.extend(tuple(g) for g in sc["goals"])

                scan_radar_at(current_state[0], current_state[1])
                sim_report.add_waypoint(current_state[0], current_state[1], current_state[2], direction=None)
                d_true_history.append(
                    compute_true_clearance(
                        current_state[0], current_state[1], current_state[2], outer_poly, real_holes
                    )
                )

                ordered_goals.extend(amugopia_sabo_ordering((current_state[0], current_state[1]), multi_goals))
                current_stage_idx = 0
                click_step = 2
                is_planning = True
                planner = plan_next_stage(current_state, ordered_goals[0])

    def print_algo_summary():
        if not algo_summary_stats:
            return
        total = len(algo_summary_stats)
        n_safe = sum(1 for r in algo_summary_stats if r["safe"])
        print("=" * 75)
        print(
            f"TONG KET {algo_mode}: Hoan thanh an toan {n_safe}/{total} map "
            f"({n_safe / total * 100.0:.1f}%)"
        )
        if n_safe > 0:
            safe_rows = [r for r in algo_summary_stats if r["safe"]]
            print(
                f"  TB tren cac map an toan -> "
                f"t={sum(r['t'] for r in safe_rows) / n_safe:.2f}s | "
                f"L={sum(r['dist'] for r in safe_rows) / n_safe:.1f}px | "
                f"E={sum(r['energy'] for r in safe_rows) / n_safe:.1f}EU | "
                f"d_min={sum(r['d_min'] for r in safe_rows) / n_safe:.2f}"
            )
        print("=" * 75)

    def advance_next_map(status_label):
        nonlocal map_idx, algo_idx, algo_mode, all_maps_completed
        elapsed = time.time() - run_start_wall_time
        d_min = min(d_true_history) if d_true_history else 0.0
        d_avg = (sum(d_true_history) / len(d_true_history)) if d_true_history else 0.0
        is_safe = (status_label == "SUCCESS" and not is_crashed and d_min > 1e-6)

        algo_summary_stats.append({
            "map": get_current_map_key(),
            "status": status_label,
            "safe": is_safe,
            "t": elapsed,
            "dist": sim_report.total_distance,
            "energy": sim_report.get_total_energy(),
            "d_min": d_min,
            "d_avg": d_avg,
        })

        print(
            f"[{algo_mode:13s} | {get_current_map_key()} ({map_idx + 1:2d}/{len(map_folders)})] "
            f"{status_label:15s} | Safe={int(is_safe)} | t={elapsed:5.1f}s | "
            f"L={sim_report.total_distance:6.1f}px | E={sim_report.get_total_energy():6.1f}EU | "
            f"d_min={d_min:4.2f} | d_avg={d_avg:4.2f} | Replans={sim_report.replan_count}"
        )

        pygame.time.delay(MAP_SWITCH_DELAY_MS)
        if map_idx < len(map_folders) - 1:
            map_idx += 1
            reset_sim(load_saved=True)
        else:
            print_algo_summary()
            if AUTO_NEXT_ALGO and algo_idx < len(ALGO_MODES) - 1:
                algo_idx += 1
                algo_mode = ALGO_MODES[algo_idx]
                map_idx = 0
                algo_summary_stats.clear()
                print(f"\n>>> CHUYEN SANG THUAT TOAN: {algo_mode}")
                reset_sim(load_saved=True)
            else:
                all_maps_completed = True
                print(f"Da chay du {len(map_folders)} map voi {algo_mode}. Nhan [TAB] de doi thuat toan.")

    reset_sim(load_saved=True)
    running = True

    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_TAB:
                    algo_idx = (algo_idx + 1) % len(ALGO_MODES)
                    algo_mode = ALGO_MODES[algo_idx]
                    map_idx = 0
                    algo_summary_stats.clear()
                    print(f"\n>>> Chuyen thuat toan: {algo_mode}")
                    reset_sim(load_saved=True)
                elif event.key == pygame.K_n and map_folders:
                    map_idx = (map_idx + 1) % len(map_folders)
                    reset_sim(load_saved=True)
                elif event.key == pygame.K_p and map_folders:
                    map_idx = (map_idx - 1) % len(map_folders)
                    reset_sim(load_saved=True)
                elif event.key == pygame.K_r:
                    reset_sim(load_saved=True)
                elif event.key == pygame.K_c:
                    reset_sim(load_saved=False)
                elif event.key == pygame.K_a:
                    auto_next = not auto_next
                    print(f"AUTO_NEXT_MAP = {auto_next}")
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_RETURN and click_step == 1 and multi_goals:
                    click_step = 2
                    scan_radar_at(current_state[0], current_state[1])
                    sim_report.add_waypoint(current_state[0], current_state[1], current_state[2], direction=None)
                    d_true_history.append(
                        compute_true_clearance(
                            current_state[0], current_state[1], current_state[2], outer_poly, real_holes
                        )
                    )
                    ordered_goals.clear()
                    ordered_goals.extend(amugopia_sabo_ordering((current_state[0], current_state[1]), multi_goals))
                    current_stage_idx = 0
                    is_planning = True
                    planner = plan_next_stage(current_state, ordered_goals[0])
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if not is_crashed and click_step in (0, 1):
                    drag_start_world = from_scr(event.pos[0], event.pos[1])
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                if not is_crashed and drag_start_world is not None:
                    release_world = from_scr(event.pos[0], event.pos[1])
                    dx = release_world[0] - drag_start_world[0]
                    dy = release_world[1] - drag_start_world[1]
                    chosen_yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 1.5 else 0.0
                    if click_step == 0:
                        current_state = (drag_start_world[0], drag_start_world[1], chosen_yaw)
                        click_step = 1
                    elif click_step == 1:
                        multi_goals.append((drag_start_world[0], drag_start_world[1], chosen_yaw))
                    drag_start_world = None

        # --- CẬP NHẬT MÔ PHỎNG (ĐỒNG BỘ LOGIC main.py) ---
        if not paused and click_step == 2 and not is_crashed and not is_finished_all and not is_timeout:
            now_t = time.time()
            if is_planning and getattr(planner, "exhausted", False):
                is_timeout = True
                timeout_reason = "HANG_EXHAUSTED"
            elif (is_planning and (now_t - stage_plan_start_time) > MAX_PLAN_TIME_PER_STAGE) or (
                (now_t - run_start_wall_time) > MAX_RUN_TIME
            ):
                is_timeout = True
                timeout_reason = "TIMEOUT"
            elif is_planning and get_planner_node_count(planner) >= MAX_PLANNER_NODES:
                is_timeout = True
                timeout_reason = "HANG_NODE_LIMIT"

        if not paused and click_step == 2 and not is_crashed and not is_finished_all and not is_timeout:
            # 1. Kiểm tra va chạm thực tế
            hit_now, _ = check_collision_with_index(
                current_state[0], current_state[1], current_state[2], outer_poly, real_holes, None, t_lookahead=0.0
            )
            if hit_now:
                is_crashed = True
                d_true_history.append(0.0)
            else:
                # 2. Quét Radar & Re-plan nếu đường hiện tại bị chặn bởi vật cản ẩn mới
                new_obs_found = scan_radar_at(current_state[0], current_state[1])
                if new_obs_found and not is_planning and flat_planned_path and path_index < len(flat_planned_path):
                    path_is_blocked = False
                    for i in range(path_index, len(flat_planned_path)):
                        pt = flat_planned_path[i]
                        yaw = pt[2] if len(pt) > 2 else current_state[2]
                        hit, _ = check_collision_with_index(pt[0], pt[1], yaw, outer_poly, planner_holes_geom, None)
                        if hit:
                            path_is_blocked = True
                            break
                    if path_is_blocked:
                        sim_report.add_obstacle()
                        sim_report.add_replan()
                        is_planning = True
                        planned_path.clear()
                        flat_planned_path.clear()
                        path_index = 0
                        planner = plan_next_stage(current_state, ordered_goals[current_stage_idx])

                # 3. Lập kế hoạch hoặc di chuyển từng bước
                if is_planning and planner is not None:
                    iters = 15 if algo_mode == "HEPP_2026" else 100
                    path_segments = planner.plan_step(iterations=iters)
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
                elif not is_planning and flat_planned_path and path_index < len(flat_planned_path):
                    fs = flat_planned_path[path_index]
                    current_state = (fs[0], fs[1], fs[2])
                    sim_report.add_waypoint(fs[0], fs[1], fs[2], direction=fs[3])
                    path_history.append((current_state[0], current_state[1]))
                    d_true_history.append(
                        compute_true_clearance(
                            current_state[0], current_state[1], current_state[2], outer_poly, real_holes
                        )
                    )
                    path_index += 1
                elif not is_planning and flat_planned_path and path_index >= len(flat_planned_path):
                    if current_stage_idx < len(ordered_goals) - 1:
                        current_stage_idx += 1
                        current_state = (
                            flat_planned_path[-1][0],
                            flat_planned_path[-1][1],
                            flat_planned_path[-1][2],
                        )
                        planned_path.clear()
                        flat_planned_path.clear()
                        path_index = 0
                        is_planning = True
                        planner = plan_next_stage(current_state, ordered_goals[current_stage_idx])
                    else:
                        is_finished_all = True

        # --- VẼ GIAO DIỆN (ĐỒNG BỘ main.py) ---
        screen.fill(WHITE)
        if outer_poly:
            pygame.draw.polygon(screen, (50, 50, 50), [to_scr(p) for p in outer_poly], 2)

        for i, h in enumerate(real_holes):
            col = RED if i in known_hole_indices else GHOST_GRAY
            pygame.draw.polygon(screen, col, [to_scr(p) for p in h])

        if click_step >= 1 and not is_finished_all and not is_crashed:
            pygame.draw.circle(screen, (200, 230, 255), to_scr(current_state[:2]), int(SENSOR_RADIUS * scale), 1)

        # Vẽ trục dẫn hướng toàn cục
        if click_step >= 2 and planner and getattr(planner, "waypoints", None) and len(planner.waypoints) > 1:
            wp_scr = [to_scr(wp[:2]) for wp in planner.waypoints]
            wp_col = (155, 70, 220) if algo_mode == "HEPP_2026" else (255, 165, 0)
            pygame.draw.lines(screen, wp_col, False, wp_scr, 2)
            if algo_mode == "HEPP_2026":
                for pt in wp_scr:
                    pygame.draw.circle(screen, (120, 30, 190), pt, 4)

        # Vẽ tiến trình tìm kiếm trực tiếp
        if is_planning and click_step == 2 and not is_crashed and planner:
            if algo_mode == "HEPP_2026" and len(planner.traj) > 1:
                pygame.draw.lines(screen, (0, 140, 255), False, [to_scr((p[0], p[1])) for p in planner.traj], 2)
            elif hasattr(planner, "node_list"):
                for node in planner.node_list[-500:]:
                    parent = getattr(node, "parent_node", None)
                    if parent:
                        pygame.draw.line(screen, (200, 200, 255), to_scr(parent.state[:2]), to_scr(node.state[:2]), 1)

        # Vẽ quỹ đạo chặng hiện tại
        if not is_planning and planned_path and click_step == 2:
            for seg in planned_path:
                points = seg["points"]
                if len(points) > 1:
                    pts_scr = [to_scr((p[0], p[1])) for p in points]
                    if seg.get("is_dubins", False):
                        col, w = DUBINS_COLOR, 4
                    elif seg.get("direction", 1) == -1:
                        col, w = REVERSE_COLOR, 2
                    else:
                        col, w = GREEN, 2
                    pygame.draw.lines(screen, col, False, pts_scr, w)

        if len(path_history) > 1:
            pygame.draw.lines(screen, BLACK, False, [to_scr(p) for p in path_history], 1)

        if drag_start_world is not None:
            mx_scr, my_scr = pygame.mouse.get_pos()
            pygame.draw.circle(screen, RED, to_scr(drag_start_world), 5)
            pygame.draw.line(screen, RED, to_scr(drag_start_world), (mx_scr, my_scr), 2)

        if click_step >= 1:
            for i, goal in enumerate(multi_goals):
                g_scr = to_scr((goal[0], goal[1]))
                try:
                    is_visited = ordered_goals.index(goal) < current_stage_idx
                except ValueError:
                    is_visited = False

                color = (150, 150, 150) if is_visited else BLUE
                pygame.draw.circle(screen, color, g_scr, int(GOAL_RADIUS * scale))

                if len(goal) >= 3 and goal[2] is not None:
                    gx_end = goal[0] + 6.0 * math.cos(goal[2])
                    gy_end = goal[1] + 6.0 * math.sin(goal[2])
                    pygame.draw.line(
                        screen, RED if not is_visited else (120, 120, 120), g_scr, to_scr((gx_end, gy_end)), 2
                    )

                text = font.render(str(i + 1), True, WHITE)
                screen.blit(text, (g_scr[0] - 4, g_scr[1] - 7))

            draw_car(current_state, BLACK if is_crashed else CAR_COLOR)

        d_cur_min = min(d_true_history) if d_true_history else 0.0
        if is_crashed:
            ui_status, ui_color = "CRASHED!", BLACK
        elif is_timeout:
            ui_status, ui_color = f"{timeout_reason}!", RED
        elif click_step == 0:
            ui_status, ui_color = "CLICK & DRAG START POS", BLUE
        elif click_step == 1:
            ui_status, ui_color = "CLICK & DRAG GOALS -> ENTER", BLUE
        elif all_maps_completed:
            ui_status, ui_color = f"DONE ALL {len(map_folders)} MAPS - [TAB] DOI ALGO", GREEN
        elif is_finished_all:
            ui_status, ui_color = "ALL MISSIONS COMPLETE", GREEN
        elif paused:
            ui_status, ui_color = "PAUSED (SPACE)", (200, 120, 0)
        elif is_planning:
            n_nodes = get_planner_node_count(planner)
            ui_status = f"PLANNING STAGE {current_stage_idx + 1}/{len(ordered_goals)} ({n_nodes} nodes)..."
            ui_color = RED
        else:
            ui_status, ui_color = f"MOVING TO GOAL {current_stage_idx + 1}/{len(ordered_goals)}", GREEN

        auto_tag = "ON" if auto_next else "OFF"
        header = (
            f"Algo {algo_idx + 1}/{len(ALGO_MODES)} ({algo_mode}) | "
            f"Map {map_idx + 1}/{max(1, len(map_folders))} ({get_current_map_key()}) | "
            f"AutoNext: {auto_tag}"
        )
        screen.blit(font.render(header, True, BLUE), (10, 8))
        screen.blit(font.render(f"Status: {ui_status} | d_min_true: {d_cur_min:.2f}m", True, ui_color), (10, 26))
        screen.blit(
            font.render(
                "[TAB] Algo | [N/P] Map | [A] AutoNext | [R] Reset | [C] Tu dat diem | [SPACE] Dung",
                True,
                (90, 90, 90),
            ),
            (10, WINDOW_SIZE - 22),
        )
        pygame.display.flip()

        # Tự động chuyển lần lượt qua đủ 20 map AC12_*
        if auto_next and not paused and not all_maps_completed and click_step == 2 and map_folders:
            if is_finished_all:
                advance_next_map("SUCCESS")
            elif is_crashed:
                advance_next_map("CRASH")
            elif is_timeout:
                advance_next_map(timeout_reason)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()