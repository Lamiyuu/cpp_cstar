import glob
import importlib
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
    point_to_segment_dist,
)
from energy_tracker import EnergyTracker
from environment import check_collision_with_index, load_data
from planners import amugopia_sabo_ordering

# Ưu tiên import bản v4 chuẩn sát paper; fallback nếu bạn đổi tên thành hepp_planner.py
try:
    HEPPPlanner = importlib.import_module("hepp_planner-v4").HEPPPlanner
except Exception:
    from hepp_planner import HEPPPlanner

# =====================================================================
# CẤU HÌNH MÔ PHỎNG RIÊNG CHO HEPP v4 (Chuẩn sát Hou et al., 2026)
# =====================================================================
SCENARIO_FILE = "scenarios_ac300.json"
MAP_PATTERN = "AC12_*"          # Chạy đủ 20 map AC12_0000 .. AC12_0019
TARGET_MAPS = None              # None = chạy đủ 20 map; hoặc ["AC12_0006", "AC12_0011"]

# === [REVERSE-MODE-MCPP START] ===
ALLOW_REVERSE = True            # True: bật đi lùi thoát kẹt kiểu MCPP | False: HEPP gốc (v >= 0)
                                # Nhấn phím [V] khi đang chạy để bật/tắt tức thì!
MAX_REV_STREAK = 4              # Số nhịp lùi thoát kẹt tối đa (đồng bộ KinematicMCPP)
# === [REVERSE-MODE-MCPP END] ===

USE_PURE_PAPER_EVAL = False     # True: dùng thuần Eq. (17) của paper | False: Eq. (17) + ổn định đa giác AC300
                                # Nhấn phím [E] khi đang chạy để chuyển đổi tức thì!
SAFETY_MARGIN = 0.25            # Biên an toàn 0.25m đúng theo Sec. 4.3 của paper

AUTO_NEXT_MAP = True
MAP_SWITCH_DELAY_MS = 1200
FIXED_SEED = 1001
GRID_RES = 2.0

MAX_PLAN_TIME_PER_STAGE = 15.0
MAX_RUN_TIME = 90.0
MAX_PLANNER_NODES = 6000


def poly_to_poly_dist(poly1, poly2):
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


def load_scenarios():
    if os.path.exists(SCENARIO_FILE):
        try:
            with open(SCENARIO_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def main():
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("HEPP v4 (Hou et al., 2026) - Chuan Paper + Mode Di Lui MCPP")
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

    map_idx = 0
    auto_next = AUTO_NEXT_MAP
    # === [REVERSE-MODE-MCPP START] ===
    allow_reverse = ALLOW_REVERSE
    # === [REVERSE-MODE-MCPP END] ===
    use_pure_eval = USE_PURE_PAPER_EVAL
    paused = False
    all_maps_completed = False
    summary_stats = []

    if not map_folders:
        print(f"Canh bao: Khong tim thay thu muc '{MAP_PATTERN}' trong '{DATASET_DIR}'.")
    else:
        rev_label = "REV:ON (MCPP)" if allow_reverse else "REV:OFF (Original)"
        eval_label = "PureEq17" if use_pure_eval else "StabEq17"
        print(
            f"[HEPP_v4 | {rev_label} | {eval_label}] San sang chay {len(map_folders)} map ({MAP_PATTERN}): "
            f"{os.path.basename(map_folders[0])} -> {os.path.basename(map_folders[-1])}"
        )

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
        goal_yaw = (
            target_goal[2]
            if has_custom_yaw
            else math.atan2(target_xy[1] - start_state[1], target_xy[0] - start_state[0])
        )
        return HEPPPlanner(
            start_state,
            target_xy,
            goal_yaw,
            outer_poly,
            planner_holes_geom,
            bounds,
            None,
            grid_res=GRID_RES,
            safety_margin=SAFETY_MARGIN,
            use_pure_paper_eval=use_pure_eval,
            # === [REVERSE-MODE-MCPP START] ===
            allow_reverse=allow_reverse,
            max_rev_streak=MAX_REV_STREAK,
            # === [REVERSE-MODE-MCPP END] ===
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

    def print_summary():
        if not summary_stats:
            return
        total = len(summary_stats)
        n_safe = sum(1 for r in summary_stats if r["safe"])
        mode_tag = "REV:ON" if allow_reverse else "REV:OFF"
        eval_tag = "PureEq17" if use_pure_eval else "StabEq17"
        print("=" * 84)
        print(
            f"TONG KET HEPP_v4 [{mode_tag} | {eval_tag}]: "
            f"Hoan thanh an toan {n_safe}/{total} map ({n_safe / total * 100.0:.1f}%)"
        )
        if n_safe > 0:
            safe_rows = [r for r in summary_stats if r["safe"]]
            print(
                f"  TB tren cac map an toan -> "
                f"t={sum(r['t'] for r in safe_rows) / n_safe:.2f}s | "
                f"L={sum(r['dist'] for r in safe_rows) / n_safe:.1f}px | "
                f"E={sum(r['energy'] for r in safe_rows) / n_safe:.1f}EU | "
                f"d_min={sum(r['d_min'] for r in safe_rows) / n_safe:.2f} | "
                f"RevSw={sum(r['rev_sw'] for r in safe_rows) / n_safe:.1f}"
            )
        print("=" * 84)

    def advance_next_map(status_label):
        nonlocal map_idx, all_maps_completed
        elapsed = time.time() - run_start_wall_time
        d_min = min(d_true_history) if d_true_history else 0.0
        d_avg = (sum(d_true_history) / len(d_true_history)) if d_true_history else 0.0
        is_safe = (status_label == "SUCCESS" and not is_crashed and d_min > 1e-6)
        mode_tag = "REV:ON" if allow_reverse else "REV:OFF"

        summary_stats.append({
            "map": get_current_map_key(),
            "status": status_label,
            "safe": is_safe,
            "t": elapsed,
            "dist": sim_report.total_distance,
            "energy": sim_report.get_total_energy(),
            "d_min": d_min,
            "d_avg": d_avg,
            "rev_sw": sim_report.reverse_switches,
        })

        print(
            f"[HEPPv4 {mode_tag:7s} | {get_current_map_key()} ({map_idx + 1:2d}/{len(map_folders)})] "
            f"{status_label:15s} | Safe={int(is_safe)} | t={elapsed:5.1f}s | "
            f"L={sim_report.total_distance:6.1f}px | E={sim_report.get_total_energy():6.1f}EU | "
            f"d_min={d_min:4.2f} | RevSw={sim_report.reverse_switches:2d} | Replans={sim_report.replan_count}"
        )

        pygame.time.delay(MAP_SWITCH_DELAY_MS)
        if map_idx < len(map_folders) - 1:
            map_idx += 1
            reset_sim(load_saved=True)
        else:
            print_summary()
            all_maps_completed = True
            print(f"Da chay du {len(map_folders)} map [{mode_tag}]. Nhan [V] doi di lui, [E] doi Eq.17, [R] chay lai.")

    reset_sim(load_saved=True)
    running = True

    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                # === [REVERSE-MODE-MCPP START] ===
                if event.key == pygame.K_v:
                    allow_reverse = not allow_reverse
                    summary_stats.clear()
                    print(f"\n>>> DOI CHE DO DI LUI (MCPP): ALLOW_REVERSE = {allow_reverse}")
                    reset_sim(load_saved=True)
                # === [REVERSE-MODE-MCPP END] ===
                elif event.key == pygame.K_e:
                    use_pure_eval = not use_pure_eval
                    summary_stats.clear()
                    print(f"\n>>> DOI HAM DANH GIA DWA: USE_PURE_PAPER_EVAL = {use_pure_eval}")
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

        # --- CẬP NHẬT MÔ PHỎNG ---
        if not paused and click_step == 2 and not is_crashed and not is_finished_all and not is_timeout:
            now_t = time.time()
            if is_planning and getattr(planner, "exhausted", False):
                is_timeout = True
                timeout_reason = "STALL_EXHAUSTED"
            elif (is_planning and (now_t - stage_plan_start_time) > MAX_PLAN_TIME_PER_STAGE) or (
                (now_t - run_start_wall_time) > MAX_RUN_TIME
            ):
                is_timeout = True
                timeout_reason = "TIMEOUT"
            elif is_planning and len(getattr(planner, "node_list", [])) >= MAX_PLANNER_NODES:
                is_timeout = True
                timeout_reason = "HANG_NODE_LIMIT"

        if not paused and click_step == 2 and not is_crashed and not is_finished_all and not is_timeout:
            hit_now, _ = check_collision_with_index(
                current_state[0], current_state[1], current_state[2], outer_poly, real_holes, None, t_lookahead=0.0
            )
            if hit_now:
                is_crashed = True
                d_true_history.append(0.0)
            else:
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

                if is_planning and planner is not None:
                    path_segments = planner.plan_step(iterations=15)
                    if path_segments:
                        planned_path.clear()
                        planned_path.extend(path_segments)
                        flat_planned_path.clear()
                        for seg in path_segments:
                            direction = seg.get("direction", 1)
                            for p in seg["points"]:
                                flat_planned_path.append((p[0], p[1], p[2], direction))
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

        # --- VẼ GIAO DIỆN ---
        screen.fill(WHITE)
        if outer_poly:
            pygame.draw.polygon(screen, (50, 50, 50), [to_scr(p) for p in outer_poly], 2)

        for i, h in enumerate(real_holes):
            col = RED if i in known_hole_indices else GHOST_GRAY
            pygame.draw.polygon(screen, col, [to_scr(p) for p in h])

        if click_step >= 1 and not is_finished_all and not is_crashed:
            pygame.draw.circle(screen, (200, 230, 255), to_scr(current_state[:2]), int(SENSOR_RADIUS * scale), 1)

        if click_step >= 2 and planner and getattr(planner, "waypoints", None) and len(planner.waypoints) > 1:
            wp_scr = [to_scr(wp[:2]) for wp in planner.waypoints]
            pygame.draw.lines(screen, (155, 70, 220), False, wp_scr, 2)
            for pt in wp_scr:
                pygame.draw.circle(screen, (120, 30, 190), pt, 4)

        if is_planning and click_step == 2 and not is_crashed and planner and len(planner.traj) > 1:
            pygame.draw.lines(screen, (0, 140, 255), False, [to_scr((p[0], p[1])) for p in planner.traj], 2)

        # === [REVERSE-MODE-MCPP START] ===
        if not is_planning and planned_path and click_step == 2:
            for seg in planned_path:
                points = seg["points"]
                if len(points) > 1:
                    col = REVERSE_COLOR if seg.get("direction", 1) == -1 else GREEN
                    pygame.draw.lines(screen, col, False, [to_scr((p[0], p[1])) for p in points], 2)
        # === [REVERSE-MODE-MCPP END] ===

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

                screen.blit(font.render(str(i + 1), True, WHITE), (g_scr[0] - 4, g_scr[1] - 7))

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
            ui_status, ui_color = f"DONE ALL {len(map_folders)} MAPS - [V] LUI / [E] EQ17", GREEN
        elif is_finished_all:
            ui_status, ui_color = "ALL MISSIONS COMPLETE", GREEN
        elif paused:
            ui_status, ui_color = "PAUSED (SPACE)", (200, 120, 0)
        elif is_planning:
            n_pts = len(getattr(planner, "node_list", []))
            ui_status = f"HEPP v4 PLANNING STAGE {current_stage_idx + 1}/{len(ordered_goals)} ({n_pts} steps)..."
            ui_color = RED
        else:
            ui_status, ui_color = f"MOVING TO GOAL {current_stage_idx + 1}/{len(ordered_goals)}", GREEN

        auto_tag = "ON" if auto_next else "OFF"
        rev_tag = "ON" if allow_reverse else "OFF"
        eval_tag = "PureEq17" if use_pure_eval else "StabEq17"
        header = (
            f"HEPP v4 | Map {map_idx + 1}/{max(1, len(map_folders))} ({get_current_map_key()}) | "
            f"Rev:{rev_tag} | {eval_tag} | Auto:{auto_tag}"
        )
        screen.blit(font.render(header, True, BLUE), (10, 8))
        screen.blit(
            font.render(
                f"Status: {ui_status} | d_min: {d_cur_min:.2f}m | RevSw: {sim_report.reverse_switches}",
                True,
                ui_color,
            ),
            (10, 26),
        )
        screen.blit(
            font.render(
                "[V] Di Lui | [E] PureEq17 | [N/P] Map | [A] Auto | [R] Reset | [SPACE] Dung",
                True,
                (90, 90, 90),
            ),
            (10, WINDOW_SIZE - 22),
        )
        pygame.display.flip()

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
