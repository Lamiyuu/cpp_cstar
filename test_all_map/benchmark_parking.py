import csv
import math
import os
import random
import time
from datetime import datetime

import numpy as np
import pygame

from config import (
    BLACK,
    BLUE,
    CAR_COLOR,
    DUBINS_COLOR,
    FPS,
    GOAL_RADIUS,
    GREEN,
    RED,
    RESULT_DIR,
    REVERSE_COLOR,
    VELOCITY_MAX,
    WHITE,
    WINDOW_SIZE,
)
from core_math import (
    get_car_corners,
    normalize_angle,
    point_to_segment_dist,
)
from energy_tracker import EnergyTracker
from environment import check_collision_with_index
from main_image import (
    ALGO_MODES,
    PARKING_SCENARIO_FILE,
    build_image_planner,
    get_planner_node_count,
    load_map_from_image,
    load_parking_scenarios,
)
from planners import KinematicMCPP, KinematicRRT, amugopia_sabo_ordering

# ==========================================
# CẤU HÌNH BENCHMARK BÃI ĐỖ XE
# ==========================================
NUM_RUNS = 5                     # Số lượt chạy cho mỗi thuật toán trên mỗi ảnh bãi đỗ
MAX_PLAN_TIME_PER_STAGE = 20.0   # Giới hạn thời gian tìm đường 1 chặng (giây)
MAX_RUN_TIME = 90.0              # Giới hạn thời gian cả lượt chạy (giây)
MAX_PLANNER_NODES = 6000         # Giới hạn số node tối đa trước khi cắt treo
MAX_CONSECUTIVE_HANGS = 3        # Treo liên tiếp 3 lần -> bỏ qua các lượt còn lại của map đó
HEADLESS = False                 # True: chạy ngầm cực nhanh | False: vừa chạy vừa xem Pygame

DETAIL_CSV = os.path.join(RESULT_DIR, "Benchmark_Parking_Chi_Tiet.csv")
SUMMARY_CSV = os.path.join(RESULT_DIR, "Benchmark_Parking_Summary.csv")
HANG_NOTE_FILE = os.path.join(RESULT_DIR, "Benchmark_Parking_Hang_Notes.txt")


def poly_to_poly_dist(poly1, poly2):
    min_d = float("inf")
    n1, n2 = len(poly1), len(poly2)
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
    hit_now, _ = check_collision_with_index(x, y, yaw, outer_poly, real_holes, None, t_lookahead=0.0)
    if hit_now:
        return 0.0
    car_corners = get_car_corners(x, y, yaw)
    min_d = float("inf")
    for h in real_holes:
        d = poly_to_poly_dist(car_corners, h)
        if d < min_d:
            min_d = d
    if outer_poly:
        d_wall = poly_to_poly_dist(car_corners, outer_poly)
        if d_wall < min_d:
            min_d = d_wall
    return min_d if min_d != float("inf") else 0.0


def scan_radar(rx, ry, real_holes, known_indices, planner_holes, sensor_radius):
    found_new = False
    for i, h in enumerate(real_holes):
        if i in known_indices:
            continue
        n_h = len(h)
        for j in range(n_h):
            ax, ay = h[j]
            bx, by = h[(j + 1) % n_h]
            if point_to_segment_dist(rx, ry, ax, ay, bx, by) <= sensor_radius:
                known_indices.add(i)
                planner_holes.append(h)
                found_new = True
                break
    return found_new


def run_parking_benchmark(target_algos=None, target_maps=None):
    scenarios = load_parking_scenarios(PARKING_SCENARIO_FILE)
    if not scenarios:
        print(f"❌ Chưa có kịch bản nào trong '{PARKING_SCENARIO_FILE}'. Hãy chạy main_image.py, chọn Start/Goals rồi nhấn [S] trước!")
        return

    active_algos = [a for a in ALGO_MODES if target_algos is None or a in target_algos]
    active_maps = [
        m for m in sorted(scenarios.keys())
        if os.path.exists(m) and (target_maps is None or m in target_maps)
    ]
    if not active_maps:
        print("❌ Không tìm thấy file ảnh bản đồ nào khớp với các kịch bản đã lưu.")
        return

    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(DETAIL_CSV, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([
            "Tên Bản Đồ", "Thuật Toán", "Lượt Chạy", "Trạng Thái", "Thành Công An Toàn",
            "Thời Gian (s)", "Sai Số Góc Đỗ (độ)", "Vật Cản Phát Hiện", "Số Lần Replan",
            "Tổng Quãng Đường (px)", "Tổng Năng Lượng Tiêu Thụ (EU)", "Số Lần Đảo Chiều",
            "Hàm Phạt Độ Mượt (rad^2)", "Độ An Toàn Tối Thiểu d_min", "Độ An Toàn Trung Bình d_avg",
        ])

    with open(HANG_NOTE_FILE, "w", encoding="utf-8") as f:
        f.write(f"=== GHI CHÚ TREO/ĐƠ BENCHMARK BÃI ĐỖ XE ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===\n")

    screen = None
    font = None
    if not HEADLESS:
        pygame.init()
        screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption("Parking Lot Auto Benchmark (7 Algorithms)")
        font = pygame.font.SysFont("Consolas", 14)

    all_records = []
    aborted = False

    def export_summary():
        grouped = {}
        for rec in all_records:
            grouped.setdefault((rec["Map"], rec["Algorithm"]), []).append(rec)

        with open(SUMMARY_CSV, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([
                "Tên Bản Đồ", "Thuật Toán", "Tổng Số Lượt", "Số Lượt An Toàn", "Số Lượt Treo/Đơ",
                "Tỷ Lệ An Toàn SR (%)", "Thời Gian TB (s)", "Sai Số Góc Đỗ TB (độ)",
                "Tổng Quãng Đường TB (px)", "Tổng Năng Lượng TB (EU)", "Số Lần Đảo Chiều TB",
                "Hàm Phạt Độ Mượt TB (rad^2)", "d_min TB (m)", "d_avg TB (m)",
            ])
            for (m_name, algo), rows in grouped.items():
                total = len(rows)
                safe = [r for r in rows if r["Is_Safe_Success"] == 1]
                hang_cnt = sum(1 for r in rows if r["Status"] in ("TIMEOUT", "HANG_NODE_LIMIT", "HANG_EXHAUSTED"))
                n_safe = len(safe)
                sr = (n_safe / total * 100.0) if total else 0.0

                if n_safe > 0:
                    avg_t = sum(r["duration_s"] for r in safe) / n_safe
                    avg_yaw = sum(r["yaw_err_deg"] for r in safe) / n_safe
                    avg_l = sum(r["total_dist_px"] for r in safe) / n_safe
                    avg_e = sum(r["total_energy_eu"] for r in safe) / n_safe
                    avg_rev = sum(r["reverse_switches"] for r in safe) / n_safe
                    avg_sm = sum(r["smoothness_penalty"] for r in safe) / n_safe
                    avg_dmin = sum(r["d_min_true"] for r in safe) / n_safe
                    avg_davg = sum(r["d_avg_true"] for r in safe) / n_safe
                else:
                    avg_t = avg_yaw = avg_l = avg_e = avg_rev = avg_sm = avg_dmin = avg_davg = 0.0

                w.writerow([
                    m_name, algo, total, n_safe, hang_cnt, f"{sr:.1f}",
                    f"{avg_t:.2f}", f"{avg_yaw:.2f}", f"{avg_l:.2f}", f"{avg_e:.2f}",
                    f"{avg_rev:.2f}", f"{avg_sm:.4f}", f"{avg_dmin:.3f}", f"{avg_davg:.3f}",
                ])
        print(f"📊 Đã cập nhật bảng tổng hợp bãi đỗ tại: {SUMMARY_CSV}")

    print(f"🚀 BENCHMARK BÃI ĐỖ XE: {len(active_maps)} ảnh x {len(active_algos)} thuật toán x {NUM_RUNS} lượt")

    for map_name in active_maps:
        if aborted:
            break
        outer_poly, real_holes, bg_surface, logic_w, logic_h, is_parking = load_map_from_image(
            map_name, create_surface=(not HEADLESS)
        )
        if not outer_poly:
            continue

        bounds = [0.0, logic_w, 0.0, logic_h]
        sensor_radius = 35.0 if is_parking else 50.0
        reach_tol = 12.0 if is_parking else 60.0
        sc = scenarios[map_name]

        scale = min((WINDOW_SIZE - 80) / logic_w, (WINDOW_SIZE - 80) / logic_h)
        offset_x = (WINDOW_SIZE - logic_w * scale) / 2.0
        offset_y = (WINDOW_SIZE - logic_h * scale) / 2.0
        scaled_bg = (
            pygame.transform.smoothscale(bg_surface, (int(logic_w * scale), int(logic_h * scale)))
            if bg_surface is not None
            else None
        )

        for algo_mode in active_algos:
            if aborted:
                break
            consecutive_hangs = 0
            print(f"\n🅿️ [{map_name}] Đang chạy thuật toán: {algo_mode}")

            for run_id in range(1, NUM_RUNS + 1):
                if aborted:
                    break

                seed_val = 2000 + run_id
                random.seed(seed_val)
                np.random.seed(seed_val)

                current_state = tuple(sc["start"])
                multi_goals = [tuple(g) for g in sc["goals"]]
                ordered_goals = amugopia_sabo_ordering((current_state[0], current_state[1]), multi_goals)

                known_indices = set()
                planner_holes = []
                scan_radar(current_state[0], current_state[1], real_holes, known_indices, planner_holes, sensor_radius)

                tracker = EnergyTracker()
                tracker.add_waypoint(current_state[0], current_state[1], current_state[2], direction=None)
                d_true_hist = [compute_true_clearance(current_state[0], current_state[1], current_state[2], outer_poly, real_holes)]
                path_history = [(current_state[0], current_state[1])]
                stage_yaw_errors = []

                stage_idx = 0
                planner = build_image_planner(
                    algo_mode, current_state, ordered_goals[stage_idx], outer_poly, planner_holes, bounds, is_parking
                )

                is_planning = True
                planned_segs = []
                flat_path = []
                path_index = 0
                status = "RUNNING"
                run_t0 = time.time()
                stage_t0 = run_t0
                frame_cnt = 0

                while status == "RUNNING":
                    frame_cnt += 1
                    if not HEADLESS:
                        for event in pygame.event.get():
                            if event.type == pygame.QUIT:
                                aborted = True
                                status = "ABORTED"
                                break
                        if aborted:
                            break

                    now_t = time.time()
                    n_nodes = get_planner_node_count(planner)
                    if is_planning and getattr(planner, "exhausted", False):
                        status = "HANG_EXHAUSTED"
                        break
                    if is_planning and ((now_t - stage_t0) > MAX_PLAN_TIME_PER_STAGE or (now_t - run_t0) > MAX_RUN_TIME):
                        status = "TIMEOUT"
                        break
                    if is_planning and n_nodes >= MAX_PLANNER_NODES:
                        status = "HANG_NODE_LIMIT"
                        break

                    hit_now, _ = check_collision_with_index(
                        current_state[0], current_state[1], current_state[2], outer_poly, real_holes, None, t_lookahead=0.0
                    )
                    if hit_now:
                        d_true_hist.append(0.0)
                        status = "CRASH"
                        break

                    new_obs = scan_radar(current_state[0], current_state[1], real_holes, known_indices, planner_holes, sensor_radius)
                    if new_obs and not is_planning and flat_path and path_index < len(flat_path):
                        blocked = any(
                            check_collision_with_index(pt[0], pt[1], pt[2], outer_poly, planner_holes, None)[0]
                            for pt in flat_path[path_index:]
                        )
                        if blocked:
                            tracker.add_obstacle()
                            tracker.add_replan()
                            planner = build_image_planner(
                                algo_mode, current_state, ordered_goals[stage_idx], outer_poly, planner_holes, bounds, is_parking
                            )
                            is_planning = True
                            planned_segs.clear()
                            flat_path.clear()
                            path_index = 0
                            stage_t0 = time.time()

                    if is_planning:
                        if isinstance(planner, KinematicRRT):
                            segs = None
                            for _ in range(25):
                                segs = planner.plan_step()
                                if segs:
                                    break
                        elif isinstance(planner, KinematicMCPP):
                            segs = planner.plan_step(iterations=100)
                        else:
                            segs = planner.plan_step(iterations=30)

                        if segs:
                            planned_segs = segs
                            flat_path = [
                                (p[0], p[1], p[2], seg.get("direction", 1), seg.get("is_dubins", False))
                                for seg in segs
                                for p in seg["points"]
                            ]
                            is_planning = False
                            path_index = 0
                    elif flat_path and path_index < len(flat_path):
                        fs = flat_path[path_index]
                        current_state = (fs[0], fs[1], fs[2])
                        tracker.add_waypoint(fs[0], fs[1], fs[2], direction=fs[3])
                        path_history.append((fs[0], fs[1]))
                        d_true_hist.append(compute_true_clearance(fs[0], fs[1], fs[2], outer_poly, real_holes))
                        path_index += 1
                    else:
                        target = ordered_goals[stage_idx]
                        if math.hypot(current_state[0] - target[0], current_state[1] - target[1]) < reach_tol:
                            yaw_err = math.degrees(abs(normalize_angle(current_state[2] - target[2])))
                            stage_yaw_errors.append(yaw_err)
                            if stage_idx < len(ordered_goals) - 1:
                                stage_idx += 1
                                planner = build_image_planner(
                                    algo_mode, current_state, ordered_goals[stage_idx], outer_poly, planner_holes, bounds, is_parking
                                )
                                is_planning = True
                                planned_segs.clear()
                                flat_path.clear()
                                path_index = 0
                                stage_t0 = time.time()
                            else:
                                status = "SUCCESS"
                                break
                        else:
                            rev_d = VELOCITY_MAX * (1.0 / FPS) * 3.5
                            nx = current_state[0] - rev_d * math.cos(current_state[2])
                            ny = current_state[1] - rev_d * math.sin(current_state[2])
                            if not check_collision_with_index(nx, ny, current_state[2], outer_poly, real_holes, None)[0]:
                                current_state = (nx, ny, current_state[2])
                                tracker.add_waypoint(nx, ny, current_state[2], direction=-1)
                                d_true_hist.append(compute_true_clearance(nx, ny, current_state[2], outer_poly, real_holes))
                            tracker.add_replan()
                            planner = build_image_planner(
                                algo_mode, current_state, ordered_goals[stage_idx], outer_poly, planner_holes, bounds, is_parking
                            )
                            is_planning = True
                            planned_segs.clear()
                            flat_path.clear()
                            path_index = 0
                            stage_t0 = time.time()

                    if not HEADLESS and frame_cnt % 5 == 0:
                        def to_scr(pos):
                            return int(pos[0] * scale + offset_x), int(WINDOW_SIZE - (pos[1] * scale + offset_y))

                        screen.fill(WHITE)
                        if scaled_bg is not None:
                            screen.blit(scaled_bg, (int(offset_x), int(offset_y)))
                        for i, h in enumerate(real_holes):
                            if i in known_indices:
                                pygame.draw.polygon(screen, RED, [to_scr(p) for p in h], 2)
                        if algo_mode == "MCPP_Original" and getattr(planner, "waypoints", None) and len(planner.waypoints) > 1:
                            pygame.draw.lines(screen, (255, 165, 0), False, [to_scr(wp[:2]) for wp in planner.waypoints], 2)
                        if not is_planning and planned_segs:
                            for seg in planned_segs:
                                if len(seg["points"]) > 1:
                                    col = DUBINS_COLOR if seg.get("is_dubins") else (REVERSE_COLOR if seg.get("direction") == -1 else GREEN)
                                    pygame.draw.lines(screen, col, False, [to_scr((p[0], p[1])) for p in seg["points"]], 2)
                        if len(path_history) > 1:
                            pygame.draw.lines(screen, BLACK, False, [to_scr(p) for p in path_history], 1)
                        for g in multi_goals:
                            pygame.draw.circle(screen, BLUE, to_scr((g[0], g[1])), max(5, int(GOAL_RADIUS * scale * 0.55)))
                        corners = [to_scr(p) for p in get_car_corners(*current_state)]
                        pygame.draw.polygon(screen, CAR_COLOR, corners)
                        pygame.draw.polygon(screen, BLACK, corners, 1)
                        screen.blit(font.render(f"{map_name} | {algo_mode} | Run {run_id}/{NUM_RUNS}", True, BLUE), (10, 8))
                        screen.blit(font.render(f"Stage {stage_idx + 1}/{len(ordered_goals)} | {'PLANNING' if is_planning else 'MOVING'} ({n_nodes} nodes)", True, RED if is_planning else GREEN), (10, 28))
                        pygame.display.flip()

                if aborted:
                    break

                elapsed = time.time() - run_t0
                m = tracker.get_metrics(duration=elapsed)
                d_min = min(d_true_hist) if d_true_hist else 0.0
                d_avg = sum(d_true_hist) / len(d_true_hist) if d_true_hist else 0.0
                avg_yaw_err = sum(stage_yaw_errors) / len(stage_yaw_errors) if stage_yaw_errors else 0.0
                is_safe = 1 if (status == "SUCCESS" and d_min > 1e-6) else 0

                rec = {
                    "Map": map_name, "Algorithm": algo_mode, "Run_ID": run_id,
                    "Status": status, "Is_Safe_Success": is_safe,
                    "yaw_err_deg": avg_yaw_err, "d_min_true": d_min, "d_avg_true": d_avg, **m,
                }
                all_records.append(rec)

                with open(DETAIL_CSV, "a", newline="", encoding="utf-8-sig") as f:
                    csv.writer(f).writerow([
                        map_name, algo_mode, run_id, status, is_safe,
                        f"{m['duration_s']:.2f}", f"{avg_yaw_err:.2f}",
                        m["obstacle_detections"], m["replan_count"],
                        f"{m['total_dist_px']:.2f}", f"{m['total_energy_eu']:.2f}",
                        m["reverse_switches"], f"{m['smoothness_penalty']:.4f}",
                        f"{d_min:.3f}", f"{d_avg:.3f}",
                    ])

                print(
                    f"📌 [{map_name} | {algo_mode:13s} | Run {run_id}/{NUM_RUNS}] {status:14s} | "
                    f"Safe={is_safe} | YawErr={avg_yaw_err:5.1f}° | t={elapsed:5.1f}s | "
                    f"L={m['total_dist_px']:6.1f} | E={m['total_energy_eu']:6.1f} | d_min={d_min:4.2f}"
                )

                if status in ("TIMEOUT", "HANG_NODE_LIMIT", "HANG_EXHAUSTED"):
                    consecutive_hangs += 1
                    with open(HANG_NOTE_FILE, "a", encoding="utf-8") as f:
                        f.write(f"[{datetime.now().strftime('%H:%M:%S')}] {status} | {map_name} | {algo_mode} | Run {run_id} | t={elapsed:.1f}s\n")
                    if consecutive_hangs >= MAX_CONSECUTIVE_HANGS:
                        print(f"⏭️ Bỏ qua các lượt còn lại của {algo_mode} trên {map_name} do treo {consecutive_hangs} lần.")
                        break
                else:
                    consecutive_hangs = 0

            export_summary()

    if not HEADLESS:
        pygame.quit()
    print(f"\n🎉 HOÀN TẤT BENCHMARK BÃI ĐỖ XE! Xem kết quả tại:\n  - {DETAIL_CSV}\n  - {SUMMARY_CSV}")


if __name__ == "__main__":
    run_parking_benchmark()