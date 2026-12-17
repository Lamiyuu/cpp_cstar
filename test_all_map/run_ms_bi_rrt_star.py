import csv
import glob
import json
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
    CAR_L,
    DATASET_DIR,
    FPS,
    GHOST_GRAY,
    GOAL_RADIUS,
    GREEN,
    RED,
    RESULT_DIR,
    REVERSE_COLOR,
    SENSOR_RADIUS,
    VELOCITY_MAX,
    WHITE,
    WINDOW_SIZE,
)
from core_math import get_car_corners, point_to_segment_dist
from energy_tracker import EnergyTracker
from environment import check_collision_with_index, load_data
from planners import amugopia_sabo_ordering
from rrt_planners import (
    APFRRTStar,
    BiAPFRRTStar,
    BiRRTStar,
    MSBiRRTStar,
    RRTStar,
)

SCENARIO_FILE = "scenarios_ac300.json"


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


def scan_radar(rx, ry, real_holes, known_indices, planner_holes):
    found_new = False
    for i, h in enumerate(real_holes):
        if i in known_indices:
            continue
        n_h = len(h)
        for j in range(n_h):
            ax, ay = h[j]
            bx, by = h[(j + 1) % n_h]
            if point_to_segment_dist(rx, ry, ax, ay, bx, by) <= SENSOR_RADIUS:
                known_indices.add(i)
                planner_holes.append(h)
                found_new = True
                break
    return found_new


def run_single_algorithm_benchmark(
    algo_name="MS-BI-RRT*",
    num_runs=10,
    max_plan_time=15.0,
    max_run_time=90.0,
    max_nodes=6000,
    max_hangs_per_map=3,
    headless=False,
):
    """Chạy benchmark riêng cho 1 thuật toán (mặc định MS-BI-RRT*) qua toàn bộ map trong scenarios_ac300.json."""
    planner_registry = {
        "MS-BI-RRT*": MSBiRRTStar,
        "RRT*": RRTStar,
        "BI-RRT*": BiRRTStar,
        "APF-RRT*": APFRRTStar,
        "BI-APF-RRT*": BiAPFRRTStar,
    }
    if algo_name not in planner_registry:
        raise ValueError(f"Thuật toán không hợp lệ: {algo_name}")
    planner_cls = planner_registry[algo_name]

    with open(SCENARIO_FILE, "r", encoding="utf-8") as f:
        scenarios = json.load(f)

    all_map_folders = sorted(glob.glob(os.path.join(DATASET_DIR, "AC12_*")))
    map_folders = [p for p in all_map_folders if os.path.basename(p) in scenarios]
    if not map_folders:
        print(f"❌ Không tìm thấy map nào khớp giữa '{DATASET_DIR}' và '{SCENARIO_FILE}'.")
        return

    safe_tag = algo_name.replace("*", "Star").replace("-", "_")
    os.makedirs(RESULT_DIR, exist_ok=True)
    detail_csv = os.path.join(RESULT_DIR, f"Benchmark_{safe_tag}_Chi_Tiet.csv")
    summary_csv = os.path.join(RESULT_DIR, f"Benchmark_{safe_tag}_Summary.csv")
    hang_note_file = os.path.join(RESULT_DIR, f"Benchmark_{safe_tag}_Hang_Notes.txt")

    with open(detail_csv, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow([
            "Tên Bản Đồ", "Thuật Toán", "Lượt Chạy", "Trạng Thái", "Thành Công An Toàn",
            "Thời Gian (s)", "Vật Cản Phát Hiện", "Số Lần Replan",
            "Tổng Quãng Đường (px)", "Quãng Đường Thẳng (px)", "Quãng Đường Cua/Rẽ (px)",
            "Năng Lượng Đi Thẳng (EU)", "Năng Lượng Cua/Rẽ (EU)", "Số Lần Đảo Chiều",
            "Năng Lượng Đảo Chiều (EU)", "Tổng Năng Lượng Tiêu Thụ (EU)",
            "Hàm Phạt Độ Mượt (rad^2)", "Góc Rẽ Gắt Nhất (độ)",
            "Điểm Độ Mượt Trung Bình F_S (rad)",
            "Độ An Toàn Tối Thiểu d_min", "Độ An Toàn Trung Bình d_avg",
        ])

    with open(hang_note_file, "w", encoding="utf-8") as f:
        f.write(f"=== GHI CHÚ TREO/ĐƠ CHO {algo_name} ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===\n")

    screen = None
    font = None
    if not headless:
        pygame.init()
        screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption(f"Single Benchmark: {algo_name}")
        font = pygame.font.SysFont("Consolas", 15)

    all_records = []
    aborted = False

    def save_summary():
        grouped = {}
        for r in all_records:
            grouped.setdefault(r["Map"], []).append(r)
        with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow([
                "Thuật Toán", "Tên Bản Đồ", "Tổng Số Lượt", "Số Lượt An Toàn", "Số Lượt Treo/Đơ",
                "Tỷ Lệ An Toàn SR (%)", "Thời Gian (s)", "Tổng Quãng Đường (px)",
                "Tổng Năng Lượng Tiêu Thụ (EU)", "Hàm Phạt Độ Mượt (rad^2)",
                "Độ An Toàn Tối Thiểu d_min", "Độ An Toàn Trung Bình d_avg",
            ])
            for m_name, rows in grouped.items():
                total = len(rows)
                safe_rows = [x for x in rows if x["Is_Safe_Success"] == 1]
                hang_cnt = sum(1 for x in rows if x["Status"] in ("TIMEOUT", "HANG_NODE_LIMIT"))
                n_safe = len(safe_rows)
                sr = (n_safe / total * 100.0) if total else 0.0
                if n_safe:
                    avg_t = sum(x["duration_s"] for x in safe_rows) / n_safe
                    avg_l = sum(x["total_dist_px"] for x in safe_rows) / n_safe
                    avg_e = sum(x["total_energy_eu"] for x in safe_rows) / n_safe
                    avg_s = sum(x["smoothness_penalty"] for x in safe_rows) / n_safe
                    avg_dmin = sum(x["d_min_true"] for x in safe_rows) / n_safe
                    avg_davg = sum(x["d_avg_true"] for x in safe_rows) / n_safe
                else:
                    avg_t = avg_l = avg_e = avg_s = avg_dmin = avg_davg = 0.0
                w.writerow([
                    algo_name, m_name, total, n_safe, hang_cnt, f"{sr:.1f}",
                    f"{avg_t:.2f}", f"{avg_l:.2f}", f"{avg_e:.2f}",
                    f"{avg_s:.4f}", f"{avg_dmin:.3f}", f"{avg_davg:.3f}",
                ])

    print(f"🚀 Bắt đầu chạy riêng [{algo_name}] trên {len(map_folders)} map x {num_runs} lần (headless={headless})")

    for map_idx, folder in enumerate(map_folders):
        if aborted:
            break
        map_name = os.path.basename(folder)
        outer_poly, real_holes = load_data(folder)
        if not outer_poly:
            continue

        mx = max(max(p[0] for p in outer_poly), max(p[1] for p in outer_poly))
        bounds = [0.0, mx, 0.0, mx]
        scale = (WINDOW_SIZE - 80) / mx
        sc = scenarios[map_name]
        consecutive_hangs = 0

        print(f"\n🗺️ [{algo_name}] Map {map_idx + 1}/{len(map_folders)}: {map_name}")

        for run_id in range(1, num_runs + 1):
            if aborted:
                break

            seed_val = 1000 + run_id
            random.seed(seed_val)
            np.random.seed(seed_val)

            current_state = tuple(sc["start"])
            multi_goals = [tuple(g) for g in sc["goals"]]
            ordered_goals = amugopia_sabo_ordering((current_state[0], current_state[1]), multi_goals)

            known_indices = set()
            planner_holes = []
            scan_radar(current_state[0], current_state[1], real_holes, known_indices, planner_holes)

            tracker = EnergyTracker()
            tracker.add_waypoint(current_state[0], current_state[1], current_state[2], direction=None)
            d_true_hist = [compute_true_clearance(current_state[0], current_state[1], current_state[2], outer_poly, real_holes)]
            path_history = [(current_state[0], current_state[1])]

            stage_idx = 0
            target = ordered_goals[stage_idx]
            goal_yaw = target[2] if len(target) >= 3 and target[2] is not None else 0.0
            planner = planner_cls(current_state, (target[0], target[1]), goal_yaw, outer_poly, planner_holes, bounds)

            is_planning = True
            flat_path = []
            planned_segs = []
            path_index = 0
            status = "RUNNING"
            run_t0 = time.time()
            stage_t0 = run_t0
            frame_cnt = 0

            while status == "RUNNING":
                frame_cnt += 1
                if not headless:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            aborted = True
                            status = "ABORTED"
                            break
                    if aborted:
                        break

                now_t = time.time()
                n_nodes = len(planner.node_list_start) + len(planner.node_list_goal)
                if is_planning and (now_t - stage_t0 > max_plan_time or now_t - run_t0 > max_run_time):
                    status = "TIMEOUT"
                    break
                if is_planning and n_nodes >= max_nodes:
                    status = "HANG_NODE_LIMIT"
                    break

                # Kiểm tra va chạm thực tế
                hit_now, _ = check_collision_with_index(
                    current_state[0], current_state[1], current_state[2], outer_poly, real_holes, None, t_lookahead=0.0
                )
                if hit_now:
                    d_true_hist.append(0.0)
                    status = "CRASH"
                    break

                # Quét Radar phát hiện vật cản ẩn mới
                new_obs = scan_radar(current_state[0], current_state[1], real_holes, known_indices, planner_holes)
                if new_obs and not is_planning and flat_path and path_index < len(flat_path):
                    blocked = any(
                        check_collision_with_index(pt[0], pt[1], pt[2], outer_poly, planner_holes, None)[0]
                        for pt in flat_path[path_index:]
                    )
                    if blocked:
                        tracker.add_obstacle()
                        tracker.add_replan()
                        target = ordered_goals[stage_idx]
                        goal_yaw = target[2] if len(target) >= 3 and target[2] is not None else 0.0
                        planner = planner_cls(current_state, (target[0], target[1]), goal_yaw, outer_poly, planner_holes, bounds)
                        is_planning = True
                        flat_path.clear()
                        planned_segs.clear()
                        path_index = 0
                        stage_t0 = time.time()

                # Bước lập kế hoạch hoặc di chuyển
                if is_planning:
                    segs = planner.plan_step(iterations=30)
                    if segs:
                        planned_segs = segs
                        flat_path = [
                            (p[0], p[1], p[2], seg.get("direction", 1))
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
                    # Kiểm tra về đích chặng
                    target = ordered_goals[stage_idx]
                    if math.hypot(current_state[0] - target[0], current_state[1] - target[1]) < 60.0:
                        if stage_idx < len(ordered_goals) - 1:
                            stage_idx += 1
                            target = ordered_goals[stage_idx]
                            goal_yaw = target[2] if len(target) >= 3 and target[2] is not None else 0.0
                            planner = planner_cls(current_state, (target[0], target[1]), goal_yaw, outer_poly, planner_holes, bounds)
                            is_planning = True
                            flat_path.clear()
                            planned_segs.clear()
                            path_index = 0
                            stage_t0 = time.time()
                        else:
                            status = "SUCCESS"
                            break
                    else:
                        # Lùi nhẹ gỡ kẹt
                        rev_d = VELOCITY_MAX * (1.0 / FPS) * 3.5
                        nx = current_state[0] - rev_d * math.cos(current_state[2])
                        ny = current_state[1] - rev_d * math.sin(current_state[2])
                        if not check_collision_with_index(nx, ny, current_state[2], outer_poly, real_holes, None)[0]:
                            current_state = (nx, ny, current_state[2])
                            tracker.add_waypoint(nx, ny, current_state[2], direction=-1)
                            d_true_hist.append(compute_true_clearance(nx, ny, current_state[2], outer_poly, real_holes))
                        tracker.add_replan()
                        planner = planner_cls(current_state, (target[0], target[1]), goal_yaw, outer_poly, planner_holes, bounds)
                        is_planning = True
                        flat_path.clear()
                        planned_segs.clear()
                        path_index = 0
                        stage_t0 = time.time()

                # Vẽ giao diện mỗi 5 frame nếu không chạy headless
                if not headless and frame_cnt % 5 == 0:
                    def to_scr(pos):
                        return int(pos[0] * scale) + 40, int(WINDOW_SIZE - (pos[1] * scale) - 40)

                    screen.fill(WHITE)
                    pygame.draw.polygon(screen, (50, 50, 50), [to_scr(p) for p in outer_poly], 2)
                    for i, h in enumerate(real_holes):
                        pygame.draw.polygon(screen, RED if i in known_indices else GHOST_GRAY, [to_scr(p) for p in h])
                    pygame.draw.circle(screen, (200, 230, 255), to_scr(current_state[:2]), int(SENSOR_RADIUS * scale), 1)

                    if is_planning:
                        for tree, col in ((planner.node_list_start, (170, 210, 255)), (planner.node_list_goal, (255, 180, 210))):
                            for node in tree[-400:]:
                                if node.parent:
                                    pygame.draw.line(screen, col, to_scr((node.parent.x, node.parent.y)), to_scr((node.x, node.y)), 1)
                    elif planned_segs:
                        for seg in planned_segs:
                            if len(seg["points"]) > 1:
                                col = REVERSE_COLOR if seg.get("direction", 1) == -1 else GREEN
                                pygame.draw.lines(screen, col, False, [to_scr((p[0], p[1])) for p in seg["points"]], 2)

                    if len(path_history) > 1:
                        pygame.draw.lines(screen, BLACK, False, [to_scr(p) for p in path_history], 1)

                    for i, g in enumerate(multi_goals):
                        pygame.draw.circle(screen, BLUE, to_scr((g[0], g[1])), int(GOAL_RADIUS * scale))

                    corners = [to_scr(p) for p in get_car_corners(*current_state)]
                    pygame.draw.polygon(screen, CAR_COLOR, corners)
                    pygame.draw.polygon(screen, BLACK, corners, 1)

                    hdr = f"{algo_name} | Map {map_idx + 1}/{len(map_folders)} ({map_name}) | Run {run_id}/{num_runs}"
                    st_txt = f"Stage {stage_idx + 1}/{len(ordered_goals)} | {'PLANNING' if is_planning else 'MOVING'} ({n_nodes} nodes)"
                    screen.blit(font.render(hdr, True, BLUE), (10, 10))
                    screen.blit(font.render(st_txt, True, RED if is_planning else GREEN), (10, 30))
                    pygame.display.flip()

            if aborted:
                break

            elapsed = time.time() - run_t0
            m = tracker.get_metrics(duration=elapsed)
            d_min = min(d_true_hist) if d_true_hist else 0.0
            d_avg = sum(d_true_hist) / len(d_true_hist) if d_true_hist else 0.0
            is_safe = 1 if (status == "SUCCESS" and d_min > 1e-6) else 0

            rec = {
                "Map": map_name, "Algorithm": algo_name, "Run_ID": run_id,
                "Status": status, "Is_Safe_Success": is_safe,
                "d_min_true": d_min, "d_avg_true": d_avg, **m,
            }
            all_records.append(rec)

            with open(detail_csv, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow([
                    map_name, algo_name, run_id, status, is_safe,
                    f"{m['duration_s']:.2f}", m["obstacle_detections"], m["replan_count"],
                    f"{m['total_dist_px']:.2f}", f"{m['straight_dist_px']:.2f}", f"{m['turn_dist_px']:.2f}",
                    f"{m['energy_straight_eu']:.2f}", f"{m['energy_turn_eu']:.2f}", m["reverse_switches"],
                    f"{m['energy_switch_eu']:.2f}", f"{m['total_energy_eu']:.2f}",
                    f"{m['smoothness_penalty']:.4f}", f"{m['max_turn_deg']:.2f}", f"{m['fs_score_rad']:.6f}",
                    f"{d_min:.3f}", f"{d_avg:.3f}",
                ])

            print(
                f"📌 [{algo_name} | {map_name} | Run {run_id:2d}/{num_runs}] {status:15s} | "
                f"Safe={is_safe} | t={elapsed:5.1f}s | L={m['total_dist_px']:6.1f}px | "
                f"E={m['total_energy_eu']:6.1f} | d_min={d_min:4.2f} | d_avg={d_avg:4.2f}"
            )

            if status in ("TIMEOUT", "HANG_NODE_LIMIT"):
                consecutive_hangs += 1
                with open(hang_note_file, "a", encoding="utf-8") as f:
                    f.write(
                        f"[{datetime.now().strftime('%H:%M:%S')}] {status} | {map_name} | "
                        f"Run {run_id}/{num_runs} | Stage {stage_idx + 1}/{len(ordered_goals)} | t={elapsed:.1f}s\n"
                    )
                if consecutive_hangs >= max_hangs_per_map:
                    print(f"⏭️ Bỏ qua các lượt còn lại của {map_name} do treo liên tiếp {consecutive_hangs} lần.")
                    break
            else:
                consecutive_hangs = 0

        save_summary()

    if not headless:
        pygame.quit()
    print(f"\n🎉 Hoàn tất! Kết quả lưu tại:\n  - {detail_csv}\n  - {summary_csv}\n  - {hang_note_file}")


if __name__ == "__main__":
    # Đổi headless=True nếu muốn chạy cực nhanh không mở cửa sổ Pygame
    run_single_algorithm_benchmark(algo_name="BI-RRT*", num_runs=10, headless=False)