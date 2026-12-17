import json
import math
import os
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
    MIN_TURN_RADIUS,
    RED,
    REVERSE_COLOR,
    SENSOR_RADIUS,
    WHITE,
    WINDOW_SIZE,
)
from core_math import (
    dist,
    get_car_corners,
    point_in_polygon,
    point_to_segment_dist,
    reeds_shepp_planning,
)
from environment import check_collision_with_index, check_path_collision, load_data
from planners import KinematicMCPP, amugopia_sabo_ordering, get_topological_path

TARGET_MAP = "AC12_0011"
SCENARIO_FILE = "scenarios_ac300.json"
MAX_PLAN_TIME = 15.0
MAX_NODES = 6000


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


def build_mcpp_stage(start_state, target_goal, outer_poly, planner_holes, bounds):
    target_xy = (target_goal[0], target_goal[1])
    has_custom_yaw = len(target_goal) >= 3 and target_goal[2] is not None

    def get_clearance(pt):
        if outer_poly and not point_in_polygon(pt, outer_poly):
            return 0.0
        min_d = 999.0
        for h in planner_holes:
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

    waypoints = get_topological_path(start_state[:2], target_xy, bounds, get_clearance, grid_res=2.0)

    if has_custom_yaw:
        goal_yaw = target_goal[2]
    elif len(waypoints) >= 2:
        goal_yaw = math.atan2(waypoints[-1][1] - waypoints[-2][1], waypoints[-1][0] - waypoints[-2][0])
    else:
        goal_yaw = math.atan2(target_xy[1] - start_state[1], target_xy[0] - start_state[0])

    return KinematicMCPP(
        start_state,
        np.array(target_xy),
        goal_yaw,
        outer_poly,
        planner_holes,
        bounds,
        waypoints,
        None,
    )


def diagnose_stuck_planner(planner, stage_idx, total_stages, reason, elapsed):
    nodes = planner.node_list
    n_total = len(nodes)
    n_wp = len(planner.waypoints)
    max_wp = max(n.wp_idx for n in nodes) if nodes else 0
    best_by_dist = min(nodes, key=lambda n: dist(n.state[:2], planner.goal_pos))
    min_d_goal = dist(best_by_dist.state[:2], planner.goal_pos)

    dead_q = sum(1 for n in nodes for q in n.children.values() if q.is_dead)
    total_q = sum(len(n.children) for n in nodes)
    root_alive = sum(1 for q in planner.root.children.values() if not q.is_dead)

    print("\n" + "=" * 68)
    print(f"🔍 CHẨN ĐOÁN KẸT | Map={TARGET_MAP} | Stage={stage_idx + 1}/{total_stages} | Lý do: {reason}")
    print("=" * 68)
    print(f"• Thời gian lập kế hoạch : {elapsed:.2f}s")
    print(f"• Tổng số node           : {n_total} | grid_visits: {len(planner.grid_visits)}")
    print(f"• Nhánh Q bị khóa (dead) : {dead_q}/{total_q} | Nhánh còn sống ở root: {root_alive}/{len(planner.root.children)}")
    print(f"• Waypoint xa nhất       : {max_wp}/{n_wp - 1} (còn {n_wp - 1 - max_wp} wp; ngưỡng RS: <= {planner.rs_wp_left})")
    print(
        f"• Node gần đích nhất     : ({best_by_dist.state[0]:.2f}, {best_by_dist.state[1]:.2f}, "
        f"{math.degrees(best_by_dist.state[2]):.1f}°) | d_goal={min_d_goal:.2f}m (ngưỡng RS: < {planner.rs_max_dist}m)"
    )
    print(
        f"• Mục tiêu (Goal)        : ({planner.goal_pos[0]:.2f}, {planner.goal_pos[1]:.2f}, "
        f"{math.degrees(planner.goal_yaw):.1f}°)"
    )

    # Kiểm tra trực tiếp xem Reeds-Shepp từ node gần đích nhất tới Goal có nối được không
    dpath = reeds_shepp_planning(
        best_by_dist.state[0],
        best_by_dist.state[1],
        best_by_dist.state[2],
        planner.goal_pos[0],
        planner.goal_pos[1],
        planner.goal_yaw,
        MIN_TURN_RADIUS,
    )
    if dpath is None:
        print("• Test Reeds-Shepp       : KHÔNG sinh được đường RS (quá dài hoặc vô nghiệm).")
    else:
        hit_rs = check_path_collision(dpath.x, dpath.y, dpath.yaw, planner.outer, planner.known_holes, None)
        print(
            f"• Test Reeds-Shepp       : Độ dài={dpath.length:.2f}m | Modes={dpath.modes} | "
            f"{'❌ VA CHẠM TƯỜNG/VẬT CẢN' if hit_rs else '✅ HỢP LỆ (không va chạm -> bị chặn do chưa đạt điều kiện gọi RS)'}"
        )
    print("👉 Cửa sổ đang giữ nguyên để bạn quan sát. Nhấn [ESC] để thoát.")
    print("=" * 68 + "\n")
    return best_by_dist, dpath


def main():
    map_folder = os.path.join(DATASET_DIR, TARGET_MAP)
    outer_poly, real_holes = load_data(map_folder)
    if not outer_poly:
        print(f"❌ Không đọc được bản đồ tại {map_folder}")
        sys.exit(1)

    with open(SCENARIO_FILE, "r", encoding="utf-8") as f:
        scenarios = json.load(f)
    if TARGET_MAP not in scenarios:
        print(f"❌ Không tìm thấy {TARGET_MAP} trong {SCENARIO_FILE}")
        sys.exit(1)

    sc = scenarios[TARGET_MAP]
    current_state = tuple(sc["start"])
    multi_goals = [tuple(g) for g in sc["goals"]]
    ordered_goals = amugopia_sabo_ordering((current_state[0], current_state[1]), multi_goals)

    mx = max(max(p[0] for p in outer_poly), max(p[1] for p in outer_poly))
    bounds = [0.0, mx, 0.0, mx]
    scale = (WINDOW_SIZE - 80) / mx

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption(f"DEBUG MCPP_Original - {TARGET_MAP}")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Consolas", 14)

    def to_scr(pos):
        return int(pos[0] * scale) + 40, int(WINDOW_SIZE - (pos[1] * scale) - 40)

    known_indices = set()
    planner_holes = []
    scan_radar(current_state[0], current_state[1], real_holes, known_indices, planner_holes)

    stage_idx = 0
    planner = build_mcpp_stage(current_state, ordered_goals[stage_idx], outer_poly, planner_holes, bounds)
    stage_t0 = time.time()
    last_log_t = stage_t0

    is_planning = True
    is_stuck = False
    is_finished = False
    stuck_reason = ""
    debug_rs_path = None
    debug_best_node = None

    planned_path = []
    flat_path = []
    path_index = 0
    path_history = [(current_state[0], current_state[1])]

    print(f"🚀 Bắt đầu debug MCPP_Original trên {TARGET_MAP} | Số chặng: {len(ordered_goals)}")
    for idx, g in enumerate(ordered_goals):
        print(f"   Chặng {idx + 1}: Goal=({g[0]:.2f}, {g[1]:.2f}), yaw={math.degrees(g[2]):.1f}°")

    running = True
    while running:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        if not is_stuck and not is_finished:
            now_t = time.time()

            # Quét Radar & kiểm tra vật cản mới chặn đường
            new_obs = scan_radar(current_state[0], current_state[1], real_holes, known_indices, planner_holes)
            if new_obs and not is_planning and flat_path and path_index < len(flat_path):
                blocked = any(
                    check_collision_with_index(pt[0], pt[1], pt[2], outer_poly, planner_holes, None)[0]
                    for pt in flat_path[path_index:]
                )
                if blocked:
                    print(f"📡 [Stage {stage_idx + 1}] Phát hiện vật cản mới chặn đường -> Replan!")
                    planner = build_mcpp_stage(current_state, ordered_goals[stage_idx], outer_poly, planner_holes, bounds)
                    stage_t0 = time.time()
                    is_planning = True
                    planned_path.clear()
                    flat_path.clear()
                    path_index = 0

            if is_planning:
                segs = planner.plan_step(iterations=100)
                elapsed = time.time() - stage_t0

                if segs:
                    print(
                        f"✅ [Stage {stage_idx + 1}] Tìm được đường sau {elapsed:.2f}s "
                        f"({len(planner.node_list)} nodes)"
                    )
                    planned_path = segs
                    flat_path = [
                        (p[0], p[1], p[2], seg.get("direction", 1), seg.get("is_dubins", False))
                        for seg in segs
                        for p in seg["points"]
                    ]
                    is_planning = False
                    path_index = 0
                else:
                    if now_t - last_log_t >= 2.0:
                        max_wp = max(n.wp_idx for n in planner.node_list)
                        print(
                            f"   ... [Stage {stage_idx + 1}] t={elapsed:.1f}s | "
                            f"nodes={len(planner.node_list)} | max_wp={max_wp}/{len(planner.waypoints) - 1}"
                        )
                        last_log_t = now_t

                    if getattr(planner, "exhausted", False):
                        stuck_reason = "HANG_EXHAUSTED"
                    elif elapsed > MAX_PLAN_TIME:
                        stuck_reason = "TIMEOUT"
                    elif len(planner.node_list) >= MAX_NODES:
                        stuck_reason = "HANG_NODE_LIMIT"

                    if stuck_reason:
                        is_stuck = True
                        debug_best_node, debug_rs_path = diagnose_stuck_planner(
                            planner, stage_idx, len(ordered_goals), stuck_reason, elapsed
                        )
            else:
                if path_index < len(flat_path):
                    fs = flat_path[path_index]
                    hit_now, hit_idx = check_collision_with_index(
                        fs[0], fs[1], fs[2], outer_poly, real_holes, None, t_lookahead=0.0
                    )
                    if hit_now:
                        is_stuck = True
                        stuck_reason = f"CRASH (hit_idx={hit_idx})"
                        print(f"💥 VA CHẠM ở Stage {stage_idx + 1} tại ({fs[0]:.2f}, {fs[1]:.2f}), hit_idx={hit_idx}")
                    else:
                        current_state = (fs[0], fs[1], fs[2])
                        path_history.append((fs[0], fs[1]))
                        path_index += 1
                else:
                    if stage_idx < len(ordered_goals) - 1:
                        stage_idx += 1
                        print(f"🏁 Xong chặng {stage_idx}! Bắt đầu chặng {stage_idx + 1}/{len(ordered_goals)}...")
                        planner = build_mcpp_stage(
                            current_state, ordered_goals[stage_idx], outer_poly, planner_holes, bounds
                        )
                        stage_t0 = time.time()
                        last_log_t = stage_t0
                        is_planning = True
                        planned_path.clear()
                        flat_path.clear()
                        path_index = 0
                    else:
                        is_finished = True
                        print(f"🏆 HOÀN THÀNH TOÀN BỘ {TARGET_MAP} KHÔNG BỊ KẸT!")

        # --- VẼ HIỆN TRƯỜNG DEBUG ---
        screen.fill(WHITE)
        pygame.draw.polygon(screen, (50, 50, 50), [to_scr(p) for p in outer_poly], 2)

        for i, h in enumerate(real_holes):
            pygame.draw.polygon(screen, RED if i in known_indices else GHOST_GRAY, [to_scr(p) for p in h])

        pygame.draw.circle(screen, (200, 230, 255), to_scr(current_state[:2]), int(SENSOR_RADIUS * scale), 1)

        if planner and planner.waypoints and len(planner.waypoints) > 1:
            pygame.draw.lines(screen, (255, 165, 0), False, [to_scr(wp[:2]) for wp in planner.waypoints], 2)

        # Vẽ toàn bộ cây MCPP (xanh nhạt)
        if planner:
            for node in planner.node_list:
                if node.parent_node:
                    pygame.draw.line(
                        screen,
                        (180, 190, 255),
                        to_scr(node.parent_node.state[:2]),
                        to_scr(node.state[:2]),
                        1,
                    )

        # Nếu kẹt, vẽ đậm node gần đích nhất (vòng xanh lá) & đường RS thử nghiệm (nét hồng)
        if is_stuck and debug_best_node is not None:
            pygame.draw.circle(screen, (0, 180, 0), to_scr(debug_best_node.state[:2]), 6, 2)
            if debug_rs_path and len(debug_rs_path.x) > 1:
                pts = [to_scr((px, py)) for px, py in zip(debug_rs_path.x, debug_rs_path.y)]
                pygame.draw.lines(screen, (255, 0, 255), False, pts, 2)

        if not is_planning and planned_path:
            for seg in planned_path:
                pts = seg["points"]
                if len(pts) > 1:
                    col = DUBINS_COLOR if seg.get("is_dubins") else (REVERSE_COLOR if seg.get("direction") == -1 else GREEN)
                    pygame.draw.lines(screen, col, False, [to_scr((p[0], p[1])) for p in pts], 2)

        if len(path_history) > 1:
            pygame.draw.lines(screen, BLACK, False, [to_scr(p) for p in path_history], 1)

        for i, g in enumerate(ordered_goals):
            g_scr = to_scr((g[0], g[1]))
            col = (150, 150, 150) if i < stage_idx else BLUE
            pygame.draw.circle(screen, col, g_scr, int(GOAL_RADIUS * scale))
            gx_end = g[0] + 6.0 * math.cos(g[2])
            gy_end = g[1] + 6.0 * math.sin(g[2])
            pygame.draw.line(screen, RED, g_scr, to_scr((gx_end, gy_end)), 2)
            screen.blit(font.render(str(i + 1), True, WHITE), (g_scr[0] - 4, g_scr[1] - 7))

        corners = [to_scr(p) for p in get_car_corners(*current_state)]
        pygame.draw.polygon(screen, CAR_COLOR, corners)
        pygame.draw.polygon(screen, BLACK, corners, 1)

        status_line = (
            f"STUCK: {stuck_reason}" if is_stuck
            else ("FINISHED" if is_finished else f"Stage {stage_idx + 1}/{len(ordered_goals)} | {'PLANNING' if is_planning else 'MOVING'}")
        )
        screen.blit(font.render(f"DEBUG MCPP_Original | {TARGET_MAP} | Nodes: {len(planner.node_list)}", True, BLUE), (10, 10))
        screen.blit(font.render(status_line, True, RED if is_stuck else GREEN), (10, 30))
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()