import csv
import glob
import json
import math
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import pygame

from config import (
    BLACK,
    BLUE,
    CAR_COLOR,
    CAR_L,
    CAR_WIDTH,
    DATASET_DIR,
    DUBINS_COLOR,
    DYN_COLOR,
    FPS,
    GHOST_GRAY,
    GOAL_RADIUS,
    GREEN,
    LOOKAHEAD_STEPS,
    RED,
    RESULT_DIR,
    REVERSE_COLOR,
    SENSOR_RADIUS,
    VELOCITY_MAX,
    WHITE,
    WINDOW_SIZE,
)
from core_math import (
    dist,
    get_car_corners,
    point_in_polygon,
    point_to_segment_dist,
)
from energy_tracker import EnergyTracker
from environment import check_collision_with_index, load_data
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

# =====================================================================
# [BENCHMARK-1] CẤU HÌNH CHẠY BENCHMARK & CHẾ ĐỘ CHẠY BÙ MAP KẸT
# =====================================================================
ALGO_MODES = [
    "MCPP_Original",
    "RRT_Original",
    "MS-BI-RRT*",
    "RRT*",
    "BI-RRT*",
    "APF-RRT*",
    "BI-APF-RRT*",
]

SCENARIO_FILE = "scenarios_ac300.json"

AUTO_BENCHMARK = True                       # True: chạy tự động | False: chạy thủ công
PATCH_MODE = True                           # True: giữ kết quả cũ, chỉ chạy lại & thế các cặp (Algo, Map) bên dưới
                                            # False: xóa trắng file CSV cũ và chạy lại từ đầu

# Chỉ có tác dụng khi AUTO_BENCHMARK = True (để None để chạy tất cả)
TARGET_ALGOS = ["MCPP_Original"]            # Ví dụ: ["MCPP_Original", "MS-BI-RRT*"] hoặc None
TARGET_MAPS = ["AC12_0011"]                 # Ví dụ: ["AC12_0002", "AC12_0011"] hoặc None

NUM_RUNS_PER_ALGO = 10                      # Số lượt chạy mỗi map cho từng thuật toán
BENCHMARK_FAST_MODE = True                  # Bỏ khóa FPS để chạy benchmark nhanh
DRAW_EVERY_N_FRAMES = 5                     # Vẽ lại màn hình mỗi N frame khi chạy nhanh

# =====================================================================
# [BENCHMARK-2] NGƯỠNG CHỐNG TREO / ĐƠ & ĐƯỜNG DẪN FILE KẾT QUẢ
# =====================================================================
MAX_PLAN_TIME_PER_STAGE = 15.0              # Quá 15s chưa tìm được đường 1 chặng -> TIMEOUT
MAX_RUN_TIME = 90.0                         # Quá 90s cho 1 lượt chạy toàn map -> TIMEOUT
MAX_PLANNER_NODES = 6000                    # Vượt quá 6000 node chưa ra đường -> HANG_NODE_LIMIT
MAX_CONSECUTIVE_HANGS_TO_SKIP_MAP = 3       # Treo liên tiếp 3 lượt trên 1 map -> bỏ qua map đó
MAX_CONSECUTIVE_HANG_MAPS_TO_SKIP_ALGO = 3  # Treo liên tiếp 3 map -> bỏ qua thuật toán đó

HANG_STATUSES = ("TIMEOUT", "HANG_NODE_LIMIT", "HANG_EXHAUSTED")

DETAIL_CSV = os.path.join(RESULT_DIR, "Benchmark_Chi_Tiet_10Runs.csv")
SUMMARY_CSV = os.path.join(RESULT_DIR, "Benchmark_Tong_Hop_Summary.csv")
ENERGY_CSV = os.path.join(RESULT_DIR, "Bao_Cao_Nang_Luong_Tong_Hop.csv")
HANG_NOTE_FILE = os.path.join(RESULT_DIR, "Benchmark_Hang_Notes.txt")

DETAIL_HEADERS = [
    "Tên Bản Đồ",
    "Thuật Toán",
    "Lượt Chạy",
    "Trạng Thái",
    "Thành Công An Toàn",
    "Thời Gian (s)",
    "Vật Cản Phát Hiện",
    "Số Lần Replan",
    "Tổng Quãng Đường (px)",
    "Quãng Đường Thẳng (px)",
    "Quãng Đường Cua/Rẽ (px)",
    "Năng Lượng Đi Thẳng (EU)",
    "Năng Lượng Cua/Rẽ (EU)",
    "Số Lần Đảo Chiều",
    "Năng Lượng Đảo Chiều (EU)",
    "Tổng Năng Lượng Tiêu Thụ (EU)",
    "Hàm Phạt Độ Mượt (rad^2)",
    "Góc Rẽ Gắt Nhất (độ)",
    "Điểm Độ Mượt Trung Bình F_S (rad)",
    "Độ An Toàn Tối Thiểu d_min",
    "Độ An Toàn Trung Bình d_avg",
]


# ==========================================
# HÀM ĐO ĐỘ AN TOÀN THỰC TẾ d_true(t)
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


def compute_true_clearance(x, y, yaw, outer_poly, real_holes, dyn_obstacles):
    """
    Tính d_true(t): khoảng cách thực tế ngắn nhất từ khung thân xe OBB tới toàn bộ
    vật cản sự thật (tĩnh + ẩn + động + tường bao bản đồ). Trả về 0.0 nếu va chạm.
    """
    hit_now, _ = check_collision_with_index(
        x, y, yaw, outer_poly, real_holes, dyn_obstacles, t_lookahead=0.0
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

    if dyn_obstacles:
        for obs in dyn_obstacles:
            d_center = min(
                point_to_segment_dist(
                    obs.x,
                    obs.y,
                    car_corners[i][0],
                    car_corners[i][1],
                    car_corners[(i + 1) % 4][0],
                    car_corners[(i + 1) % 4][1],
                )
                for i in range(4)
            )
            d_obs = max(0.0, d_center - obs.radius)
            if d_obs < min_dist:
                min_dist = d_obs

    return min_dist if min_dist != float("inf") else 0.0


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


# =====================================================================
# [BENCHMARK-3] HÀM ĐỌC / GỘP / GHI ĐÈ LOG BENCHMARK CSV & GHI CHÚ TREO
# =====================================================================
def _dict_row_to_record(r):
    return {
        "Map": r["Tên Bản Đồ"],
        "Algorithm": r["Thuật Toán"],
        "Run_ID": int(r["Lượt Chạy"]),
        "Status": r["Trạng Thái"],
        "Is_Safe_Success": int(r["Thành Công An Toàn"]),
        "duration_s": float(r["Thời Gian (s)"]),
        "obstacle_detections": int(r["Vật Cản Phát Hiện"]),
        "replan_count": int(r["Số Lần Replan"]),
        "total_dist_px": float(r["Tổng Quãng Đường (px)"]),
        "straight_dist_px": float(r["Quãng Đường Thẳng (px)"]),
        "turn_dist_px": float(r["Quãng Đường Cua/Rẽ (px)"]),
        "energy_straight_eu": float(r["Năng Lượng Đi Thẳng (EU)"]),
        "energy_turn_eu": float(r["Năng Lượng Cua/Rẽ (EU)"]),
        "reverse_switches": int(r["Số Lần Đảo Chiều"]),
        "energy_switch_eu": float(r["Năng Lượng Đảo Chiều (EU)"]),
        "total_energy_eu": float(r["Tổng Năng Lượng Tiêu Thụ (EU)"]),
        "smoothness_penalty": float(r["Hàm Phạt Độ Mượt (rad^2)"]),
        "max_turn_deg": float(r["Góc Rẽ Gắt Nhất (độ)"]),
        "fs_score_rad": float(r["Điểm Độ Mượt Trung Bình F_S (rad)"]),
        "d_min_true": float(r["Độ An Toàn Tối Thiểu d_min"]),
        "d_avg_true": float(r["Độ An Toàn Trung Bình d_avg"]),
    }


def init_benchmark_logs(active_algos, active_map_names):
    """
    Khởi tạo file CSV.
    Nếu PATCH_MODE = True và đã có dữ liệu cũ: giữ lại toàn bộ dữ liệu cũ NGOẠI TRỪ
    các cặp (Thuật toán, Bản đồ) sắp chạy lại để thế kết quả mới vào.
    """
    os.makedirs(RESULT_DIR, exist_ok=True)
    kept_records = []
    patch_pairs = {(a, m) for a in active_algos for m in active_map_names}

    if PATCH_MODE and os.path.exists(DETAIL_CSV):
        kept_raw_rows = []
        removed_count = 0
        with open(DETAIL_CSV, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pair = (row.get("Thuật Toán", ""), row.get("Tên Bản Đồ", ""))
                if pair in patch_pairs:
                    removed_count += 1
                    continue
                kept_raw_rows.append(row)
                try:
                    kept_records.append(_dict_row_to_record(row))
                except (KeyError, ValueError):
                    continue

        with open(DETAIL_CSV, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=DETAIL_HEADERS)
            writer.writeheader()
            writer.writerows(kept_raw_rows)

        # Đồng bộ dọn các dòng cũ tương ứng trong Bao_Cao_Nang_Luong_Tong_Hop.csv
        if os.path.exists(ENERGY_CSV):
            prefixes = tuple(
                f"{a.replace('*', 'Star')}_{m}_Run" for a, m in patch_pairs
            )
            with open(ENERGY_CSV, "r", newline="", encoding="utf-8-sig") as f:
                energy_rows = list(csv.reader(f))
            if energy_rows:
                header, body = energy_rows[0], energy_rows[1:]
                kept_body = [r for r in body if r and not r[0].startswith(prefixes)]
                with open(ENERGY_CSV, "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.writer(f)
                    w.writerow(header)
                    w.writerows(kept_body)

        print(
            f"🔁 PATCH MODE: Giữ {len(kept_records)} dòng cũ, đã xóa {removed_count} dòng cũ "
            f"của {len(patch_pairs)} cặp (Algo, Map) để chạy bù và thế kết quả mới."
        )
        with open(HANG_NOTE_FILE, "a", encoding="utf-8") as f:
            f.write(
                f"\n=== CHẠY BÙ (PATCH MODE) ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) "
                f"| Algos={active_algos} | Maps={active_map_names} ===\n"
            )
    else:
        with open(DETAIL_CSV, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(DETAIL_HEADERS)
        with open(HANG_NOTE_FILE, "w", encoding="utf-8") as f:
            f.write(
                f"=== GHI CHÚ CÁC THUẬT TOÁN BỊ TREO / ĐƠ ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')}) ===\n"
            )

    return kept_records


def log_hang_note(message):
    os.makedirs(RESULT_DIR, exist_ok=True)
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {message}"
    print(f"📝 {line}")
    with open(HANG_NOTE_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def append_detail_csv(row):
    with open(DETAIL_CSV, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            row["Map"],
            row["Algorithm"],
            row["Run_ID"],
            row["Status"],
            row["Is_Safe_Success"],
            f"{row['duration_s']:.2f}",
            row["obstacle_detections"],
            row["replan_count"],
            f"{row['total_dist_px']:.2f}",
            f"{row['straight_dist_px']:.2f}",
            f"{row['turn_dist_px']:.2f}",
            f"{row['energy_straight_eu']:.2f}",
            f"{row['energy_turn_eu']:.2f}",
            row["reverse_switches"],
            f"{row['energy_switch_eu']:.2f}",
            f"{row['total_energy_eu']:.2f}",
            f"{row['smoothness_penalty']:.4f}",
            f"{row['max_turn_deg']:.2f}",
            f"{row['fs_score_rad']:.6f}",
            f"{row['d_min_true']:.3f}",
            f"{row['d_avg_true']:.3f}",
        ])


def export_summary_csv(all_records):
    """Tổng hợp các chỉ số đánh giá chính + độ an toàn trung bình theo (Thuật toán, Bản đồ)."""
    grouped = {}
    for rec in all_records:
        grouped.setdefault((rec["Algorithm"], rec["Map"]), []).append(rec)

    # Sắp xếp gọn theo thứ tự ALGO_MODES rồi theo tên Map
    algo_rank = {name: i for i, name in enumerate(ALGO_MODES)}
    sorted_keys = sorted(grouped.keys(), key=lambda k: (algo_rank.get(k[0], 99), k[1]))

    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Thuật Toán",
            "Tên Bản Đồ",
            "Tổng Số Lượt",
            "Số Lượt An Toàn",
            "Số Lượt Treo/Đơ",
            "Tỷ Lệ An Toàn SR (%)",
            "Thời Gian (s)",
            "Tổng Quãng Đường (px)",
            "Tổng Năng Lượng Tiêu Thụ (EU)",
            "Hàm Phạt Độ Mượt (rad^2)",
            "Độ An Toàn Tối Thiểu d_min",
            "Độ An Toàn Trung Bình d_avg",
        ])
        for algo, map_name in sorted_keys:
            rows = grouped[(algo, map_name)]
            total = len(rows)
            safe_rows = [r for r in rows if r["Is_Safe_Success"] == 1]
            hang_rows = [r for r in rows if r["Status"] in HANG_STATUSES]
            n_safe = len(safe_rows)
            sr = (n_safe / total * 100.0) if total > 0 else 0.0

            if n_safe > 0:
                avg_time = sum(r["duration_s"] for r in safe_rows) / n_safe
                avg_dist = sum(r["total_dist_px"] for r in safe_rows) / n_safe
                avg_energy = sum(r["total_energy_eu"] for r in safe_rows) / n_safe
                avg_smooth = sum(r["smoothness_penalty"] for r in safe_rows) / n_safe
                avg_dmin = sum(r["d_min_true"] for r in safe_rows) / n_safe
                avg_davg = sum(r["d_avg_true"] for r in safe_rows) / n_safe
            else:
                avg_time = avg_dist = avg_energy = avg_smooth = avg_dmin = avg_davg = 0.0

            writer.writerow([
                algo,
                map_name,
                total,
                n_safe,
                len(hang_rows),
                f"{sr:.1f}",
                f"{avg_time:.2f}",
                f"{avg_dist:.2f}",
                f"{avg_energy:.2f}",
                f"{avg_smooth:.4f}",
                f"{avg_dmin:.3f}",
                f"{avg_davg:.3f}",
            ])

    print(f"📊 Đã cập nhật bảng tổng hợp Benchmark tại: {SUMMARY_CSV}")


# ==========================================
# HÀM TIỆN ÍCH KỊCH BẢN & TẠO PLANNER
# ==========================================
def load_scenarios():
    if os.path.exists(SCENARIO_FILE):
        try:
            with open(SCENARIO_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def create_planner(algo_mode, start_state, target_xy, goal_yaw, outer_poly, planner_holes_geom, bounds, waypoints):
    # Chỉ MCPP_Original mới dùng đường dẫn xương sống A* (waypoints)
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
# CHƯƠNG TRÌNH CHÍNH
# ==========================================
def main():
    pygame.init()
    os.makedirs(RESULT_DIR, exist_ok=True)
    screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
    pygame.display.set_caption("TG-KMCPP Benchmark & Stage-by-Stage Planning")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Consolas", 15)

    all_map_folders = sorted(glob.glob(os.path.join(DATASET_DIR, "AC12_*")))
    all_benchmark_records = []

    if AUTO_BENCHMARK:
        saved_scenarios = load_scenarios()
        active_algos = [a for a in ALGO_MODES if TARGET_ALGOS is None or a in TARGET_ALGOS]
        map_folders = [
            f for f in all_map_folders
            if os.path.basename(f) in saved_scenarios
            and (TARGET_MAPS is None or os.path.basename(f) in TARGET_MAPS)
        ]

        if not active_algos or not map_folders:
            print("❌ Không tìm thấy thuật toán hoặc bản đồ nào khớp với TARGET_ALGOS / TARGET_MAPS!")
            pygame.quit()
            sys.exit(1)

        active_map_names = [os.path.basename(f) for f in map_folders]
        total_jobs = len(active_algos) * len(map_folders) * NUM_RUNS_PER_ALGO
        print(
            f"🚀 AUTO BENCHMARK ({'PATCH MODE' if PATCH_MODE else 'FULL MODE'}):\n"
            f"   Thuật toán ({len(active_algos)}): {active_algos}\n"
            f"   Bản đồ ({len(map_folders)}): {active_map_names}\n"
            f"   Tổng lượt chạy: {total_jobs}"
        )
        all_benchmark_records = init_benchmark_logs(active_algos, active_map_names)
    else:
        active_algos = ALGO_MODES
        map_folders = all_map_folders

    algo_idx = 0
    current_map_idx = 0
    current_run_idx = 1
    algo_mode = active_algos[algo_idx]
    consecutive_hangs_for_algo = 0
    consecutive_hang_maps = 0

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
    dyn_obstacles = []

    multi_goals = []
    ordered_goals = []
    current_stage_idx = 0

    sim_report = None
    drag_start_world = None

    click_step = 0
    is_planning = False
    is_crashed = False
    is_finished_all = False
    scale = 1.0
    frame_counter = 0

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
        return os.path.basename(map_folders[current_map_idx]) if map_folders else "Dummy_Map"

    def get_map_bounds():
        if not outer_poly:
            return [0.0, 700.0, 0.0, 700.0]
        mx = max(max(p[0] for p in outer_poly), max(p[1] for p in outer_poly))
        return [0.0, mx, 0.0, mx]

    def save_current_scenario():
        if click_step < 1 or not multi_goals:
            print("⚠️ Chưa có đủ Start và Goals để lưu kịch bản!")
            return
        map_key = get_current_map_key()
        data = load_scenarios()
        data[map_key] = {
            "start": [
                round(current_state[0], 2),
                round(current_state[1], 2),
                round(current_state[2], 4),
            ],
            "goals": [
                [
                    round(g[0], 2),
                    round(g[1], 2),
                    round(g[2] if len(g) >= 3 and g[2] is not None else 0.0, 4),
                ]
                for g in multi_goals
            ],
        }
        with open(SCENARIO_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
        print(f"💾 Đã lưu kịch bản cho [{map_key}] vào {SCENARIO_FILE}")

    def plan_next_stage(start_state, target_goal):
        nonlocal stage_plan_start_time
        stage_plan_start_time = time.time()

        bounds = get_map_bounds()
        target_xy = (target_goal[0], target_goal[1])
        has_custom_yaw = len(target_goal) >= 3 and target_goal[2] is not None

        waypoints = None
        # CHỈ chạy tìm đường xương sống A* (màu vàng) cho thuật toán MCPP_Original
        if algo_mode == "MCPP_Original":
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
                start_state[:2], target_xy, bounds, get_clearance_for_astar, grid_res=2.0
            )

        if has_custom_yaw:
            goal_yaw = target_goal[2]
        elif waypoints and len(waypoints) >= 2:
            goal_yaw = math.atan2(
                waypoints[-1][1] - waypoints[-2][1], waypoints[-1][0] - waypoints[-2][0]
            )
        else:
            goal_yaw = math.atan2(target_xy[1] - start_state[1], target_xy[0] - start_state[0])

        return create_planner(
            algo_mode, start_state, target_xy, goal_yaw, outer_poly, planner_holes_geom, bounds, waypoints
        )

    # [BENCHMARK-4] Trả về True nếu Radar thực sự phát hiện vật cản ẩn mới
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

    def reset_sim(new_map=False):
        nonlocal outer_poly, real_holes, current_state, known_hole_indices, planner_holes_geom
        nonlocal planner, planned_path, flat_planned_path, path_index, is_planning, scale
        nonlocal path_history, click_step, dyn_obstacles, is_crashed, multi_goals, ordered_goals
        nonlocal current_stage_idx, is_finished_all, sim_report, drag_start_world
        nonlocal d_true_history, run_start_wall_time, stage_plan_start_time

        if AUTO_BENCHMARK:
            seed_val = 1000 + current_run_idx
            random.seed(seed_val)
            np.random.seed(seed_val)

        sim_report = EnergyTracker()
        drag_start_world = None
        d_true_history = []
        run_start_wall_time = time.time()
        stage_plan_start_time = time.time()

        use_dummy = True
        if map_folders:
            folder = map_folders[current_map_idx]
            if new_map:
                print(
                    f"\n🗺️ [{algo_mode}] Map {current_map_idx + 1}/{len(map_folders)}: {os.path.basename(folder)}"
                )
            outer_poly, real_holes = load_data(folder)
            if outer_poly:
                use_dummy = False

        if use_dummy:
            outer_poly = [(0, 0), (WINDOW_SIZE, 0), (WINDOW_SIZE, WINDOW_SIZE), (0, WINDOW_SIZE)]
            real_holes = [[(300, 300), (500, 300), (500, 500), (300, 500)]]

        bounds = get_map_bounds()
        scale = (WINDOW_SIZE - 80) / bounds[1]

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
            dyn_obstacles.clear()

        map_key = get_current_map_key()
        scenarios = load_scenarios()
        if map_key in scenarios:
            sc = scenarios[map_key]
            current_state = tuple(sc["start"])
            multi_goals.extend(tuple(g) for g in sc["goals"])

            scan_radar_at(current_state[0], current_state[1])

            sim_report.add_waypoint(current_state[0], current_state[1], current_state[2], direction=None)
            d_true_history.append(
                compute_true_clearance(
                    current_state[0], current_state[1], current_state[2], outer_poly, real_holes, dyn_obstacles
                )
            )

            ordered_goals.extend(amugopia_sabo_ordering((current_state[0], current_state[1]), multi_goals))
            current_stage_idx = 0
            click_step = 2
            is_planning = True
            planner = plan_next_stage(current_state, ordered_goals[current_stage_idx])

    def advance_to_next_algorithm():
        nonlocal algo_idx, algo_mode, current_map_idx, current_run_idx
        nonlocal consecutive_hangs_for_algo, consecutive_hang_maps, running

        export_summary_csv(all_benchmark_records)
        if algo_idx < len(active_algos) - 1:
            algo_idx += 1
            algo_mode = active_algos[algo_idx]
            current_map_idx = 0
            current_run_idx = 1
            consecutive_hangs_for_algo = 0
            consecutive_hang_maps = 0
            print(f"\n==================== CHUYỂN SANG THUẬT TOÁN: {algo_mode} ====================")
            reset_sim(new_map=True)
        else:
            print("\n🎉 HOÀN TẤT BENCHMARK VÀ ĐÃ CẬP NHẬT BẢNG TỔNG HỢP!")
            running = False

    def finalize_run_and_advance(status_str):
        nonlocal current_run_idx, current_map_idx, consecutive_hangs_for_algo, consecutive_hang_maps

        elapsed = time.time() - run_start_wall_time
        m = sim_report.get_metrics(duration=elapsed) if sim_report else EnergyTracker().get_metrics(duration=elapsed)
        d_min_true = min(d_true_history) if d_true_history else 0.0
        d_avg_true = (sum(d_true_history) / len(d_true_history)) if d_true_history else 0.0
        is_safe_success = 1 if (status_str == "SUCCESS" and not is_crashed and d_min_true > 1e-6) else 0

        map_name = get_current_map_key()
        record = {
            "Map": map_name,
            "Algorithm": algo_mode,
            "Run_ID": current_run_idx,
            "Status": status_str,
            "Is_Safe_Success": is_safe_success,
            "d_min_true": d_min_true,
            "d_avg_true": d_avg_true,
            **m,
        }
        all_benchmark_records.append(record)
        append_detail_csv(record)

        print(
            f"📌 [{algo_mode:13s} | {map_name} | Run {current_run_idx:2d}/{NUM_RUNS_PER_ALGO}] "
            f"{status_str:15s} | Safe={is_safe_success} | t={m['duration_s']:5.1f}s | "
            f"L={m['total_dist_px']:6.1f}px | E={m['total_energy_eu']:6.1f} | "
            f"Smooth={m['smoothness_penalty']:6.2f} | d_min={d_min_true:4.2f} | d_avg={d_avg_true:4.2f}"
        )

        if sim_report and status_str == "SUCCESS":
            safe_algo_name = algo_mode.replace("*", "Star")
            sim_report.export_csv(
                map_name=f"{safe_algo_name}_{map_name}_Run{current_run_idx}",
                filename=ENERGY_CSV,
                duration=elapsed,
            )

        if status_str in HANG_STATUSES:
            consecutive_hangs_for_algo += 1
            n_nodes = get_planner_node_count(planner)
            log_hang_note(
                f"HANG ({status_str}) | Algo={algo_mode} | Map={map_name} | Run={current_run_idx}/{NUM_RUNS_PER_ALGO} "
                f"| Stage={current_stage_idx + 1}/{len(ordered_goals)} | Nodes={n_nodes} | t={elapsed:.1f}s"
            )
            if consecutive_hangs_for_algo >= MAX_CONSECUTIVE_HANGS_TO_SKIP_MAP:
                consecutive_hangs_for_algo = 0
                consecutive_hang_maps += 1
                log_hang_note(
                    f"SKIP MAP -> {algo_mode} treo/đơ liên tiếp {MAX_CONSECUTIVE_HANGS_TO_SKIP_MAP} lần "
                    f"trên {map_name}. Chuyển sang map kế tiếp!"
                )
                if consecutive_hang_maps >= MAX_CONSECUTIVE_HANG_MAPS_TO_SKIP_ALGO:
                    log_hang_note(
                        f"SKIP ALGO -> {algo_mode} treo/đơ liên tiếp trên {consecutive_hang_maps} map. "
                        f"Tự động chuyển sang thuật toán tiếp theo!"
                    )
                    advance_to_next_algorithm()
                elif current_map_idx < len(map_folders) - 1:
                    current_run_idx = 1
                    current_map_idx += 1
                    export_summary_csv(all_benchmark_records)
                    reset_sim(new_map=True)
                else:
                    advance_to_next_algorithm()
                return
        else:
            consecutive_hangs_for_algo = 0
            consecutive_hang_maps = 0

        if current_run_idx < NUM_RUNS_PER_ALGO:
            current_run_idx += 1
            reset_sim(new_map=False)
        elif current_map_idx < len(map_folders) - 1:
            current_run_idx = 1
            current_map_idx += 1
            consecutive_hangs_for_algo = 0
            export_summary_csv(all_benchmark_records)
            reset_sim(new_map=True)
        else:
            advance_to_next_algorithm()

    reset_sim(new_map=True)
    running = True

    while running:
        if not (AUTO_BENCHMARK and BENCHMARK_FAST_MODE):
            clock.tick(FPS)

        frame_counter += 1
        dt_frame = 1.0 / FPS
        bounds = get_map_bounds()
        safe_car_radius = math.hypot(CAR_L * 0.5 + 1.0, CAR_WIDTH * 0.5)

        is_stage_finished = False
        path_planning_failed = False
        dynamic_obstacle_incoming = False

        # --- 1. KIỂM TRA TREO / TIMEOUT / HẾT NHÁNH / VƯỢT NGƯỠNG NODE ---
        if AUTO_BENCHMARK and click_step == 2 and not is_finished_all and not is_crashed:
            now_t = time.time()
            if is_planning and getattr(planner, "exhausted", False):
                finalize_run_and_advance("HANG_EXHAUSTED")
                continue
            if (is_planning and (now_t - stage_plan_start_time) > MAX_PLAN_TIME_PER_STAGE) or (
                (now_t - run_start_wall_time) > MAX_RUN_TIME
            ):
                finalize_run_and_advance("TIMEOUT")
                continue
            if is_planning and get_planner_node_count(planner) >= MAX_PLANNER_NODES:
                finalize_run_and_advance("HANG_NODE_LIMIT")
                continue

        # --- 2. KIỂM TRA VỀ ĐÍCH CHẶNG ---
        if click_step == 2 and not is_planning and not is_finished_all:
            if flat_planned_path and path_index >= len(flat_planned_path):
                current_target = ordered_goals[current_stage_idx]
                if math.hypot(current_state[0] - current_target[0], current_state[1] - current_target[1]) < 60.0:
                    is_stage_finished = True
                else:
                    path_planning_failed = True

        # --- 3. KIỂM TRA VA CHẠM THỰC TẾ ---
        if click_step >= 1 and not is_stage_finished and not is_crashed:
            hit_now, _ = check_collision_with_index(
                current_state[0], current_state[1], current_state[2], outer_poly, real_holes, dyn_obstacles, t_lookahead=0.0
            )
            if hit_now:
                is_crashed = True
                d_true_history.append(0.0)
                if AUTO_BENCHMARK:
                    finalize_run_and_advance("CRASH")
                    continue
                print("💥 CRASH DETECTED!")

        # --- 4. CẬP NHẬT VẬT CẢN ĐỘNG & RADAR ---
        for obs in dyn_obstacles:
            active_robot_state = current_state if (click_step >= 1 and not is_stage_finished) else None
            active_goal_pos = (
                ordered_goals[current_stage_idx][:2]
                if (click_step >= 2 and current_stage_idx < len(ordered_goals))
                else None
            )
            obs.move(dt_frame, bounds, outer_poly, real_holes, active_robot_state, safe_car_radius, active_goal_pos, GOAL_RADIUS)

        visible_dyn_obs = []
        new_obstacle_discovered = False
        if click_step >= 1 and not is_stage_finished and not is_crashed:
            rx, ry = current_state[0], current_state[1]
            for obs in dyn_obstacles:
                if math.hypot(obs.x - rx, obs.y - ry) <= (SENSOR_RADIUS + obs.radius):
                    visible_dyn_obs.append(obs)
            new_obstacle_discovered = scan_radar_at(rx, ry)

        # --- 5. KIỂM TRA LỘ TRÌNH BỊ CHẶN & RE-PLAN (CHỈ KHI CÓ VẬT CẢN MỚI) ---
        if new_obstacle_discovered and click_step >= 2 and not is_planning and not is_crashed and not is_finished_all:
            if flat_planned_path and path_index < len(flat_planned_path):
                path_is_blocked = False
                for i in range(path_index, len(flat_planned_path)):
                    pt = flat_planned_path[i]
                    yaw = pt[2] if len(pt) > 2 else current_state[2]
                    hit, _ = check_collision_with_index(pt[0], pt[1], yaw, outer_poly, planner_holes_geom, None)
                    if hit:
                        path_is_blocked = True
                        break

                if path_is_blocked:
                    if sim_report:
                        sim_report.add_obstacle()
                        sim_report.add_replan()
                    is_planning = True
                    planned_path.clear()
                    flat_planned_path.clear()
                    path_index = 0
                    planner = plan_next_stage(current_state, ordered_goals[current_stage_idx])

        # --- 6. NÉ VẬT CẢN ĐỘNG KHẨN CẤP ---
        emergency_override = False
        if click_step >= 1 and not is_stage_finished and not is_crashed and visible_dyn_obs:
            hit, h_idx = check_collision_with_index(
                current_state[0], current_state[1], current_state[2], outer_poly, real_holes, visible_dyn_obs, t_lookahead=0.8
            )
            if hit and h_idx == -3:
                emergency_override = True

        if emergency_override:
            rev_dist = VELOCITY_MAX * dt_frame * 1.5
            nx = current_state[0] - rev_dist * math.cos(current_state[2])
            ny = current_state[1] - rev_dist * math.sin(current_state[2])
            w_hit, _ = check_collision_with_index(nx, ny, current_state[2], outer_poly, real_holes, None)
            if not w_hit:
                current_state = (nx, ny, current_state[2])
                if sim_report:
                    sim_report.add_waypoint(nx, ny, current_state[2], direction=-1)
                d_true_history.append(
                    compute_true_clearance(nx, ny, current_state[2], outer_poly, real_holes, dyn_obstacles)
                )
                if not path_history or dist(path_history[-1], (nx, ny)) > 0.5:
                    path_history.append((nx, ny))
            if click_step == 2:
                if sim_report:
                    sim_report.add_replan()
                is_planning = True
                planned_path.clear()
                flat_planned_path.clear()
                path_index = 0
                planner = plan_next_stage(current_state, ordered_goals[current_stage_idx])

        # --- 7. SỰ KIỆN BÀN PHÍM / CHUỘT ---
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                if AUTO_BENCHMARK and all_benchmark_records:
                    export_summary_csv(all_benchmark_records)
                running = False
            elif not AUTO_BENCHMARK and event.type == pygame.KEYDOWN:
                if event.key == pygame.K_n and map_folders:
                    current_map_idx = (current_map_idx + 1) % len(map_folders)
                    reset_sim(True)
                elif event.key == pygame.K_r:
                    reset_sim(False)
                elif event.key == pygame.K_s:
                    save_current_scenario()
                elif event.key == pygame.K_c:
                    map_key = get_current_map_key()
                    data = load_scenarios()
                    if map_key in data:
                        del data[map_key]
                        with open(SCENARIO_FILE, "w", encoding="utf-8") as f:
                            json.dump(data, f, indent=4, ensure_ascii=False)
                        print(f"🗑️ Đã xóa kịch bản của [{map_key}].")
                    reset_sim(False)
                elif event.key == pygame.K_TAB:
                    algo_idx = (algo_idx + 1) % len(active_algos)
                    algo_mode = active_algos[algo_idx]
                    print(f"🔄 Chuyển thuật toán: {algo_mode}")
                    reset_sim(False)
                elif event.key == pygame.K_RETURN and click_step == 1 and multi_goals:
                    save_current_scenario()
                    click_step = 2
                    scan_radar_at(current_state[0], current_state[1])
                    sim_report.add_waypoint(current_state[0], current_state[1], current_state[2], direction=None)
                    d_true_history.append(
                        compute_true_clearance(
                            current_state[0], current_state[1], current_state[2], outer_poly, real_holes, dyn_obstacles
                        )
                    )
                    ordered_goals.clear()
                    ordered_goals.extend(amugopia_sabo_ordering((current_state[0], current_state[1]), multi_goals))
                    current_stage_idx = 0
                    is_planning = True
                    planner = plan_next_stage(current_state, ordered_goals[current_stage_idx])
            elif not AUTO_BENCHMARK and event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if not is_crashed and click_step in (0, 1):
                    drag_start_world = from_scr(event.pos[0], event.pos[1])
            elif not AUTO_BENCHMARK and event.type == pygame.MOUSEBUTTONUP and event.button == 1:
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

        # --- 8. TÌM ĐƯỜNG & DI CHUYỂN XE ---
        if not emergency_override and not is_crashed:
            if is_planning and click_step == 2:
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

                d_true_history.append(
                    compute_true_clearance(
                        current_state[0], current_state[1], current_state[2], outer_poly, real_holes, dyn_obstacles
                    )
                )

        # --- 9. CHUYỂN CHẶNG HOẶC KẾT THÚC LƯỢT CHẠY ---
        if is_stage_finished and not is_finished_all:
            if current_stage_idx < len(ordered_goals) - 1:
                current_stage_idx += 1
                current_state = (flat_planned_path[-1][0], flat_planned_path[-1][1], flat_planned_path[-1][2])
                planner = plan_next_stage(current_state, ordered_goals[current_stage_idx])
                planned_path.clear()
                flat_planned_path.clear()
                path_index = 0
                is_planning = True
            else:
                is_finished_all = True
                if AUTO_BENCHMARK:
                    finalize_run_and_advance("SUCCESS")
                    continue

                if sim_report:
                    elapsed = time.time() - run_start_wall_time
                    map_name = get_current_map_key()
                    safe_algo = algo_mode.replace("*", "Star")
                    sim_report.export_report(os.path.join(RESULT_DIR, f"Report_{safe_algo}_{map_name}.txt"))
                    sim_report.export_csv(
                        map_name=f"{safe_algo}_{map_name}",
                        filename=ENERGY_CSV,
                        duration=elapsed,
                    )
                if map_folders and current_map_idx < len(map_folders) - 1:
                    pygame.display.flip()
                    pygame.time.delay(1500)
                    current_map_idx += 1
                    reset_sim(new_map=True)

        elif path_planning_failed and not is_crashed:
            rev_dist = VELOCITY_MAX * dt_frame * 3.5
            nx = current_state[0] - rev_dist * math.cos(current_state[2])
            ny = current_state[1] - rev_dist * math.sin(current_state[2])
            w_hit, _ = check_collision_with_index(nx, ny, current_state[2], outer_poly, real_holes, None)
            if not w_hit:
                current_state = (nx, ny, current_state[2])
                if sim_report:
                    sim_report.add_waypoint(nx, ny, current_state[2], direction=-1)
                d_true_history.append(
                    compute_true_clearance(nx, ny, current_state[2], outer_poly, real_holes, dyn_obstacles)
                )
            if sim_report:
                sim_report.add_replan()
            is_planning = True
            planned_path.clear()
            flat_planned_path.clear()
            path_index = 0
            planner = plan_next_stage(current_state, ordered_goals[current_stage_idx])

        # --- 10. VẼ GIAO DIỆN ---
        if AUTO_BENCHMARK and BENCHMARK_FAST_MODE and (frame_counter % DRAW_EVERY_N_FRAMES != 0):
            continue

        if is_crashed:
            ui_status, ui_color = "CRASHED!", BLACK
        elif emergency_override:
            ui_status, ui_color = "DANGER! REVERSING!", RED
        elif click_step == 0:
            ui_status, ui_color = "CLICK & DRAG START POS", BLUE
        elif click_step == 1:
            ui_status, ui_color = "CLICK & DRAG GOALS -> ENTER", BLUE
        elif is_finished_all:
            ui_status, ui_color = "ALL MISSIONS COMPLETE", GREEN
        elif path_planning_failed:
            ui_status, ui_color = "PLAN FAILED! REVERSING...", (255, 140, 0)
        elif is_planning:
            n_nodes = get_planner_node_count(planner)
            ui_status = f"PLANNING STAGE {current_stage_idx + 1}/{len(ordered_goals)} ({n_nodes} nodes)..."
            ui_color = RED
        elif dynamic_obstacle_incoming:
            ui_status, ui_color = "BRAKING...", (255, 140, 0)
        else:
            ui_status, ui_color = f"MOVING TO GOAL {current_stage_idx + 1}", GREEN

        screen.fill(WHITE)
        if outer_poly:
            pygame.draw.polygon(screen, (50, 50, 50), [to_scr(p) for p in outer_poly], 2)

        for i, h in enumerate(real_holes):
            col = RED if i in known_hole_indices else GHOST_GRAY
            pygame.draw.polygon(screen, col, [to_scr(p) for p in h])

        if click_step >= 1 and not is_finished_all and not is_crashed:
            pygame.draw.circle(screen, (200, 230, 255), to_scr(current_state[:2]), int(SENSOR_RADIUS * scale), 1)

        for obs in dyn_obstacles:
            if click_step >= 1 and obs in visible_dyn_obs:
                pygame.draw.circle(screen, DYN_COLOR, to_scr((obs.x, obs.y)), int(obs.radius * scale))
                fut_x = obs.x + obs.vx * 1.5
                fut_y = obs.y + obs.vy * 1.5
                pygame.draw.line(screen, (255, 180, 180), to_scr((obs.x, obs.y)), to_scr((fut_x, fut_y)), 3)
            else:
                pygame.draw.circle(screen, (220, 220, 220), to_scr((obs.x, obs.y)), int(obs.radius * scale))

        # CHỈ vẽ đường waypoint màu vàng cho MCPP_Original
        if algo_mode == "MCPP_Original" and click_step >= 2 and planner and getattr(planner, "waypoints", None):
            wp_scr = [to_scr(wp[:2]) for wp in planner.waypoints]
            if len(wp_scr) > 1:
                pygame.draw.lines(screen, (255, 165, 0), False, wp_scr, 2)

        # Vẽ cây tìm kiếm (tối đa 500 nhánh gần nhất)
        if is_planning and click_step == 2 and not is_crashed and planner:
            trees_to_draw = []
            if hasattr(planner, "node_list"):
                trees_to_draw.append((planner.node_list, (200, 200, 255)))
            if hasattr(planner, "node_list_start"):
                trees_to_draw.append((planner.node_list_start, (170, 210, 255)))
            if hasattr(planner, "node_list_goal"):
                trees_to_draw.append((planner.node_list_goal, (255, 180, 210)))

            for tree, col in trees_to_draw:
                for node in tree[-500:]:
                    parent = getattr(node, "parent", None) or getattr(node, "parent_node", None)
                    if parent:
                        nx, ny = node.state[:2] if hasattr(node, "state") else (node.x, node.y)
                        px, py = parent.state[:2] if hasattr(parent, "state") else (parent.x, parent.y)
                        pygame.draw.line(screen, col, to_scr((px, py)), to_scr((nx, ny)), 1)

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
                screen.blit(text, (g_scr[0] - 5, g_scr[1] - 8))

            draw_car(current_state, BLACK if is_crashed else CAR_COLOR)

        d_cur_min = min(d_true_history) if d_true_history else 0.0
        header = (
            f"Algo {algo_idx + 1}/{len(active_algos)} ({algo_mode}) | "
            f"Map {current_map_idx + 1}/{len(map_folders)} ({get_current_map_key()}) | "
            f"Run {current_run_idx}/{NUM_RUNS_PER_ALGO}"
        )
        screen.blit(font.render(header, True, BLUE), (10, 10))
        screen.blit(font.render(f"Status: {ui_status} | d_min_true: {d_cur_min:.2f}m", True, ui_color), (10, 30))
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()