import csv
import math
import os
from datetime import datetime


class EnergyTracker:
    def __init__(
        self,
        e_straight_per_px=1.0,
        e_turn_per_px=1.0,
        e_turn_per_rad=2.5,
        e_switch=15.0,
        turn_angle_thresh=0.01,
    ):
        # Hằng số năng lượng động học
        self.E_STRAIGHT_PER_PX = e_straight_per_px
        self.E_TURN_PER_PX = e_turn_per_px
        self.E_TURN_PER_RAD = e_turn_per_rad
        self.E_SWITCH = e_switch
        self.TURN_ANGLE_THRESH = turn_angle_thresh  # Ngưỡng góc (rad) phân biệt đi thẳng vs cua/rẽ

        self.n_waypoints = 0
        self.replan_count = 0
        self.obstacle_detections = 0

        # Quãng đường (px)
        self.total_distance = 0.0
        self.straight_distance = 0.0
        self.turn_distance = 0.0

        # Năng lượng (EU) & Đảo chiều
        self.energy_straight = 0.0
        self.energy_turn = 0.0
        self.reverse_switches = 0
        self.energy_switch = 0.0

        # Độ mượt (Smoothness)
        self.smoothness_penalty = 0.0
        self.total_turn_angle = 0.0
        self.max_turn_angle = 0.0
        self.movement_steps = 0

        self.last_pos = None
        self.last_yaw = None
        self.last_direction = None
        self.start_time = datetime.now()

    def add_replan(self):
        self.replan_count += 1

    def add_obstacle(self):
        self.obstacle_detections += 1

    def add_waypoint(self, x, y, yaw, direction=None):
        self.n_waypoints += 1

        if self.last_pos is not None and self.last_yaw is not None:
            dx = x - self.last_pos[0]
            dy = y - self.last_pos[1]
            ds = math.hypot(dx, dy)

            dyaw = math.atan2(math.sin(yaw - self.last_yaw), math.cos(yaw - self.last_yaw))
            dyaw_abs = abs(dyaw)

            if ds > 1e-6 or dyaw_abs > 1e-6:
                self.movement_steps += 1
                self.total_distance += ds

                # Tự suy luận chiều tiến (+1) / lùi (-1) nếu không truyền tham số direction
                if direction is None and ds > 1e-6:
                    dot = dx * math.cos(yaw) + dy * math.sin(yaw)
                    direction = 1 if dot >= 0.0 else -1

                # Đếm số lần đảo chiều số (Tiến <-> Lùi)
                if direction is not None:
                    if self.last_direction is not None and direction != self.last_direction:
                        self.reverse_switches += 1
                        self.energy_switch += self.E_SWITCH
                    self.last_direction = direction

                # Phân loại đi thẳng vs cua/rẽ và cộng dồn năng lượng
                if dyaw_abs <= self.TURN_ANGLE_THRESH:
                    self.straight_distance += ds
                    self.energy_straight += ds * self.E_STRAIGHT_PER_PX
                else:
                    self.turn_distance += ds
                    self.energy_turn += ds * self.E_TURN_PER_PX + dyaw_abs * self.E_TURN_PER_RAD

                # Thống kê độ mượt
                self.smoothness_penalty += dyaw_abs * dyaw_abs
                self.total_turn_angle += dyaw_abs
                if dyaw_abs > self.max_turn_angle:
                    self.max_turn_angle = dyaw_abs

        self.last_pos = (x, y)
        self.last_yaw = yaw

    def get_total_energy(self):
        return self.energy_straight + self.energy_turn + self.energy_switch

    def get_metrics(self, duration=None):
        """Trả về dictionary chứa đầy đủ 15 thông số để dùng chung cho báo cáo và Benchmark."""
        if duration is None:
            duration = (datetime.now() - self.start_time).total_seconds()
        fs_score = (self.total_turn_angle / self.movement_steps) if self.movement_steps > 0 else 0.0

        return {
            "duration_s": duration,
            "obstacle_detections": self.obstacle_detections,
            "replan_count": self.replan_count,
            "total_dist_px": self.total_distance,
            "straight_dist_px": self.straight_distance,
            "turn_dist_px": self.turn_distance,
            "energy_straight_eu": self.energy_straight,
            "energy_turn_eu": self.energy_turn,
            "reverse_switches": self.reverse_switches,
            "energy_switch_eu": self.energy_switch,
            "total_energy_eu": self.get_total_energy(),
            "smoothness_penalty": self.smoothness_penalty,
            "max_turn_deg": math.degrees(self.max_turn_angle),
            "fs_score_rad": fs_score,
        }

    def export_report(self, filename="Results/Energy_Report.txt"):
        m = self.get_metrics()
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w", encoding="utf-8") as f:
            f.write("=" * 55 + "\n")
            f.write(" BÁO CÁO TỔNG HỢP NĂNG LƯỢNG & ĐỘ MƯỢT QUỸ ĐẠO\n")
            f.write("=" * 55 + "\n\n")
            f.write(f"Thời gian chạy: {m['duration_s']:.2f} s\n")
            f.write(f"Vật cản phát hiện: {m['obstacle_detections']}\n")
            f.write(f"Số lần Replan: {m['replan_count']}\n\n")
            f.write("--- 1. QUÃNG ĐƯỜNG (px) ---\n")
            f.write(f"- Tổng quãng đường: {m['total_dist_px']:.2f} px\n")
            f.write(f"- Quãng đường thẳng: {m['straight_dist_px']:.2f} px\n")
            f.write(f"- Quãng đường cua/rẽ: {m['turn_dist_px']:.2f} px\n\n")
            f.write("--- 2. NĂNG LƯỢNG (EU) ---\n")
            f.write(f"- Năng lượng đi thẳng: {m['energy_straight_eu']:.2f} EU\n")
            f.write(f"- Năng lượng cua/rẽ: {m['energy_turn_eu']:.2f} EU\n")
            f.write(f"- Số lần đảo chiều: {m['reverse_switches']}\n")
            f.write(f"- Năng lượng đảo chiều: {m['energy_switch_eu']:.2f} EU\n")
            f.write(f"=> TỔNG NĂNG LƯỢNG TIÊU THỤ: {m['total_energy_eu']:.2f} EU\n\n")
            f.write("--- 3. ĐỘ MƯỢT (SMOOTHNESS) ---\n")
            f.write(f"- Hàm phạt độ mượt: {m['smoothness_penalty']:.4f} rad^2\n")
            f.write(f"- Góc rẽ gắt nhất: {m['max_turn_deg']:.2f} độ\n")
            f.write(f"- Điểm độ mượt trung bình F_S: {m['fs_score_rad']:.6f} rad\n")

    def export_csv(self, map_name="Unknown_Map", filename="Results/Bao_Cao_Nang_Luong_Tong_Hop.csv", duration=None):
        m = self.get_metrics(duration=duration)
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        file_exists = os.path.isfile(filename)

        headers = [
            "Tên Bản Đồ",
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
        ]

        row_data = [
            map_name,
            round(m["duration_s"], 2),
            m["obstacle_detections"],
            m["replan_count"],
            round(m["total_dist_px"], 2),
            round(m["straight_dist_px"], 2),
            round(m["turn_dist_px"], 2),
            round(m["energy_straight_eu"], 2),
            round(m["energy_turn_eu"], 2),
            m["reverse_switches"],
            round(m["energy_switch_eu"], 2),
            round(m["total_energy_eu"], 2),
            round(m["smoothness_penalty"], 4),
            round(m["max_turn_deg"], 2),
            round(m["fs_score_rad"], 6),
        ]

        with open(filename, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(headers)
            writer.writerow(row_data)