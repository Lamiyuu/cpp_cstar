import heapq
import math
import numpy as np

from config import (
    CAR_L,
    CAR_WIDTH,
    DT,
    GOAL_RADIUS,
    MAX_STEER,
    MIN_TURN_RADIUS,
    VELOCITY_MAX,
    VELOCITY_MIN,
)
from core_math import (
    dist,
    normalize_angle,
    point_in_polygon,
    point_to_segment_dist,
)
from environment import check_collision_with_index

# === [REVERSE-MODE-MCPP START] ===
# Ngưỡng góc 95 độ đồng bộ với _RAD_95 trong planners.py (KinematicMCPP)
_RAD_95 = math.radians(95.0)
_RAD_55 = math.radians(55.0)
# === [REVERSE-MODE-MCPP END] ===


def _build_grid(bounds, outer_poly, known_holes, grid_res=1.5, safety_margin=0.25):
    """
    Lưới hóa bản đồ đa giác AC300.
    - Trả về thêm p_obs tính CHÍNH XÁC bên trong outer_polygon (đúng Eq. 2 của Hou et al., 2026).
    - Phình vật cản theo CAR_WIDTH * 0.5 + safety_margin (mặc định 0.25m theo Sec. 4.3 của paper).
    """
    min_x, max_x, min_y, max_y = bounds
    w = int(math.ceil((max_x - min_x) / grid_res)) + 1
    h = int(math.ceil((max_y - min_y) / grid_res)) + 1
    grid = np.zeros((h, w), dtype=np.uint8)
    inflate = CAR_WIDTH * 0.5 + safety_margin

    hole_bboxes = []
    for poly in known_holes:
        if not poly:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        hole_bboxes.append(
            (poly, min(xs) - inflate, max(xs) + inflate, min(ys) - inflate, max(ys) + inflate)
        )

    inside_total = 0
    inside_obs = 0

    for r in range(h):
        wy = min_y + r * grid_res
        for c in range(w):
            wx = min_x + c * grid_res
            if outer_poly and not point_in_polygon((wx, wy), outer_poly):
                grid[r, c] = 1
                continue

            inside_total += 1

            # Kiểm tra khoảng cách an toàn tới tường bao outer_poly
            blocked = False
            if outer_poly:
                n_o = len(outer_poly)
                for i in range(n_o):
                    ax, ay = outer_poly[i]
                    bx, by = outer_poly[(i + 1) % n_o]
                    if point_to_segment_dist(wx, wy, ax, ay, bx, by) < inflate:
                        blocked = True
                        break

            if not blocked:
                for poly, hminx, hmaxx, hminy, hmaxy in hole_bboxes:
                    if wx < hminx or wx > hmaxx or wy < hminy or wy > hmaxy:
                        continue
                    if point_in_polygon((wx, wy), poly):
                        blocked = True
                        break
                    n_p = len(poly)
                    for i in range(n_p):
                        ax, ay = poly[i]
                        bx, by = poly[(i + 1) % n_p]
                        if point_to_segment_dist(wx, wy, ax, ay, bx, by) < inflate:
                            blocked = True
                            break
                    if blocked:
                        break

            if blocked:
                grid[r, c] = 1
                inside_obs += 1

    p_obs = min(0.95, inside_obs / max(1, inside_total))
    return grid, (min_x, min_y), p_obs


def _nearest_free_cell(grid, rc, max_radius=5):
    h, w = grid.shape
    r0 = max(0, min(h - 1, rc[0]))
    c0 = max(0, min(w - 1, rc[1]))
    if grid[r0, c0] == 0:
        return (r0, c0)
    for rad in range(1, max_radius + 1):
        best = None
        best_d = float("inf")
        for dr in range(-rad, rad + 1):
            for dc in range(-rad, rad + 1):
                nr, nc = r0 + dr, c0 + dc
                if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == 0:
                    d = dr * dr + dc * dc
                    if d < best_d:
                        best_d = d
                        best = (nr, nc)
        if best is not None:
            return best
    return (r0, c0)


def _is_segment_obb_free(p1, p2, outer_poly, known_holes, step=0.5, safety_margin=0.0):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return True
    yaw = math.atan2(dy, dx)
    n_steps = max(2, int(math.ceil(length / step)))
    for i in range(n_steps + 1):
        t = i / n_steps
        x = p1[0] + t * dx
        y = p1[1] + t * dy
        hit, _ = check_collision_with_index(x, y, yaw, outer_poly, known_holes, None, 0.0)
        if hit:
            return False
        if safety_margin > 0.0:
            # Kiểm tra thêm ngưỡng khoảng cách an toàn theo Sec. 3.2.3 (step b)
            min_d = _point_clearance_static(x, y, outer_poly, known_holes)
            if min_d < (CAR_WIDTH * 0.5 + safety_margin):
                return False
    return True


def _point_clearance_static(x, y, outer_poly, known_holes):
    min_d = float("inf")
    for poly in known_holes:
        n_p = len(poly)
        for i in range(n_p):
            ax, ay = poly[i]
            bx, by = poly[(i + 1) % n_p]
            d = point_to_segment_dist(x, y, ax, ay, bx, by)
            if d < min_d:
                min_d = d
    if outer_poly:
        n_o = len(outer_poly)
        for i in range(n_o):
            ax, ay = outer_poly[i]
            bx, by = outer_poly[(i + 1) % n_o]
            d = point_to_segment_dist(x, y, ax, ay, bx, by)
            if d < min_d:
                min_d = d
    return min_d


def _resample_polyline(points, step=0.6):
    if not points or len(points) < 2:
        return points
    out = [points[0]]
    for i in range(len(points) - 1):
        p0, p1 = points[i], points[i + 1]
        d = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        n = max(1, int(math.ceil(d / step)))
        for k in range(1, n + 1):
            t = k / n
            out.append((p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1])))
    return out


class HEPPPlanner:
    """
    Hybrid Enhanced Path-Planning (Hou et al., Journal of Field Robotics 2026) — v4 (Chuẩn sát Paper)
    - Tầng toàn cục (Sec. 3.2):
      + Eq. (2): f(n) = s(n) + (d/D + 1 + ln(1 - p_obs)) * h(n) với p_obs tính chuẩn bên trong outer_polygon.
      + Sec. 3.2.2: Safe Direction Rule (Direct vs Indirect neighbors).
      + Sec. 3.2.3: Collinear pruning + Turning-Point simplification giữ safety_margin (0.25m) & OBB.
    - Tầng cục bộ (Sec. 3.3):
      + Eqs. (3)-(7): Motion model, V_mum, V_device_control, V_braking_distance (cả v và w, cho cả vật cản tĩnh & động).
      + Eqs. (9)-(17): Hàm đánh giá trọng số động G_k = a_k*head_k + b_k*dist_k + g_k*vel_k
        với dist_k xét cả vật cản tĩnh & động; hỗ trợ dừng chờ (v = 0) khi gặp vật cản động (Fig. 12c).
    - Mở rộng tùy chọn (allow_reverse=True):
      + Chế độ đi lùi thoát kẹt kiểu KinematicMCPP có chống ping-pong (chỉ reset rev_streak sau 4 bước tiến liên tiếp).
    """

    def __init__(
        self,
        start,
        goal_pos,
        goal_yaw,
        outer,
        known_holes,
        bounds,
        dyn_obs=None,
        grid_res=2.0,
        safety_margin=0.25,
        use_pure_paper_eval=False,
        # === [REVERSE-MODE-MCPP START] ===
        allow_reverse=False,
        max_rev_streak=4,
        rev_macro_steps=4,
        # === [REVERSE-MODE-MCPP END] ===
    ):
        self.start = (float(start[0]), float(start[1]), float(start[2]))
        self.goal_pos = (float(goal_pos[0]), float(goal_pos[1]))
        self.goal_yaw = float(goal_yaw)
        self.outer = outer
        self.known_holes = known_holes
        self.bounds = bounds
        self.dyn_obs = dyn_obs
        self.grid_res = grid_res
        self.safety_margin = float(safety_margin)
        self.use_pure_paper_eval = bool(use_pure_paper_eval)

        # Precompute bounding boxes cho vật cản tĩnh để tính clearance cực nhanh trong DWA
        self._hole_bboxes = []
        for poly in self.known_holes:
            if not poly:
                continue
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            self._hole_bboxes.append((poly, min(xs), max(xs), min(ys), max(ys)))

        # === [REVERSE-MODE-MCPP START] ===
        self.allow_reverse = bool(allow_reverse)
        self.max_rev_streak = int(max_rev_streak)
        self.rev_macro_steps = int(rev_macro_steps)
        self.rev_streak = 0
        self.fwd_streak = 0
        self.last_direction = 1
        self.reverse_switches = 0
        self.traj_dirs = [1]
        self.escape_cooldown = 0
        # === [REVERSE-MODE-MCPP END] ===

        self.exhausted = False
        self.node_list = []

        self.waypoints = self._plan_improved_astar()
        if not self.waypoints or len(self.waypoints) < 2:
            self.exhausted = True
            self.dense_guide = []
        else:
            self.dense_guide = _resample_polyline(self.waypoints, step=0.6)

        self.x, self.y, self.yaw = self.start
        self.v_now = 0.0
        self.w_now = 0.0
        self.v_max = VELOCITY_MAX
        self.v_min = 0.0
        self.w_max = VELOCITY_MAX / MIN_TURN_RADIUS
        self.a_v = VELOCITY_MAX * 1.5
        self.d_v = VELOCITY_MAX * 2.0
        self.a_w = self.w_max * 2.0
        self.d_w = self.w_max * 2.0
        self.predict_steps = 5

        self.theta_hist = []
        self.dist_dest_hist = []
        self.v_rel_prev = max(0.5, VELOCITY_MAX * 0.5)
        self.d_rel_prev = 5.0

        self.traj = [(self.x, self.y, self.yaw)]
        self.stall_steps = 0
        self.total_steps = 0
        self.max_dwa_steps = 900
        self.wp_idx = 1  # Theo dõi Turning Point hiện tại theo Algorithm 2

    def _fast_static_clearance(self, px, py, search_rad=10.0):
        """Khoảng cách gần đúng từ mép thân xe tới vật cản tĩnh / tường bao gần nhất (m)."""
        min_d = search_rad
        for poly, minx, maxx, miny, maxy in self._hole_bboxes:
            if px < minx - min_d or px > maxx + min_d or py < miny - min_d or py > maxy + min_d:
                continue
            n_p = len(poly)
            for i in range(n_p):
                ax, ay = poly[i]
                bx, by = poly[(i + 1) % n_p]
                d = point_to_segment_dist(px, py, ax, ay, bx, by)
                if d < min_d:
                    min_d = d
        if self.outer:
            n_o = len(self.outer)
            for i in range(n_o):
                ax, ay = self.outer[i]
                bx, by = self.outer[(i + 1) % n_o]
                d = point_to_segment_dist(px, py, ax, ay, bx, by)
                if d < min_d:
                    min_d = d
        return max(0.01, min_d - CAR_WIDTH * 0.5)

    def _plan_improved_astar(self):
        grid, origin, p_obs = _build_grid(
            self.bounds,
            self.outer,
            self.known_holes,
            grid_res=self.grid_res,
            safety_margin=self.safety_margin,
        )
        H, W = grid.shape
        log_term = math.log(max(1e-6, 1.0 - p_obs))

        def w2g(pt):
            c = int(round((pt[0] - origin[0]) / self.grid_res))
            r = int(round((pt[1] - origin[1]) / self.grid_res))
            return _nearest_free_cell(grid, (r, c))

        def g2w(rc):
            return (origin[0] + rc[1] * self.grid_res, origin[1] + rc[0] * self.grid_res)

        start = w2g(self.start[:2])
        goal = w2g(self.goal_pos)
        D = max(1e-6, math.hypot(goal[0] - start[0], goal[1] - start[1]))

        direct = ((-1, 0), (1, 0), (0, -1), (0, 1))
        indirect = ((-1, -1), (-1, 1), (1, -1), (1, 1))

        open_heap = [(0.0, start)]
        g_score = {start: 0.0}
        came_from = {}
        closed = set()
        best_node = start
        min_d = D

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            closed.add(cur)

            d_cur = math.hypot(goal[0] - cur[0], goal[1] - cur[1])
            if d_cur < min_d:
                min_d = d_cur
                best_node = cur
            if cur == goal or d_cur < 1.5:
                best_node = cur
                break

            r, c = cur
            obs_d = sum(
                1 for dr, dc in direct
                if not (0 <= r + dr < H and 0 <= c + dc < W) or grid[r + dr, c + dc] == 1
            )
            obs_i = sum(
                1 for dr, dc in indirect
                if not (0 <= r + dr < H and 0 <= c + dc < W) or grid[r + dr, c + dc] == 1
            )
            # Safe Direction Rule (Sec. 3.2.2)
            if obs_d == 0 and obs_i == 0:
                cands = direct + indirect
            elif obs_d > obs_i:
                cands = direct
            else:
                cands = indirect

            valid = []
            for dr, dc in cands:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] == 0:
                    if abs(dr) == 1 and abs(dc) == 1 and (grid[r + dr, c] == 1 or grid[r, c + dc] == 1):
                        continue
                    valid.append((nr, nc, math.hypot(dr, dc)))
            if not valid:
                valid = [
                    (r + dr, c + dc, 1.0)
                    for dr, dc in direct
                    if 0 <= r + dr < H and 0 <= c + dc < W and grid[r + dr, c + dc] == 0
                ]

            curr_g = g_score[cur]
            for nr, nc, step_cost in valid:
                nxt = (nr, nc)
                if nxt in closed:
                    continue
                tg = curr_g + step_cost
                if tg < g_score.get(nxt, float("inf")):
                    came_from[nxt] = cur
                    g_score[nxt] = tg
                    d = math.hypot(goal[0] - nr, goal[1] - nc)
                    w_h = max(0.0, (d / D) + 1.0 + log_term)
                    heapq.heappush(open_heap, (tg + w_h * d, nxt))

        raw_grid = []
        curr = best_node
        while curr in came_from:
            raw_grid.append(curr)
            curr = came_from[curr]
        raw_grid.append(start)
        raw_grid.reverse()
        if len(raw_grid) < 2:
            return []

        # Sec. 3.2.3 (a): xóa nút thẳng hàng thừa
        collinear = [raw_grid[0]]
        for i in range(1, len(raw_grid) - 1):
            v1 = (raw_grid[i][0] - collinear[-1][0], raw_grid[i][1] - collinear[-1][1])
            v2 = (raw_grid[i + 1][0] - raw_grid[i][0], raw_grid[i + 1][1] - raw_grid[i][1])
            if v1[0] * v2[1] - v1[1] * v2[0] != 0:
                collinear.append(raw_grid[i])
        collinear.append(raw_grid[-1])

        world_pts = [g2w(rc) for rc in collinear]
        world_pts[0] = self.start[:2]
        world_pts[-1] = self.goal_pos

        # Sec. 3.2.3 (b): rút gọn Turning Points đảm bảo cả OBB và safety_margin
        turning_pts = [world_pts[0]]
        idx = 0
        while idx < len(world_pts) - 1:
            farthest = idx + 1
            for j in range(len(world_pts) - 1, idx + 1, -1):
                if _is_segment_obb_free(
                    world_pts[idx],
                    world_pts[j],
                    self.outer,
                    self.known_holes,
                    step=0.5,
                    safety_margin=self.safety_margin,
                ):
                    farthest = j
                    break
            turning_pts.append(world_pts[farthest])
            idx = farthest
        return turning_pts

    def _get_local_target(self, lookahead=6.0):
        """
        Chọn mục tiêu cục bộ bám theo Turning Points (Algorithm 2, lines 11-13).
        Khi xe đã tiến gần Turning Point hiện tại thì chuyển sang Turning Point kế tiếp.
        """
        if not self.waypoints or len(self.waypoints) < 2:
            return self.goal_pos

        while (
            self.wp_idx < len(self.waypoints) - 1
            and math.hypot(
                self.waypoints[self.wp_idx][0] - self.x,
                self.waypoints[self.wp_idx][1] - self.y,
            )
            <= max(GOAL_RADIUS * 1.6, 3.0)
        ):
            self.wp_idx += 1

        tp = self.waypoints[self.wp_idx]
        d_tp = math.hypot(tp[0] - self.x, tp[1] - self.y)
        if d_tp <= lookahead:
            return tp

        # Nội suy điểm nhìn trước trên đoạn hướng về Turning Point hiện tại
        p_prev = self.waypoints[self.wp_idx - 1]
        dx = tp[0] - p_prev[0]
        dy = tp[1] - p_prev[1]
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq < 1e-6:
            return tp
        t_proj = ((self.x - p_prev[0]) * dx + (self.y - p_prev[1]) * dy) / seg_len_sq
        t_proj = max(0.0, min(1.0, t_proj))
        seg_len = math.sqrt(seg_len_sq)
        t_ahead = min(1.0, t_proj + lookahead / seg_len)
        return (p_prev[0] + t_ahead * dx, p_prev[1] + t_ahead * dy)

    def _eval_forward_candidate(self, v, w, local_goal, predict_steps):
        """
        Chấm điểm ứng viên (v, w) theo Eqs. (6) và (9)-(17) của Hou et al. (2026):
        - Kiểm tra OBB và điều kiện phanh an toàn Eq. (6) cho cả v và w (vật cản tĩnh + động).
        - Tính dist_k (Eq. 15) dùng khoảng cách thực tế tới vật cản gần nhất (động hoặc tĩnh).
        """
        eps = 1e-5
        px, py, pyaw = self.x, self.y, self.yaw
        min_traj_clear = float("inf")

        for _ in range(predict_steps):
            pyaw = normalize_angle(pyaw + w * DT)
            px += v * math.cos(pyaw) * DT
            py += v * math.sin(pyaw) * DT
            hit, _ = check_collision_with_index(
                px, py, pyaw, self.outer, self.known_holes, self.dyn_obs, 0.0
            )
            if hit:
                return None

        # Khoảng cách tới vật cản tĩnh gần nhất
        d_static = self._fast_static_clearance(px, py, search_rad=10.0)
        d_rel_k = d_static
        v_rel_k = max(eps, v)

        # Kiểm tra vật cản động (nếu có) — chọn vật cản gần nhất giữa tĩnh và động
        if self.dyn_obs:
            nearest_dyn = min(self.dyn_obs, key=lambda o: math.hypot(o.x - px, o.y - py))
            d_dyn = max(0.01, math.hypot(nearest_dyn.x - px, nearest_dyn.y - py) - nearest_dyn.radius - CAR_WIDTH * 0.5)
            if d_dyn <= d_static:
                d_rel_k = d_dyn
                v_rel_k = max(
                    eps,
                    math.hypot(v * math.cos(pyaw) - nearest_dyn.vx, v * math.sin(pyaw) - nearest_dyn.vy),
                )

        # Eq. (6): Ràng buộc khoảng cách phanh an toàn cho cả v và w (V_braking_distance)
        v_brake_lim = math.sqrt(max(0.0, 2.0 * d_rel_k * self.d_v)) + 0.15
        w_brake_lim = math.sqrt(max(0.0, 2.0 * d_rel_k * self.d_w)) + 0.15
        if v > v_brake_lim or abs(w) > w_brake_lim:
            return None

        goal_angle = math.atan2(local_goal[1] - py, local_goal[0] - px)
        heading_err = abs(normalize_angle(goal_angle - pyaw))
        theta_k = goal_angle % (2.0 * math.pi)
        d_dest_k = math.hypot(local_goal[0] - px, local_goal[1] - py)

        # Eqs. (9)-(17): Hàm đánh giá trọng số động của HEPP
        if len(self.theta_hist) >= 2:
            th_1, th_2 = self.theta_hist[-1], self.theta_hist[-2]
            d_1 = self.dist_dest_hist[-1]

            r_th = (theta_k + eps) / (th_1 + eps)
            r_d = (d_dest_k + eps) / (d_1 + eps)
            r_v = v / (self.v_max + eps)
            eps_k = r_th + r_d + r_v + eps

            a_k = r_th / eps_k
            b_k = r_d / eps_k
            g_k = r_v / eps_k

            denom = th_1 - th_2
            if abs(denom) < 1e-3:
                denom = 1e-3 if denom >= 0 else -1e-3
            head_k = math.exp(max(-3.0, min(3.0, 1.0 - (theta_k - th_1) / denom)))
            dist_k = math.exp(max(-3.0, min(3.0, (v_rel_k + eps) / (self.v_rel_prev + eps) - 1.0))) * math.log(
                max(1e-4, (d_rel_k + eps) / (self.d_rel_prev + eps) + 1.0)
            )
            vel_k = math.exp(1.0 - v / (self.v_max + eps))
            hepp_gk = a_k * head_k + b_k * dist_k + g_k * vel_k
        else:
            hepp_gk = 0.0

        # Phạt thêm nếu ép quá sát vật cản tĩnh (< 0.6m) để tránh dính mép 0.01m
        static_safety_bonus = min(1.0, d_static / 1.5)

        if self.use_pure_paper_eval and len(self.theta_hist) >= 2:
            # Chế độ thuần công thức Eq. (17) của paper (chỉ kèm 1 thành phần nhỏ giữ mũi xe hướng đích)
            score = hepp_gk + 0.35 * (math.pi - heading_err) / math.pi
        else:
            # Chế độ ổn định trên đa giác AC300: Eq. (17) làm lõi + dẫn hướng mục tiêu + biên an toàn tĩnh
            score = (
                0.70 * hepp_gk
                + 1.80 * (math.pi - heading_err) / math.pi
                - 0.45 * d_dest_k
                + 0.85 * static_safety_bonus
                + 0.75 * (v / self.v_max)
            )

        return score, (theta_k, d_dest_k, v_rel_k, d_rel_k)

    # === [REVERSE-MODE-MCPP START] ===
    def _can_escape_forward_from(self, sx, sy, syaw, local_goal, check_steps=4):
        """
        Kiểm tra từ trạng thái (sx, sy, syaw) sau khi lùi, xe có thể lập tức
        tiến về phía local_goal không va chạm OBB hay không.
        """
        goal_ang = math.atan2(local_goal[1] - sy, local_goal[0] - sx)
        diff = normalize_angle(goal_ang - syaw)
        ideal_steer = max(-MAX_STEER, min(MAX_STEER, diff))

        test_steers = (ideal_steer, MAX_STEER, -MAX_STEER, 0.0)
        best_err = float("inf")
        ok = False

        for st in test_steers:
            v = VELOCITY_MAX * (1.0 - 0.5 * (abs(st) / MAX_STEER))
            w = (v / CAR_L) * math.tan(st)
            px, py, pyaw = sx, sy, syaw
            hit_any = False
            for _ in range(check_steps):
                pyaw = normalize_angle(pyaw + w * DT)
                px += v * math.cos(pyaw) * DT
                py += v * math.sin(pyaw) * DT
                hit, _ = check_collision_with_index(
                    px, py, pyaw, self.outer, self.known_holes, self.dyn_obs, 0.0
                )
                if hit:
                    hit_any = True
                    break
            if not hit_any:
                ok = True
                end_ang = math.atan2(local_goal[1] - py, local_goal[0] - px)
                err = abs(normalize_angle(end_ang - pyaw))
                if err < best_err:
                    best_err = err

        return ok, best_err

    def _execute_mcpp_escape_reverse(self, local_goal):
        """
        Thực hiện MỘT NHỊP LÙI THOÁT KẸT theo đúng mô hình xe đạp của KinematicMCPP:
          - Chỉ dùng để mở góc mũi xe thoát kẹt, KHÔNG dùng để chạy lùi về đích.
          - Ưu tiên nhánh lùi tăng khoảng trống an toàn và mở ngay được đường tiến.
        """
        curr_ang = math.atan2(local_goal[1] - self.y, local_goal[0] - self.x)
        curr_diff = normalize_angle(curr_ang - self.yaw)
        curr_err = abs(curr_diff)

        turn_steer_toward_goal = -MAX_STEER if curr_diff > 0.0 else MAX_STEER
        candidate_steers = (
            turn_steer_toward_goal,
            turn_steer_toward_goal * 0.65,
            0.0,
            -turn_steer_toward_goal * 0.65,
            -turn_steer_toward_goal,
        )

        best_score = -float("inf")
        best_pts = None
        step_options = (self.rev_macro_steps, max(2, self.rev_macro_steps // 2))

        for n_steps in step_options:
            for st in candidate_steers:
                vel_mag = VELOCITY_MIN * (1.0 - 0.5 * (abs(st) / MAX_STEER))
                v_rev = -vel_mag
                w_rev = (v_rev / CAR_L) * math.tan(st)

                px, py, pyaw = self.x, self.y, self.yaw
                pts = []
                collided = False
                for _ in range(n_steps):
                    pyaw = normalize_angle(pyaw + w_rev * DT)
                    px += v_rev * math.cos(pyaw) * DT
                    py += v_rev * math.sin(pyaw) * DT
                    hit, _ = check_collision_with_index(
                        px, py, pyaw, self.outer, self.known_holes, self.dyn_obs, 0.0
                    )
                    if hit:
                        collided = True
                        break
                    pts.append((px, py, pyaw))

                if collided or not pts:
                    continue

                ex, ey, eyaw = pts[-1]
                end_ang = math.atan2(local_goal[1] - ey, local_goal[0] - ex)
                end_err = abs(normalize_angle(end_ang - eyaw))
                heading_gain = curr_err - end_err

                can_fwd, fwd_err = self._can_escape_forward_from(ex, ey, eyaw, local_goal, check_steps=5)
                escape_bonus = (12.0 + 3.0 * (math.pi - fwd_err) / math.pi) if can_fwd else 0.0
                end_clear = self._fast_static_clearance(ex, ey, search_rad=5.0)

                score = escape_bonus + 4.5 * heading_gain + 1.5 * min(2.0, end_clear)
                if score > best_score:
                    best_score = score
                    best_pts = pts

            if best_pts is not None and best_score >= 10.0:
                break

        if not best_pts:
            return False

        if self.last_direction != -1:
            self.reverse_switches += 1
        self.last_direction = -1
        self.rev_streak += 1
        self.fwd_streak = 0
        self.v_now = 0.0
        self.w_now = 0.0
        self.stall_steps = 0

        for px, py, pyaw in best_pts:
            self.x, self.y, self.yaw = px, py, pyaw
            self.traj.append((px, py, pyaw))
            self.traj_dirs.append(-1)
            self.node_list.append((px, py))

            ang_now = math.atan2(local_goal[1] - py, local_goal[0] - px)
            if abs(normalize_angle(ang_now - pyaw)) < _RAD_55:
                can_now, _ = self._can_escape_forward_from(px, py, pyaw, local_goal, check_steps=4)
                if can_now:
                    break

        self.escape_cooldown = 3
        return True
    # === [REVERSE-MODE-MCPP END] ===

    def _dwa_single_step(self):
        local_goal = self._get_local_target(lookahead=max(5.5, CAR_L * 2.0))
        curr_goal_angle = math.atan2(local_goal[1] - self.y, local_goal[0] - self.x)
        curr_heading_err = abs(normalize_angle(curr_goal_angle - self.yaw))

        # Điều chỉnh tầm nhìn dự đoán linh hoạt khi vào khe hẹp
        curr_clear = self._fast_static_clearance(self.x, self.y, search_rad=4.0)
        dyn_predict_steps = 3 if curr_clear < 1.0 else self.predict_steps

        # 1. Lấy mẫu Enhanced DWA thuần TIẾN (Eqs. 4-5, v >= 0)
        v_cur_fwd = max(0.0, self.v_now)
        v_lo = max(self.v_min, v_cur_fwd - self.d_v * DT)
        v_hi = min(self.v_max, v_cur_fwd + self.a_v * DT)
        w_lo = max(-self.w_max, self.w_now - self.d_w * DT)
        w_hi = min(self.w_max, self.w_now + self.a_w * DT)

        v_samples = np.linspace(v_lo, v_hi, 5)
        w_samples = np.linspace(w_lo, w_hi, 11)

        # Cho phép v = 0 (dừng chờ theo Fig. 12c của paper) khi có vật cản động ở gần
        allow_stop_wait = False
        if self.dyn_obs:
            min_dyn_d = min(math.hypot(o.x - self.x, o.y - self.y) - o.radius for o in self.dyn_obs)
            if min_dyn_d < 4.5:
                allow_stop_wait = True

        best_score = -float("inf")
        best_cmd = None
        best_meta = None

        for v in v_samples:
            for w in w_samples:
                if v > 1e-4 and abs(w) > (v / MIN_TURN_RADIUS + 1e-3):
                    continue
                if v <= 1e-4 and abs(w) > 1e-4:
                    continue
                if (not allow_stop_wait) and v < 0.05:
                    continue

                res = self._eval_forward_candidate(v, w, local_goal, dyn_predict_steps)
                if res is None:
                    continue
                score, meta = res
                if score > best_score:
                    best_score = score
                    best_cmd = (v, w)
                    best_meta = meta

        # === [REVERSE-MODE-MCPP START] ===
        # 2. CHỈ kích hoạt lùi thoát kẹt kiểu MCPP khi thực sự bị chặn hoặc góc lệch > 95°
        need_reverse_escape = False
        if self.allow_reverse and self.rev_streak < self.max_rev_streak:
            if best_cmd is None:
                need_reverse_escape = True
            elif curr_heading_err > _RAD_95 and self.escape_cooldown == 0:
                can_turn_fwd, fwd_err = self._can_escape_forward_from(
                    self.x, self.y, self.yaw, local_goal, check_steps=6
                )
                if (not can_turn_fwd) or (fwd_err > curr_heading_err - 0.15):
                    need_reverse_escape = True

        if need_reverse_escape:
            if self._execute_mcpp_escape_reverse(local_goal):
                return True
        # === [REVERSE-MODE-MCPP END] ===

        if best_cmd is None or ((not allow_stop_wait) and best_cmd[0] < 0.05):
            self.stall_steps += 1
            self.v_now, self.w_now = 0.0, 0.0
            return False

        self.stall_steps = 0
        self.v_now, self.w_now = best_cmd

        # === [REVERSE-MODE-MCPP START] ===
        if self.last_direction != 1:
            self.reverse_switches += 1
        self.last_direction = 1
        self.fwd_streak += 1
        # Chống ping-pong: chỉ reset rev_streak về 0 khi đã đi tiến ổn định >= 4 bước liên tiếp
        if self.fwd_streak >= 4:
            self.rev_streak = 0
        if self.escape_cooldown > 0:
            self.escape_cooldown -= 1
        # === [REVERSE-MODE-MCPP END] ===

        self.yaw = normalize_angle(self.yaw + self.w_now * DT)
        self.x += self.v_now * math.cos(self.yaw) * DT
        self.y += self.v_now * math.sin(self.yaw) * DT
        self.traj.append((self.x, self.y, self.yaw))
        self.traj_dirs.append(1)
        self.node_list.append((self.x, self.y))

        if best_meta is not None:
            self.theta_hist.append(best_meta[0])
            self.dist_dest_hist.append(best_meta[1])
            self.v_rel_prev = best_meta[2]
            self.d_rel_prev = best_meta[3]
        return True

    # === [REVERSE-MODE-MCPP START] ===
    def _extract_segments(self):
        """
        Tách self.traj thành các segment theo chiều di chuyển (+1 / -1) giống KinematicMCPP
        để main_sim tô màu cam (REVERSE_COLOR) cho đoạn lùi thoát kẹt và EnergyTracker đếm đúng đổi số.
        """
        if len(self.traj) < 2:
            return [{"points": self.traj, "is_dubins": False, "direction": 1}]

        segments = []
        curr_dir = self.traj_dirs[1] if len(self.traj_dirs) > 1 else 1
        curr_pts = [self.traj[0]]

        for i in range(1, len(self.traj)):
            d = self.traj_dirs[i] if i < len(self.traj_dirs) else 1
            if d != curr_dir and len(curr_pts) >= 2:
                segments.append({"points": curr_pts, "is_dubins": False, "direction": curr_dir})
                curr_pts = [self.traj[i - 1], self.traj[i]]
                curr_dir = d
            else:
                curr_pts.append(self.traj[i])

        if curr_pts:
            segments.append({"points": curr_pts, "is_dubins": False, "direction": curr_dir})
        return segments
    # === [REVERSE-MODE-MCPP END] ===

    def plan_step(self, iterations=12):
        if self.exhausted:
            return None
        for _ in range(iterations):
            self.total_steps += 1
            self._dwa_single_step()
            if math.hypot(self.x - self.goal_pos[0], self.y - self.goal_pos[1]) <= max(GOAL_RADIUS, 1.5):
                return self._extract_segments()
            if self.stall_steps >= 20 or self.total_steps >= self.max_dwa_steps:
                self.exhausted = True
                return None
        return None
