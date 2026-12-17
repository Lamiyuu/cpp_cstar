import math
import random
from core_math import dist, normalize_angle, simulate_step
from environment import check_path_collision

# Hằng số Năng lượng Kinematic
C_LINEAR = 1.0
C_STEER = 2.5
C_SWITCH = 15.0


class KinematicNode:
    def __init__(self, x, y, yaw, parent=None, direction=1):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.parent = parent
        self.cost = 0.0
        self.path_x = []
        self.path_y = []
        self.path_yaw = []
        self.is_dubins = False
        self.direction = direction


class PaperPlannerKinematicBase:
    def __init__(self, start_state, goal_pos, goal_yaw, outer, known_holes, bounds, dyn_obs=None):
        self.start = KinematicNode(start_state[0], start_state[1], start_state[2])
        self.goal_pos = goal_pos
        self.goal_yaw = goal_yaw
        self.outer = outer
        self.known_holes = known_holes
        self.min_x, self.max_x, self.min_y, self.max_y = bounds
        self.dyn_obs = dyn_obs

        self.node_list_start = [self.start]
        self.node_list_goal = [KinematicNode(goal_pos[0], goal_pos[1], goal_yaw)]
        self.solved_path = None
        self.max_steer = 0.55

        map_span = max(self.max_x - self.min_x, self.max_y - self.min_y)
        self.connect_dist = 10.0 if map_span <= 250.0 else 22.0
        self.rewire_radius = 10.0 if map_span <= 250.0 else 20.0
        self.apf_rho0 = max(18.0, min(40.0, 0.25 * map_span))

        # Tính trước tâm vật cản đã biết để tăng tốc APF & Obstacle Density
        self.hole_centroids = [
            (sum(p[0] for p in h) / len(h), sum(p[1] for p in h) / len(h))
            for h in known_holes if h
        ]

    def calc_kinematic_energy(self, parent_node, path_x, path_y, path_yaw, direction):
        e_linear = 0.0
        e_steer = 0.0
        for i in range(1, len(path_x)):
            e_linear += math.hypot(path_x[i] - path_x[i - 1], path_y[i] - path_y[i - 1])
            e_steer += abs(normalize_angle(path_yaw[i] - path_yaw[i - 1]))
        e_switch = C_SWITCH if (parent_node and parent_node.direction != direction) else 0.0
        return (e_linear * C_LINEAR) + (e_steer * C_STEER) + e_switch

    def sample_free(self, goal_prob=0.12):
        if random.random() < goal_prob:
            return (self.goal_pos[0], self.goal_pos[1])
        return (random.uniform(self.min_x, self.max_x), random.uniform(self.min_y, self.max_y))

    def nearest(self, tree, pt):
        px, py = pt
        return min(tree, key=lambda n: (n.x - px) ** 2 + (n.y - py) ** 2)

    def get_near(self, tree, pt, radius=None, max_k=5):
        """Lấy tối đa max_k node lân cận gần nhất trong bán kính R_near (GetNear)."""
        r = self.rewire_radius if radius is None else radius
        r_sq = r * r
        px, py = pt
        cands = []
        for n in tree:
            d2 = (n.x - px) ** 2 + (n.y - py) ** 2
            if 1e-6 < d2 <= r_sq:
                cands.append((d2, n))
        cands.sort(key=lambda item: item[0])
        return [n for _, n in cands[:max_k]]

    def steer_kinematic(self, nearest, target_pt, step_factor=1.0, allow_random_reverse=True):
        target_yaw = math.atan2(target_pt[1] - nearest.y, target_pt[0] - nearest.x)
        diff_head = normalize_angle(target_yaw - nearest.yaw)
        diff_tail = normalize_angle(target_yaw - (nearest.yaw + math.pi))

        if allow_random_reverse:
            direction = -1 if random.random() < 0.2 else 1
        else:
            direction = 1 if abs(diff_head) <= abs(diff_tail) else -1

        diff = diff_tail if direction == -1 else diff_head
        steer = max(-self.max_steer, min(self.max_steer, diff))

        nx, ny, nyaw, px, py, pyaw = simulate_step(nearest.x, nearest.y, nearest.yaw, steer, direction)
        if step_factor < 1.0:
            keep_len = max(1, int(len(px) * step_factor))
            px, py, pyaw = px[:keep_len], py[:keep_len], pyaw[:keep_len]
            nx, ny, nyaw = px[-1], py[-1], pyaw[-1]

        return nx, ny, nyaw, px, py, pyaw, direction

    def compute_standard_apf_target(self, nearest, rnd, target_coord):
        """APF truyền thống (Eqs. 8-10) cho APF-RRT* và BI-APF-RRT*."""
        fx = 1.0 * (target_coord[0] - nearest.x) + 0.6 * (rnd[0] - nearest.x)
        fy = 1.0 * (target_coord[1] - nearest.y) + 0.6 * (rnd[1] - nearest.y)

        rho0 = self.apf_rho0
        k_r = 800.0
        for cx, cy in self.hole_centroids:
            dx = nearest.x - cx
            dy = nearest.y - cy
            d = math.hypot(dx, dy)
            if 0.5 < d <= rho0:
                rep = k_r * (1.0 / d - 1.0 / rho0) / (d * d)
                fx += rep * (dx / d)
                fy += rep * (dy / d)
        return (nearest.x + fx, nearest.y + fy)

    @staticmethod
    def _build_bezier_points(p0_x, p0_y, yaw0, dir0, p3_x, p3_y, yaw3, dir3, steps):
        d_gap = math.hypot(p3_x - p0_x, p3_y - p0_y)
        k = d_gap * 0.45
        p1_x = p0_x + k * math.cos(yaw0) * dir0
        p1_y = p0_y + k * math.sin(yaw0) * dir0
        p2_x = p3_x - k * math.cos(yaw3) * dir3
        p2_y = p3_y - k * math.sin(yaw3) * dir3

        bx, by, byaw = [], [], []
        ydiff = normalize_angle(yaw3 - yaw0)
        inv_steps = 1.0 / max(1, steps - 1)
        for i in range(steps):
            t = i * inv_steps
            mt = 1.0 - t
            mt2 = mt * mt
            t2 = t * t
            bx.append((mt2 * mt) * p0_x + 3.0 * mt2 * t * p1_x + 3.0 * mt * t2 * p2_x + (t2 * t) * p3_x)
            by.append((mt2 * mt) * p0_y + 3.0 * mt2 * t * p1_y + 3.0 * mt * t2 * p2_y + (t2 * t) * p3_y)
            byaw.append(normalize_angle(yaw0 + t * ydiff))
        return bx, by, byaw

    def _try_kinematic_edge(self, src_node, dst_node):
        """Thử nối 2 node có hướng bằng đường cong Bézier ngắn nếu góc lệch cho phép."""
        d_gap = dist((src_node.x, src_node.y), (dst_node.x, dst_node.y))
        if d_gap < 0.2 or d_gap > self.rewire_radius:
            return None

        heading_to_dst = math.atan2(dst_node.y - src_node.y, dst_node.x - src_node.x)
        diff_fwd = abs(normalize_angle(heading_to_dst - src_node.yaw))
        diff_rev = abs(normalize_angle(heading_to_dst - (src_node.yaw + math.pi)))
        direction = 1 if diff_fwd <= diff_rev else -1

        yaw_change = abs(normalize_angle(dst_node.yaw - src_node.yaw))
        if yaw_change > 0.75 or min(diff_fwd, diff_rev) > 0.75:
            return None

        steps = max(8, int(d_gap * 2.0))
        bx, by, byaw = self._build_bezier_points(
            src_node.x, src_node.y, src_node.yaw, direction,
            dst_node.x, dst_node.y, dst_node.yaw, direction,
            steps,
        )
        if check_path_collision(bx, by, byaw, self.outer, self.known_holes, self.dyn_obs):
            return None
        return bx, by, byaw, direction

    def evaluate_edge_cost(self, parent_node, path_x, path_y, path_yaw, direction):
        """Hàm chi phí mặc định cho RRT*, BI-RRT*, APF-RRT*, BI-APF-RRT*."""
        return parent_node.cost + self.calc_kinematic_energy(parent_node, path_x, path_y, path_yaw, direction)

    def choose_parent_and_rewire(self, tree, new_n):
        """Algorithm 2 (ChooseParent) & Algorithm 3 (Rewire) tương thích động học."""
        near_nodes = self.get_near(tree, (new_n.x, new_n.y))
        if not near_nodes:
            return

        # 1. ChooseParent: tìm cha tối ưu trong vùng lân cận
        best_parent = new_n.parent
        best_cost = new_n.cost
        best_edge = None

        for nb in near_nodes:
            if nb is new_n.parent:
                continue
            edge = self._try_kinematic_edge(nb, new_n)
            if edge is None:
                continue
            bx, by, byaw, bdir = edge
            cand_cost = self.evaluate_edge_cost(nb, bx, by, byaw, bdir)
            if cand_cost < best_cost:
                best_cost = cand_cost
                best_parent = nb
                best_edge = (bx, by, byaw, bdir)

        if best_edge is not None:
            new_n.parent = best_parent
            new_n.cost = best_cost
            new_n.path_x, new_n.path_y, new_n.path_yaw, new_n.direction = best_edge

        # 2. Rewire: thử đổi cha cho các node lân cận qua new_n nếu giảm chi phí
        for nb in near_nodes:
            if nb.parent is None or nb is new_n.parent:
                continue
            edge = self._try_kinematic_edge(new_n, nb)
            if edge is None:
                continue
            bx, by, byaw, bdir = edge
            cand_cost = self.evaluate_edge_cost(new_n, bx, by, byaw, bdir)
            if cand_cost < nb.cost:
                nb.parent = new_n
                nb.cost = cand_cost
                nb.path_x, nb.path_y, nb.path_yaw, nb.direction = bx, by, byaw, bdir

    def extract_path(self, node):
        full_path = []
        while node.parent:
            points = list(zip(node.path_x, node.path_y, node.path_yaw))
            full_path.insert(0, {"points": points, "is_dubins": False, "direction": node.direction})
            node = node.parent
        return full_path

    def extract_bidirectional_path(self, node_from_start, node_from_goal):
        path_start = self.extract_path(node_from_start)
        d_gap = math.hypot(node_from_goal.x - node_from_start.x, node_from_goal.y - node_from_start.y)
        bridge_segment = []

        if d_gap > 0.1:
            steps = max(30, int(d_gap * 2.0))
            bx, by, byaw = self._build_bezier_points(
                node_from_start.x, node_from_start.y, node_from_start.yaw, node_from_start.direction,
                node_from_goal.x, node_from_goal.y, node_from_goal.yaw, -node_from_goal.direction,
                steps,
            )
            if check_path_collision(bx, by, byaw, self.outer, self.known_holes, self.dyn_obs):
                return None
            bridge_segment = [{
                "points": list(zip(bx, by, byaw)),
                "is_dubins": False,
                "direction": node_from_start.direction,
            }]

        path_goal = []
        curr = node_from_goal
        while curr.parent:
            points = list(zip(curr.path_x[::-1], curr.path_y[::-1], curr.path_yaw[::-1]))
            path_goal.append({"points": points, "is_dubins": False, "direction": -curr.direction})
            curr = curr.parent

        return path_start + bridge_segment + path_goal

    def try_connect_trees(self, new_n, t_src, t_tgt):
        """Thử nối cây nguồn với node gần nhất của cây đích."""
        tgt_near = self.nearest(t_tgt, (new_n.x, new_n.y))
        if dist((new_n.x, new_n.y), (tgt_near.x, tgt_near.y)) > self.connect_dist:
            return None

        yaw_diff = abs(normalize_angle(tgt_near.yaw - new_n.yaw))
        if yaw_diff >= 0.65 and abs(yaw_diff - math.pi) >= 0.65:
            return None

        fnx, fny, fnyaw, fpx, fpy, fpyaw, fdir = self.steer_kinematic(
            new_n, (tgt_near.x, tgt_near.y), allow_random_reverse=False
        )
        if check_path_collision(fpx, fpy, fpyaw, self.outer, self.known_holes, self.dyn_obs):
            return None

        bridge_node = KinematicNode(fnx, fny, fnyaw, new_n, direction=fdir)
        bridge_node.path_x, bridge_node.path_y, bridge_node.path_yaw = fpx, fpy, fpyaw

        path = (
            self.extract_bidirectional_path(bridge_node, tgt_near)
            if t_src is self.node_list_start
            else self.extract_bidirectional_path(tgt_near, bridge_node)
        )
        if path is None:
            return None

        self.solved_path = path
        return self.solved_path


# ==========================================
# 1. RRT* (Algorithm 1-3)
# ==========================================
class RRTStar(PaperPlannerKinematicBase):
    def plan_step(self, iterations=50):
        if self.solved_path:
            return self.solved_path
        for _ in range(iterations):
            rnd = self.sample_free()
            nearest = self.nearest(self.node_list_start, rnd)
            nx, ny, nyaw, px, py, pyaw, direction = self.steer_kinematic(nearest, rnd)

            if not check_path_collision(px, py, pyaw, self.outer, self.known_holes, self.dyn_obs):
                new_n = KinematicNode(nx, ny, nyaw, nearest, direction=direction)
                new_n.path_x, new_n.path_y, new_n.path_yaw = px, py, pyaw
                new_n.cost = self.evaluate_edge_cost(nearest, px, py, pyaw, direction)
                self.choose_parent_and_rewire(self.node_list_start, new_n)
                self.node_list_start.append(new_n)

                if dist((nx, ny), self.goal_pos) <= self.connect_dist:
                    self.solved_path = self.extract_path(new_n)
                    return self.solved_path
        return None


# ==========================================
# 2. BI-RRT* (Algorithm 4)
# ==========================================
class BiRRTStar(PaperPlannerKinematicBase):
    def __init__(self, start_state, goal_pos, goal_yaw, outer, known_holes, bounds, dyn_obs=None):
        super().__init__(start_state, goal_pos, goal_yaw, outer, known_holes, bounds, dyn_obs)
        self.last_new_start = self.start

    def plan_step(self, iterations=50):
        if self.solved_path:
            return self.solved_path
        for _ in range(iterations):
            # Bước 1: Mở rộng T1 theo điểm ngẫu nhiên p_rand1
            rnd1 = self.sample_free()
            near1 = self.nearest(self.node_list_start, rnd1)
            nx1, ny1, nyaw1, px1, py1, pyaw1, dir1 = self.steer_kinematic(near1, rnd1)

            if not check_path_collision(px1, py1, pyaw1, self.outer, self.known_holes, self.dyn_obs):
                new_n1 = KinematicNode(nx1, ny1, nyaw1, near1, direction=dir1)
                new_n1.path_x, new_n1.path_y, new_n1.path_yaw = px1, py1, pyaw1
                new_n1.cost = self.evaluate_edge_cost(near1, px1, py1, pyaw1, dir1)
                self.choose_parent_and_rewire(self.node_list_start, new_n1)
                self.node_list_start.append(new_n1)
                self.last_new_start = new_n1

                path = self.try_connect_trees(new_n1, self.node_list_start, self.node_list_goal)
                if path:
                    return path

            # Bước 2 (Algorithm 4 dòng 16-17): Mở rộng T2 hướng về p_new1 (xen kẽ ngẫu nhiên)
            target2 = (
                (self.last_new_start.x, self.last_new_start.y)
                if random.random() < 0.65
                else self.sample_free(goal_prob=0.0)
            )
            near2 = self.nearest(self.node_list_goal, target2)
            nx2, ny2, nyaw2, px2, py2, pyaw2, dir2 = self.steer_kinematic(near2, target2)

            if not check_path_collision(px2, py2, pyaw2, self.outer, self.known_holes, self.dyn_obs):
                new_n2 = KinematicNode(nx2, ny2, nyaw2, near2, direction=dir2)
                new_n2.path_x, new_n2.path_y, new_n2.path_yaw = px2, py2, pyaw2
                new_n2.cost = self.evaluate_edge_cost(near2, px2, py2, pyaw2, dir2)
                self.choose_parent_and_rewire(self.node_list_goal, new_n2)
                self.node_list_goal.append(new_n2)

                path = self.try_connect_trees(new_n2, self.node_list_goal, self.node_list_start)
                if path:
                    return path
        return None


# ==========================================
# 3. APF-RRT* (Algorithm 5, Eqs. 5-10)
# ==========================================
class APFRRTStar(RRTStar):
    def plan_step(self, iterations=50):
        if self.solved_path:
            return self.solved_path
        for _ in range(iterations):
            rnd = self.sample_free()
            nearest = self.nearest(self.node_list_start, rnd)
            apf_target = self.compute_standard_apf_target(nearest, rnd, self.goal_pos)
            nx, ny, nyaw, px, py, pyaw, direction = self.steer_kinematic(nearest, apf_target)

            if not check_path_collision(px, py, pyaw, self.outer, self.known_holes, self.dyn_obs):
                new_n = KinematicNode(nx, ny, nyaw, nearest, direction=direction)
                new_n.path_x, new_n.path_y, new_n.path_yaw = px, py, pyaw
                new_n.cost = self.evaluate_edge_cost(nearest, px, py, pyaw, direction)
                self.choose_parent_and_rewire(self.node_list_start, new_n)
                self.node_list_start.append(new_n)

                d_gap = dist((nx, ny), self.goal_pos)
                if d_gap <= self.connect_dist:
                    steps = max(25, int(d_gap * 2.0))
                    bx, by, byaw = self._build_bezier_points(
                        nx, ny, nyaw, direction,
                        self.goal_pos[0], self.goal_pos[1], self.goal_yaw, direction,
                        steps,
                    )
                    if not check_path_collision(bx, by, byaw, self.outer, self.known_holes, self.dyn_obs):
                        final_n = KinematicNode(self.goal_pos[0], self.goal_pos[1], self.goal_yaw, new_n, direction=direction)
                        final_n.path_x, final_n.path_y, final_n.path_yaw = bx, by, byaw
                        self.solved_path = self.extract_path(final_n)
                    else:
                        self.solved_path = self.extract_path(new_n)
                    return self.solved_path
        return None


# ==========================================
# 4. BI-APF-RRT*
# ==========================================
class BiAPFRRTStar(BiRRTStar):
    def plan_step(self, iterations=50):
        if self.solved_path:
            return self.solved_path
        for _ in range(iterations):
            # Cây T1 hướng về goal với APF
            rnd1 = self.sample_free()
            near1 = self.nearest(self.node_list_start, rnd1)
            apf1 = self.compute_standard_apf_target(near1, rnd1, self.goal_pos)
            nx1, ny1, nyaw1, px1, py1, pyaw1, dir1 = self.steer_kinematic(near1, apf1)

            if not check_path_collision(px1, py1, pyaw1, self.outer, self.known_holes, self.dyn_obs):
                new_n1 = KinematicNode(nx1, ny1, nyaw1, near1, direction=dir1)
                new_n1.path_x, new_n1.path_y, new_n1.path_yaw = px1, py1, pyaw1
                new_n1.cost = self.evaluate_edge_cost(near1, px1, py1, pyaw1, dir1)
                self.choose_parent_and_rewire(self.node_list_start, new_n1)
                self.node_list_start.append(new_n1)
                self.last_new_start = new_n1

                path = self.try_connect_trees(new_n1, self.node_list_start, self.node_list_goal)
                if path:
                    return path

            # Cây T2 hướng về node mới nhất của T1 với APF
            rnd2 = self.sample_free(goal_prob=0.0)
            near2 = self.nearest(self.node_list_goal, rnd2)
            t2_goal = (self.last_new_start.x, self.last_new_start.y)
            apf2 = self.compute_standard_apf_target(near2, rnd2, t2_goal)
            nx2, ny2, nyaw2, px2, py2, pyaw2, dir2 = self.steer_kinematic(near2, apf2)

            if not check_path_collision(px2, py2, pyaw2, self.outer, self.known_holes, self.dyn_obs):
                new_n2 = KinematicNode(nx2, ny2, nyaw2, near2, direction=dir2)
                new_n2.path_x, new_n2.path_y, new_n2.path_yaw = px2, py2, pyaw2
                new_n2.cost = self.evaluate_edge_cost(near2, px2, py2, pyaw2, dir2)
                self.choose_parent_and_rewire(self.node_list_goal, new_n2)
                self.node_list_goal.append(new_n2)

                path = self.try_connect_trees(new_n2, self.node_list_goal, self.node_list_start)
                if path:
                    return path
        return None


# ==========================================
# 5. MS-BI-RRT* (Huang et al., Scientific Reports 2025 - Alg. 6-7, Eqs. 1-23)
# ==========================================
class MSBiRRTStar(PaperPlannerKinematicBase):
    def __init__(self, start_state, goal_pos, goal_yaw, outer, known_holes, bounds, dyn_obs=None):
        super().__init__(start_state, goal_pos, goal_yaw, outer, known_holes, bounds, dyn_obs)
        # Algorithm 6: failCount tích lũy (không reset về 0)
        self.fail_count = 0
        self.fail_threshold = 25
        self.last_new_start = self.start

    def get_obstacle_density(self, pt, radius=25.0):
        """Tính mật độ vật cản cục bộ c và khoảng cách nhỏ nhất d_min tới tâm vật cản."""
        count = 0
        min_dist = float("inf")
        px, py = pt
        for cx, cy in self.hole_centroids:
            d = math.hypot(px - cx, py - cy)
            if d < min_dist:
                min_dist = d
            if d < radius:
                count += 1
        return count / 8.0, min_dist

    def get_dynamic_step_factor(self, pt):
        """Eq. (19): s = s_max * exp(-lambda * c)"""
        density, d_min = self.get_obstacle_density(pt)
        step_factor = max(0.35, math.exp(-0.6 * density))
        return step_factor, density, d_min

    def improved_apf_target(self, nearest, rnd, target_coord):
        """Section 3.1.4 (Eqs. 14-18): Improved APF gồm F_att(goal), F_att(rand), F_rep1 và F_rep2."""
        gx, gy = target_coord
        dx_g = gx - nearest.x
        dy_g = gy - nearest.y
        d_goal = math.hypot(dx_g, dy_g)
        if d_goal < 1e-6:
            return target_coord

        fx = 1.0 * dx_g + 0.6 * (rnd[0] - nearest.x)
        fy = 1.0 * dy_g + 0.6 * (rnd[1] - nearest.y)

        rho0 = self.apf_rho0
        k_r = 1000.0
        n_ng_x = dx_g / d_goal
        n_ng_y = dy_g / d_goal

        for cx, cy in self.hole_centroids:
            dx_o = nearest.x - cx
            dy_o = nearest.y - cy
            d_obs = math.hypot(dx_o, dy_o)
            if 0.5 < d_obs <= rho0:
                inv_diff = (1.0 / d_obs) - (1.0 / rho0)
                f_rep1 = k_r * inv_diff * ((d_goal / rho0) ** 2) / (d_obs * d_obs)
                f_rep2 = k_r * (inv_diff ** 2) * (d_goal / rho0)
                fx += f_rep1 * (dx_o / d_obs) + f_rep2 * n_ng_x
                fy += f_rep1 * (dy_o / d_obs) + f_rep2 * n_ng_y

        return (nearest.x + fx, nearest.y + fy)

    def local_translational_expansion(self, nearest, target_coord, step_factor):
        """Section 3.1.3 (Fig. 4, Eqs. 3-4): Dịch ngang đoạn va chạm GI sang bên ít vật cản hơn."""
        gx, gy = nearest.x, nearest.y
        dx = target_coord[0] - gx
        dy = target_coord[1] - gy
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            return None

        hx, hy = dx / norm, dy / norm
        s_len = max(2.0, 4.0 * step_factor)
        ix, iy = gx + hx * s_len, gy + hy * s_len

        left_n = (-hy, hx)
        right_n = (hy, -hx)

        c_left, _ = self.get_obstacle_density((ix + left_n[0] * s_len, iy + left_n[1] * s_len))
        c_right, _ = self.get_obstacle_density((ix + right_n[0] * s_len, iy + right_n[1] * s_len))
        ordered_normals = (left_n, right_n) if c_left <= c_right else (right_n, left_n)

        alpha = 0.25
        for nx_v, ny_v in ordered_normals:
            vx = (0.5 + alpha) * nx_v + (0.5 - alpha) * hx
            vy = (0.5 + alpha) * ny_v + (0.5 - alpha) * hy
            v_norm = math.hypot(vx, vy)
            if v_norm < 1e-6:
                continue
            dvx = s_len * (vx / v_norm)
            dvy = s_len * (vy / v_norm)

            for cand_pt in ((ix + dvx, iy + dvy), (gx + dvx, gy + dvy)):
                res = self.steer_kinematic(nearest, cand_pt, step_factor, allow_random_reverse=False)
                if not check_path_collision(res[3], res[4], res[5], self.outer, self.known_holes, self.dyn_obs):
                    return res
        return None

    def evaluate_edge_cost(self, parent_node, path_x, path_y, path_yaw, direction):
        """Eq. (20): Hàm chi phí đa nhân tố (độ dài + góc rẽ theta + mật độ c + e^-d_min)."""
        energy = self.calc_kinematic_energy(parent_node, path_x, path_y, path_yaw, direction)
        mid_idx = len(path_x) // 2
        density, d_min = self.get_obstacle_density((path_x[mid_idx], path_y[mid_idx]))
        theta = abs(normalize_angle(path_yaw[-1] - parent_node.yaw))
        return parent_node.cost + energy + (2.0 * density) + (3.0 * theta) + (10.0 * math.exp(-d_min / 15.0))

    def _expand_one_tree(self, t_src, target_coord):
        """Algorithm 7 (ExpandTree): Lập lịch 3 chế độ Direct -> Local Translational -> Improved APF."""
        rnd = self.sample_free()
        p_bias = 1.0 if self.fail_count <= self.fail_threshold else (self.fail_threshold / self.fail_count)

        # Case 1: Random() <= P -> Direct Expansion từ node gần mục tiêu nhất
        if random.random() <= p_bias:
            nearest_goal = self.nearest(t_src, target_coord)
            step_factor, _, _ = self.get_dynamic_step_factor((nearest_goal.x, nearest_goal.y))

            res = self.steer_kinematic(nearest_goal, target_coord, step_factor, allow_random_reverse=False)
            if not check_path_collision(res[3], res[4], res[5], self.outer, self.known_holes, self.dyn_obs):
                return nearest_goal, res

            # Va chạm -> tăng failCount tích lũy và thử Local Translational Expansion
            self.fail_count += 1
            trans_res = self.local_translational_expansion(nearest_goal, target_coord, step_factor)
            if trans_res is not None:
                return nearest_goal, trans_res

        # Case 2 (hoặc Case 1 thất bại cả 2 mode): Improved APF từ node gần rnd
        nearest_rnd = self.nearest(t_src, rnd)
        step_factor, _, _ = self.get_dynamic_step_factor((nearest_rnd.x, nearest_rnd.y))
        apf_target = self.improved_apf_target(nearest_rnd, rnd, target_coord)

        res = self.steer_kinematic(nearest_rnd, apf_target, step_factor, allow_random_reverse=True)
        if not check_path_collision(res[3], res[4], res[5], self.outer, self.known_holes, self.dyn_obs):
            return nearest_rnd, res

        return None

    def plan_step(self, iterations=50):
        if self.solved_path:
            return self.solved_path

        for _ in range(iterations):
            # 1. Mở rộng Cây Start (T1) hướng về p_goal
            exp1 = self._expand_one_tree(self.node_list_start, self.goal_pos)
            if exp1 is not None:
                parent1, (nx, ny, nyaw, px, py, pyaw, direction) = exp1
                new_n1 = KinematicNode(nx, ny, nyaw, parent1, direction=direction)
                new_n1.path_x, new_n1.path_y, new_n1.path_yaw = px, py, pyaw
                new_n1.cost = self.evaluate_edge_cost(parent1, px, py, pyaw, direction)
                self.choose_parent_and_rewire(self.node_list_start, new_n1)
                self.node_list_start.append(new_n1)
                self.last_new_start = new_n1

                path = self.try_connect_trees(new_n1, self.node_list_start, self.node_list_goal)
                if path:
                    return path

            # 2. Mở rộng Cây Goal (T2) hướng về node mới nhất của T1 (Section 3.3)
            t2_target = (self.last_new_start.x, self.last_new_start.y)
            exp2 = self._expand_one_tree(self.node_list_goal, t2_target)
            if exp2 is not None:
                parent2, (nx, ny, nyaw, px, py, pyaw, direction) = exp2
                new_n2 = KinematicNode(nx, ny, nyaw, parent2, direction=direction)
                new_n2.path_x, new_n2.path_y, new_n2.path_yaw = px, py, pyaw
                new_n2.cost = self.evaluate_edge_cost(parent2, px, py, pyaw, direction)
                self.choose_parent_and_rewire(self.node_list_goal, new_n2)
                self.node_list_goal.append(new_n2)

                path = self.try_connect_trees(new_n2, self.node_list_goal, self.node_list_start)
                if path:
                    return path

        return None