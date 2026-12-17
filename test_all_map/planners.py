import heapq
import math
import random
import sys
from config import (
    DUBINS_CONNECT_DIST,
    GOAL_RADIUS,
    MAX_STEER,
    MCPP_C,
    MIN_TURN_RADIUS,
    PROB_REVERSE,
    RRT_GOAL_PROB,
    WEIGHT_STEER_SMOOTH,
    WEIGHT_TRAJ_ANGLE,
    get_mcpp_profile,
)
from core_math import (
    calc_trajectory_angle_cost,
    dist,
    get_nearest_waypoint_tangent,
    normalize_angle,
    reeds_shepp_planning,
    simulate_step,
)
from environment import check_path_collision

sys.setrecursionlimit(5000)

_RAD_12 = math.radians(12.0)
_RAD_95 = math.radians(95.0)
_NEIGHBORS_8 = (
    (0, 1, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (-1, 0, 1.0),
    (1, 1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)


def angle_between_vectors(v1, v2):
    """Tính góc giữa 2 vector (radian)."""
    mag1 = math.hypot(v1[0], v1[1])
    mag2 = math.hypot(v2[0], v2[1])
    denom = mag1 * mag2
    if denom == 0.0:
        return 0.0
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    return math.acos(max(-1.0, min(1.0, dot / denom)))


def amugopia_sabo_ordering(start_pos, goals):
    if not goals:
        return []
    unvisited = goals.copy()
    ordered_path = []
    current = start_pos

    all_nodes = [start_pos] + goals
    n_all = len(all_nodes)
    centroid = (
        sum(p[0] for p in all_nodes) / n_all,
        sum(p[1] for p in all_nodes) / n_all,
    )

    while unvisited:
        unvisited.sort(key=lambda p: math.hypot(p[0] - current[0], p[1] - current[1]))
        if len(unvisited) < 3:
            next_node = unvisited.pop(0)
            ordered_path.append(next_node)
            current = next_node
            continue

        pot1, pot2, temp_goal = unvisited[0], unvisited[1], unvisited[2]

        r = (current[0] - centroid[0], current[1] - centroid[1])
        s1 = (pot1[0] - centroid[0], pot1[1] - centroid[1])
        s2 = (pot2[0] - centroid[0], pot2[1] - centroid[1])
        alpha1 = angle_between_vectors(r, s1)
        alpha2 = angle_between_vectors(r, s2)

        t = (current[0] - start_pos[0], current[1] - start_pos[1])
        u1 = (pot1[0] - start_pos[0], pot1[1] - start_pos[1])
        u2 = (pot2[0] - start_pos[0], pot2[1] - start_pos[1])
        beta1 = angle_between_vectors(t, u1)
        beta2 = angle_between_vectors(t, u2)

        w = (temp_goal[0] - current[0], temp_goal[1] - current[1])
        v1 = (pot1[0] - current[0], pot1[1] - current[1])
        v2 = (pot2[0] - current[0], pot2[1] - current[1])
        gamma1 = angle_between_vectors(v1, w)
        gamma2 = angle_between_vectors(v2, w)

        if alpha1 > alpha2 and gamma1 < gamma2 and beta1 > beta2:
            next_node = pot2
        else:
            next_node = pot1

        ordered_path.append(next_node)
        unvisited.remove(next_node)
        current = next_node

    return ordered_path


def get_topological_path(start_pos, goal_pos, bounds, clearance_func, grid_res=2.0):
    """Tầng 2: Tìm đường dẫn xương sống bằng A* có phạt khoảng trống an toàn."""
    start_grid = (int(start_pos[0] // grid_res), int(start_pos[1] // grid_res))
    goal_grid = (int(goal_pos[0] // grid_res), int(goal_pos[1] // grid_res))
    gx, gy = goal_grid

    open_set = [(0.0, start_grid)]
    came_from = {}
    g_score = {start_grid: 0.0}

    best_node = start_grid
    min_h = math.hypot(start_grid[0] - gx, start_grid[1] - gy)

    while open_set:
        _, current = heapq.heappop(open_set)
        cx, cy = current
        h_curr = math.hypot(cx - gx, cy - gy)

        if h_curr < min_h:
            min_h = h_curr
            best_node = current

        if current == goal_grid or h_curr < 2.0:
            best_node = current
            break

        curr_g = g_score[current]
        for dx, dy, step_cost in _NEIGHBORS_8:
            nxt = (cx + dx, cy + dy)
            clearance = clearance_func((nxt[0] * grid_res, nxt[1] * grid_res))
            if clearance < 1.0:
                continue

            penalty = (5.0 - clearance) * 10.0 if clearance < 5.0 else 0.0
            tentative_g = curr_g + step_cost + penalty

            if tentative_g < g_score.get(nxt, float("inf")):
                came_from[nxt] = current
                g_score[nxt] = tentative_g
                f_score = tentative_g + math.hypot(nxt[0] - gx, nxt[1] - gy)
                heapq.heappush(open_set, (f_score, nxt))

    path = []
    curr = best_node
    while curr in came_from:
        path.append((curr[0] * grid_res, curr[1] * grid_res))
        curr = came_from[curr]
    path.reverse()

    if not path:
        return [goal_pos]

    smoothed = path
    for _ in range(5):
        n_pts = len(smoothed)
        if n_pts < 3:
            break
        temp = [smoothed[0]]
        for i in range(1, n_pts - 1):
            nx = smoothed[i][0] * 0.5 + (smoothed[i - 1][0] + smoothed[i + 1][0]) * 0.25
            ny = smoothed[i][1] * 0.5 + (smoothed[i - 1][1] + smoothed[i + 1][1]) * 0.25
            temp.append((nx, ny))
        temp.append(smoothed[-1])
        smoothed = temp

    return smoothed + [goal_pos]


class Node:
    def __init__(self, x, y, yaw, parent=None, is_dubins=False, direction=1, steer=0.0, cost=0.0):
        self.x = x
        self.y = y
        self.yaw = yaw
        self.parent = parent
        self.path_x = []
        self.path_y = []
        self.path_yaw = []
        self.is_dubins = is_dubins
        self.direction = direction
        self.steer = steer
        self.cost = cost


class KinematicRRT:
    def __init__(self, start, goal_pos, goal_yaw, outer, known_holes, bounds, dyn_obs=None, waypoints=None):
        self.start = Node(start[0], start[1], start[2])
        self.goal_pos = goal_pos
        self.goal_yaw = goal_yaw
        self.outer = outer
        self.known_holes = known_holes
        self.min_x, self.max_x, self.min_y, self.max_y = bounds
        self.node_list = [self.start]
        self.dyn_obs = None
        self.waypoints = waypoints

    def plan_step(self):
        if random.random() < RRT_GOAL_PROB:
            rnd = (self.goal_pos[0], self.goal_pos[1])
        else:
            rnd = (random.uniform(self.min_x, self.max_x), random.uniform(self.min_y, self.max_y))

        rx, ry = rnd
        nearest = min(self.node_list, key=lambda n: (n.x - rx) ** 2 + (n.y - ry) ** 2)

        target_yaw = math.atan2(ry - nearest.y, rx - nearest.x)
        if self.waypoints and len(self.waypoints) >= 2:
            wp_yaw = get_nearest_waypoint_tangent(nearest.x, nearest.y, self.waypoints)
            if wp_yaw is not None:
                target_yaw = normalize_angle(wp_yaw + 0.4 * normalize_angle(target_yaw - wp_yaw))

        if random.random() < PROB_REVERSE:
            direction = -1
            diff = normalize_angle(target_yaw - (nearest.yaw + math.pi))
        else:
            direction = 1
            diff = normalize_angle(target_yaw - nearest.yaw)

        steer = max(-MAX_STEER, min(MAX_STEER, diff))
        nx, ny, nyaw, px, py, pyaw = simulate_step(nearest.x, nearest.y, nearest.yaw, steer, direction)

        if not check_path_collision(px, py, pyaw, self.outer, self.known_holes, self.dyn_obs):
            angle_cost = calc_trajectory_angle_cost(
                px, py, pyaw, self.waypoints,
                curr_steer=steer,
                prev_steer=nearest.steer,
                w_angle=WEIGHT_TRAJ_ANGLE,
                w_smooth=WEIGHT_STEER_SMOOTH,
            )
            new_cost = nearest.cost + dist((nearest.x, nearest.y), (nx, ny)) + angle_cost
            new_node = Node(nx, ny, nyaw, nearest, is_dubins=False, direction=direction, steer=steer, cost=new_cost)
            new_node.path_x, new_node.path_y, new_node.path_yaw = px, py, pyaw
            self.node_list.append(new_node)

            d_goal = dist((nx, ny), self.goal_pos)
            if d_goal <= DUBINS_CONNECT_DIST:
                dpath = reeds_shepp_planning(
                    nx, ny, nyaw, self.goal_pos[0], self.goal_pos[1], self.goal_yaw, MIN_TURN_RADIUS
                )
                if dpath and not check_path_collision(dpath.x, dpath.y, dpath.yaw, self.outer, self.known_holes, self.dyn_obs):
                    goal_node = Node(self.goal_pos[0], self.goal_pos[1], self.goal_yaw, new_node, is_dubins=True)
                    goal_node.path_x, goal_node.path_y, goal_node.path_yaw = dpath.x, dpath.y, dpath.yaw
                    return self.extract_path(goal_node)

            if d_goal < GOAL_RADIUS:
                return self.extract_path(new_node)
        return None

    def extract_path(self, node):
        full_path = []
        while node.parent:
            points = list(zip(node.path_x, node.path_y, node.path_yaw))
            full_path.insert(0, {"points": points, "is_dubins": node.is_dubins, "direction": node.direction})
            node = node.parent
        return full_path


class KinematicMCPP:
    class VNode:
        def __init__(self, state, wp_idx=0, is_dubins=False, direction=1, steer=0.0, rev_streak=0):
            self.state = state
            self.wp_idx = wp_idx
            self.N = 0
            self.children = {}
            self.parent_node = None
            self.path_x = []
            self.path_y = []
            self.path_yaw = []
            self.is_dubins = is_dubins
            self.direction = direction
            self.steer = steer
            self.rev_streak = rev_streak
            self.fully_expanded = False

    class QNode:
        def __init__(self, parent, action):
            self.parent = parent
            self.action = action
            self.n = 0
            self.Q = 0.0
            self.child_v = None
            self.is_dead = False

    def __init__(self, start, goal_pos, goal_yaw, outer, known_holes, bounds, waypoints, dyn_obs=None):
        self.root = self.VNode(start, wp_idx=0, steer=0.0, rev_streak=0)
        self.goal_pos = goal_pos
        self.goal_yaw = goal_yaw
        self.outer = outer
        self.known_holes = known_holes
        self.bounds = bounds
        self.dyn_obs = dyn_obs
        self.node_list = [self.root]
        self.grid_visits = {}
        self.waypoints = waypoints
        self.exhausted = False

        profile = get_mcpp_profile(bounds)
        self.macro_steps = profile["MACRO_STEPS"]
        self.lookahead_dist = profile["LOOKAHEAD_DIST"]
        self.expand_wp_scan = profile["EXPAND_WP_SCAN"]
        self.simq_wp_scan = profile["SIMQ_WP_SCAN"]
        self.grid_res_xy = profile["GRID_RES_XY"]
        self.grid_res_yaw = profile["GRID_RES_YAW"]
        self.rs_wp_left = profile["RS_WP_LEFT"]
        self.rs_max_dist = profile["RS_MAX_DIST"]
        self.corridor_width = profile["CORRIDOR_WIDTH"]
        self.max_rev_streak = 4

    def macro_step(self, sx, sy, syaw, steer, direction, num_steps=None):
        if num_steps is None:
            num_steps = self.macro_steps + 1 if direction == -1 else self.macro_steps
        cx, cy, cyaw = sx, sy, syaw
        full_px, full_py, full_pyaw = [], [], []
        for _ in range(num_steps):
            nx, ny, nyaw, px, py, pyaw = simulate_step(cx, cy, cyaw, steer, direction)
            full_px.extend(px)
            full_py.extend(py)
            full_pyaw.extend(pyaw)
            cx, cy, cyaw = nx, ny, nyaw
        return cx, cy, cyaw, full_px, full_py, full_pyaw

    def get_action_ucb(self, v):
        best_s = -float("inf")
        best_a = None
        ucb_c = MCPP_C * 2.5
        log_n = math.log(max(1, v.N))

        for a, q in v.children.items():
            if q.is_dead:
                continue
            if q.n == 0:
                return a, q
            s = q.Q + ucb_c * math.sqrt(log_n / q.n)
            if s > best_s:
                best_s = s
                best_a = (a, q)

        return best_a

    def expand(self, v):
        cx, cy, cyaw = v.state
        n_wp = len(self.waypoints)

        min_dist = float("inf")
        closest_idx = v.wp_idx
        search_end = min(n_wp, v.wp_idx + self.expand_wp_scan)
        for i in range(v.wp_idx, search_end):
            wp = self.waypoints[i]
            d = math.hypot(cx - wp[0], cy - wp[1])
            if d < min_dist:
                min_dist = d
                closest_idx = i

        v.wp_idx = closest_idx

        if min_dist > self.corridor_width * 5.0 and v is not self.root:
            v.fully_expanded = True
            return None

        target_idx = closest_idx
        while target_idx < n_wp - 1:
            wp = self.waypoints[target_idx]
            if math.hypot(cx - wp[0], cy - wp[1]) < self.lookahead_dist:
                target_idx += 1
            else:
                break

        if target_idx < n_wp:
            guide_x, guide_y = self.waypoints[target_idx]
        else:
            guide_x, guide_y = self.goal_pos[0], self.goal_pos[1]

        angle_to_target = math.atan2(guide_y - cy, guide_x - cx)
        diff_head = normalize_angle(angle_to_target - cyaw)
        diff_tail = normalize_angle(angle_to_target - (cyaw + math.pi))

        ideal_head_steer = max(-MAX_STEER, min(MAX_STEER, diff_head))
        ideal_tail_steer = max(-MAX_STEER, min(MAX_STEER, -diff_tail))

        if closest_idx < n_wp - 1:
            wp_curr = self.waypoints[closest_idx]
            wp_next = self.waypoints[closest_idx + 1]
            wp_tangent = math.atan2(wp_next[1] - wp_curr[1], wp_next[0] - wp_curr[0])
            tangent_diff = normalize_angle(wp_tangent - cyaw)
            parallel_steer = max(-MAX_STEER, min(MAX_STEER, tangent_diff))
        else:
            tangent_diff = 0.0
            parallel_steer = 0.0

        candidates = []
        if abs(diff_head) < _RAD_12 and abs(tangent_diff) < _RAD_12:
            candidates.append((0.0, 1))

        candidates.extend([
            (ideal_head_steer, 1),
            (parallel_steer, 1),
            (max(-MAX_STEER, min(MAX_STEER, ideal_head_steer + 0.25)), 1),
            (max(-MAX_STEER, min(MAX_STEER, ideal_head_steer - 0.25)), 1),
            (MAX_STEER, 1),
            (-MAX_STEER, 1),
            (0.0, 1),
        ])

        if v.rev_streak < self.max_rev_streak:
            rev_options = [
                (ideal_tail_steer, -1),
                (-MAX_STEER if diff_head > 0.0 else MAX_STEER, -1),
                (MAX_STEER if diff_head > 0.0 else -MAX_STEER, -1),
                (0.0, -1),
                (max(-MAX_STEER, min(MAX_STEER, ideal_tail_steer + 0.25)), -1),
                (max(-MAX_STEER, min(MAX_STEER, ideal_tail_steer - 0.25)), -1),
            ]
            if abs(diff_head) > _RAD_95 and v.rev_streak < 3:
                candidates = rev_options + candidates
            else:
                candidates.extend(rev_options)

        # 1. Luôn thử các nhánh bước tiêu chuẩn trước
        seen = set()
        for s, d_val in candidates:
            actual_steps = self.macro_steps + 1 if d_val == -1 else self.macro_steps
            action_key = (round(s, 2), d_val, actual_steps)
            if action_key in seen or action_key in v.children:
                continue
            seen.add(action_key)

            _, _, _, px, py, pyaw = self.macro_step(
                cx, cy, cyaw, action_key[0], action_key[1], num_steps=actual_steps
            )
            if not check_path_collision(px, py, pyaw, self.outer, self.known_holes, self.dyn_obs):
                v.children[action_key] = self.QNode(v, action_key)
                return action_key

        # 2. Chỉ thử bước ngắn (1 step) khi không có nhánh tiến tiêu chuẩn nào sống sót (kẹt khe hẹp)
        has_alive_std_forward = any(
            k[1] == 1 and k[2] > 1 and not q.is_dead
            for k, q in v.children.items()
        )
        if not has_alive_std_forward:
            tight_candidates = (
                (ideal_head_steer, 1),
                (parallel_steer, 1),
                (MAX_STEER, 1),
                (-MAX_STEER, 1),
                (0.0, 1),
            )
            for s, d_val in tight_candidates:
                action_key = (round(s, 2), d_val, 1)
                if action_key in v.children:
                    continue
                _, _, _, px, py, pyaw = self.macro_step(
                    cx, cy, cyaw, action_key[0], action_key[1], num_steps=1
                )
                if not check_path_collision(px, py, pyaw, self.outer, self.known_holes, self.dyn_obs):
                    v.children[action_key] = self.QNode(v, action_key)
                    return action_key

        v.fully_expanded = True
        return None

    def sim_v(self, v, d):
        waypoints_left = len(self.waypoints) - 1 - v.wp_idx
        dist_to_goal = math.hypot(v.state[0] - self.goal_pos[0], v.state[1] - self.goal_pos[1])

        if d <= 0 or dist_to_goal < GOAL_RADIUS:
            return -(waypoints_left * 30.0 + dist_to_goal)

        if not v.fully_expanded:
            act = self.expand(v)
            if act:
                return self.sim_q(v.children[act], d - 1)

        res = self.get_action_ucb(v)
        if res:
            return self.sim_q(res[1], d - 1)

        return None

    def sim_q(self, q, d):
        if not q.child_v:
            steer, direction, step_cnt = q.action
            nx, ny, nyaw, px, py, pyaw = self.macro_step(
                q.parent.state[0],
                q.parent.state[1],
                q.parent.state[2],
                steer,
                direction,
                num_steps=step_cnt,
            )

            new_rev_streak = (q.parent.rev_streak + 1) if direction == -1 else 0
            n_wp = len(self.waypoints)
            closest_idx = q.parent.wp_idx

            if direction == 1 or new_rev_streak <= 3:
                min_wp_dist = float("inf")
                scan_limit = self.simq_wp_scan if direction == 1 else max(2, self.simq_wp_scan // 2)
                search_end = min(n_wp, q.parent.wp_idx + scan_limit)
                for i in range(q.parent.wp_idx, search_end):
                    wp = self.waypoints[i]
                    d_wp = math.hypot(nx - wp[0], ny - wp[1])
                    if d_wp < min_wp_dist:
                        min_wp_dist = d_wp
                        closest_idx = i
            else:
                wp = self.waypoints[closest_idx]
                min_wp_dist = math.hypot(nx - wp[0], ny - wp[1])

            child = self.VNode(
                (nx, ny, nyaw),
                wp_idx=closest_idx,
                is_dubins=False,
                direction=direction,
                steer=steer,
                rev_streak=new_rev_streak,
            )
            child.parent_node = q.parent
            child.path_x, child.path_y, child.path_yaw = px, py, pyaw
            q.child_v = child
            self.node_list.append(child)

            waypoints_left = n_wp - 1 - closest_idx
            dist_to_goal = dist((nx, ny), self.goal_pos)

            cell_xy = self.grid_res_xy * 0.5
            gid = (
                int(nx // cell_xy),
                int(ny // cell_xy),
                int(math.degrees(normalize_angle(nyaw)) // 8.0),
            )
            if gid in self.grid_visits:
                q.is_dead = True
                return -(waypoints_left * 30.0 + min_wp_dist * 20.0 + 100.0)
            self.grid_visits[gid] = True

            if waypoints_left <= self.rs_wp_left and dist_to_goal < self.rs_max_dist:
                dpath = reeds_shepp_planning(
                    nx, ny, nyaw, self.goal_pos[0], self.goal_pos[1], self.goal_yaw, MIN_TURN_RADIUS
                )
                if dpath and not check_path_collision(dpath.x, dpath.y, dpath.yaw, self.outer, self.known_holes, self.dyn_obs):
                    goal_v = self.VNode(
                        (self.goal_pos[0], self.goal_pos[1], self.goal_yaw),
                        wp_idx=n_wp - 1,
                        is_dubins=True,
                        steer=0.0,
                    )
                    goal_v.parent_node = child
                    goal_v.path_x, goal_v.path_y, goal_v.path_yaw = dpath.x, dpath.y, dpath.yaw
                    goal_v.direction = -1 if any(l < 0 for l in dpath.lengths) else 1
                    self.node_list.append(goal_v)
                    return 50000.0

            raw_angle_cost = calc_trajectory_angle_cost(
                px, py, pyaw, self.waypoints,
                curr_steer=steer,
                prev_steer=q.parent.steer,
                w_angle=WEIGHT_TRAJ_ANGLE,
                w_smooth=WEIGHT_STEER_SMOOTH,
            )

            if direction == 1:
                angle_cost = raw_angle_cost
                reverse_penalty = 0.0
            else:
                angle_cost = raw_angle_cost * 0.35
                reverse_penalty = 12.0 * (new_rev_streak ** 1.5)

            cw = self.corridor_width
            if min_wp_dist <= cw:
                corridor_cost = min_wp_dist * 3.0
            else:
                corridor_cost = cw * 3.0 + (min_wp_dist - cw) * 20.0

            return -(waypoints_left * 30.0 + corridor_cost + angle_cost + reverse_penalty)

        r = self.sim_v(q.child_v, d)
        if r is None:
            q.is_dead = True
            waypoints_left = len(self.waypoints) - 1 - q.child_v.wp_idx
            return -(waypoints_left * 30.0 + 300.0)

        q.n += 1
        q.Q += (r - q.Q) / q.n
        q.parent.N += 1
        return r

    def plan_step(self, iterations=50):
        for _ in range(iterations):
            res = self.sim_v(self.root, 1000)
            if res is None:
                self.exhausted = True
                break

        last_wp_idx = len(self.waypoints) - 1
        best_node = None
        for node in self.node_list:
            if node.is_dubins:
                best_node = node
                break
            if (last_wp_idx - node.wp_idx) <= 2 and dist(node.state[:2], self.goal_pos) < GOAL_RADIUS:
                if best_node is None:
                    best_node = node

        if best_node and best_node is not self.root:
            return self.extract_path(best_node)
        return None

    def extract_path(self, node):
        full_path = []
        curr = node
        while curr and curr.parent_node:
            points = list(zip(curr.path_x, curr.path_y, curr.path_yaw))
            full_path.insert(0, {"points": points, "is_dubins": curr.is_dubins, "direction": curr.direction})
            curr = curr.parent_node
        return full_path