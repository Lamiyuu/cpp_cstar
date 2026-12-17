import heapq
import math
import numpy as np

try:
    from scipy.interpolate import splev, splprep
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

from config import CAR_WIDTH
from core_math import point_in_polygon, point_to_segment_dist
from environment import check_collision_with_index

_NEIGHBORS_8 = (
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)
_NEIGHBORS_16 = _NEIGHBORS_8 + (
    (-2, -1), (-2, 1), (-1, -2), (-1, 2),
    (1, -2), (1, 2), (2, -1), (2, 1),
)
_REGIONS_5 = {
    1: ((0, 1), (1, 2), (1, 1), (2, 1), (1, 0)),
    2: ((1, 0), (2, -1), (1, -1), (1, -2), (0, -1)),
    3: ((0, -1), (-1, -2), (-1, -1), (-2, -1), (-1, 0)),
    4: ((-1, 0), (-2, 1), (-1, 1), (-1, 2), (0, 1)),
}


def _build_grid(bounds, outer_poly, known_holes, grid_res=1.5):
    min_x, max_x, min_y, max_y = bounds
    w = int(math.ceil((max_x - min_x) / grid_res)) + 1
    h = int(math.ceil((max_y - min_y) / grid_res)) + 1
    grid = np.zeros((h, w), dtype=np.uint8)
    inflate = CAR_WIDTH * 0.5

    hole_bboxes = []
    for poly in known_holes:
        if not poly:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        hole_bboxes.append(
            (poly, min(xs) - inflate, max(xs) + inflate, min(ys) - inflate, max(ys) + inflate)
        )

    for r in range(h):
        wy = min_y + r * grid_res
        for c in range(w):
            wx = min_x + c * grid_res
            if outer_poly and not point_in_polygon((wx, wy), outer_poly):
                grid[r, c] = 1
                continue
            blocked = False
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

    return grid, (min_x, min_y)


def _nearest_free_cell(grid, rc, max_radius=4):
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


def _is_segment_obb_free(p1, p2, outer_poly, known_holes, step=0.5):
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
    return True


def _resample_polyline(points, step=2.0):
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


def get_hansa_topological_path(
    start_pos,
    goal_pos,
    bounds,
    outer_poly,
    known_holes,
    grid_res=1.5,
    d_switch_ratio=0.20,
    rho_dense=0.30,
    resample_step=2.0,
):
    """
    Hierarchical Adaptive Neighborhood Search A* (Cheng et al., Robotica 2026)
    - Chuyen pha dong 16-lan can / 5-lan can theo D_switch (20%) & rho_dense (0.30)
    - Dual heuristic: h1 (Euclidean-Octile) va h2 = q(n) * Euclidean
    - Toi uu 2 giai doan: Online Straightening + Global Pruning (OBB) + Cubic B-Spline
    """
    grid, origin = _build_grid(bounds, outer_poly, known_holes, grid_res=grid_res)
    H, W = grid.shape
    d_switch = d_switch_ratio * max(H, W)

    def w2g(pt):
        c = int(round((pt[0] - origin[0]) / grid_res))
        r = int(round((pt[1] - origin[1]) / grid_res))
        return _nearest_free_cell(grid, (r, c))

    def g2w(rc):
        return (origin[0] + rc[1] * grid_res, origin[1] + rc[0] * grid_res)

    def los_grid(a, b):
        dr, dc = b[0] - a[0], b[1] - a[1]
        steps = max(2, int(math.ceil(math.hypot(dr, dc) * 3.0)))
        for i in range(steps + 1):
            t = i / steps
            rr = int(round(a[0] + t * dr))
            cc = int(round(a[1] + t * dc))
            if not (0 <= rr < H and 0 <= cc < W) or grid[rr, cc] == 1:
                return False
        return True

    def local_density(r, c):
        obs = 0
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                rr, cc = r + dr, c + dc
                if not (0 <= rr < H and 0 <= cc < W) or grid[rr, cc] == 1:
                    obs += 1
        return obs / 25.0

    start = w2g(start_pos)
    goal = w2g(goal_pos)
    d2 = max(1e-6, math.hypot(goal[0] - start[0], goal[1] - start[1]))

    open_heap = [(0.0, start)]
    g_score = {start: 0.0}
    came_from = {}
    closed = set()
    best_node = start
    min_h = d2

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur in closed:
            continue
        closed.add(cur)

        # Giai doan 1: Online Straightening
        while cur in came_from:
            parent = came_from[cur]
            if parent not in came_from:
                break
            gp = came_from[parent]
            if los_grid(gp, cur):
                new_g = g_score[gp] + math.hypot(cur[0] - gp[0], cur[1] - gp[1])
                if new_g <= g_score[cur] + 1e-6:
                    came_from[cur] = gp
                    g_score[cur] = new_g
                    continue
            break

        h_cur = math.hypot(goal[0] - cur[0], goal[1] - cur[1])
        if h_cur < min_h:
            min_h = h_cur
            best_node = cur
        if cur == goal or h_cur < 1.5:
            best_node = cur
            break

        rho = local_density(cur[0], cur[1])
        is_approach = (h_cur <= d_switch) or (rho > rho_dense)

        if is_approach:
            ang = math.atan2(goal[0] - cur[0], goal[1] - cur[1])
            if 0.0 <= ang < math.pi * 0.5:
                reg = 1
            elif math.pi * 0.5 <= ang <= math.pi:
                reg = 2
            elif -math.pi <= ang < -math.pi * 0.5:
                reg = 3
            else:
                reg = 4
            offsets = _REGIONS_5[reg]
        else:
            offsets = _NEIGHBORS_16

        valid = []
        for dr, dc in offsets:
            nr, nc = cur[0] + dr, cur[1] + dc
            if 0 <= nr < H and 0 <= nc < W and grid[nr, nc] == 0:
                if abs(dr) + abs(dc) > 1 and not los_grid(cur, (nr, nc)):
                    continue
                valid.append((nr, nc, math.hypot(dr, dc)))

        if is_approach and len(valid) < 2:
            valid = [
                (cur[0] + dr, cur[1] + dc, math.hypot(dr, dc))
                for dr, dc in _NEIGHBORS_8
                if 0 <= cur[0] + dr < H and 0 <= cur[1] + dc < W and grid[cur[0] + dr, cur[1] + dc] == 0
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
                p1 = math.hypot(goal[0] - nr, goal[1] - nc)
                gamma = min(1.0, p1 / d2)
                if is_approach:
                    vx, vy = nc - cur[1], nr - cur[0]
                    gx, gy = goal[1] - cur[1], goal[0] - cur[0]
                    denom = math.hypot(vx, vy) * math.hypot(gx, gy)
                    cos_mu = max(-1.0, min(1.0, (vx * gx + vy * gy) / denom)) if denom > 1e-6 else 1.0
                    h_val = (1.0 + rho * gamma * ((1.0 - cos_mu) * 0.5)) * p1
                else:
                    dr_g, dc_g = abs(goal[0] - nr), abs(goal[1] - nc)
                    p2 = max(dr_g, dc_g) + (math.sqrt(2.0) - 1.0) * min(dr_g, dc_g)
                    h_val = (1.0 - gamma) * p1 + gamma * p2
                heapq.heappush(open_heap, (tg + h_val, nxt))

    raw_grid = []
    curr = best_node
    while curr in came_from:
        raw_grid.append(curr)
        curr = came_from[curr]
    raw_grid.append(start)
    raw_grid.reverse()
    if len(raw_grid) < 2:
        return [start_pos, goal_pos]

    world_pts = [g2w(rc) for rc in raw_grid]
    world_pts[0] = (float(start_pos[0]), float(start_pos[1]))
    world_pts[-1] = (float(goal_pos[0]), float(goal_pos[1]))

    # Giai doan 2a: Global Pruning bang OBB cua MCPP
    pruned = [world_pts[0]]
    idx = 0
    while idx < len(world_pts) - 1:
        farthest = idx + 1
        for j in range(len(world_pts) - 1, idx + 1, -1):
            if _is_segment_obb_free(world_pts[idx], world_pts[j], outer_poly, known_holes, step=0.5):
                farthest = j
                break
        pruned.append(world_pts[farthest])
        idx = farthest

    # Giai doan 2b: Cubic B-Spline + kiem tra va cham OBB quay lui
    final_pts = pruned
    if HAS_SCIPY and len(pruned) >= 4:
        try:
            arr = np.array(pruned)
            tck, _ = splprep([arr[:, 0], arr[:, 1]], k=3, s=0.0)
            u = np.linspace(0.0, 1.0, max(len(pruned) * 5, 30))
            xs, ys = splev(u, tck)
            cand = list(zip(xs.tolist(), ys.tolist()))
            if all(
                _is_segment_obb_free(cand[i], cand[i + 1], outer_poly, known_holes, step=0.5)
                for i in range(len(cand) - 1)
            ):
                final_pts = cand
        except Exception:
            pass

    return _resample_polyline(final_pts, step=resample_step)