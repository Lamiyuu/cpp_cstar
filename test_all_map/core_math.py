import math
from config import (
    CAR_L,
    CAR_WIDTH,
    DT,
    MAX_STEER,
    SIM_TIME,
    VELOCITY_MAX,
    VELOCITY_MIN,
)

_TWO_PI = 2.0 * math.pi
_HALF_CAR_W = CAR_WIDTH * 0.5
_REAR_OVERHANG = 1.0
_FRONT_OVERHANG = 1.0
_CAR_LOCAL_CORNERS = (
    (-_REAR_OVERHANG, _HALF_CAR_W),
    (-_REAR_OVERHANG, -_HALF_CAR_W),
    (CAR_L + _FRONT_OVERHANG, -_HALF_CAR_W),
    (CAR_L + _FRONT_OVERHANG, _HALF_CAR_W),
)


def normalize_angle(angle):
    return (angle + math.pi) % _TWO_PI - math.pi


def mod2pi(theta):
    return theta - _TWO_PI * math.floor(theta / _TWO_PI)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_in_polygon(point, polygon):
    if not polygon:
        return False
    x, y = point
    inside = False
    p1x, p1y = polygon[-1]
    for p2x, p2y in polygon:
        if (p1y > y) != (p2y > y):
            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
            if x <= xinters:
                inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def point_to_segment_dist(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 == 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / l2
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def get_car_corners(x, y, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    return [
        (lx * c - ly * s + x, lx * s + ly * c + y)
        for lx, ly in _CAR_LOCAL_CORNERS
    ]


def simulate_step(x, y, yaw, steer, direction, sim_time=SIM_TIME):
    path_x = [x]
    path_y = [y]
    path_yaw = [yaw]
    steps = int(sim_time / DT)

    base_vel = VELOCITY_MIN if direction == -1 else VELOCITY_MAX
    current_vel = base_vel * (1.0 - 0.5 * (abs(steer) / MAX_STEER))
    v = current_vel * direction
    v_dt = v * DT
    yaw_rate_dt = (v / CAR_L) * math.tan(steer) * DT

    for _ in range(steps):
        x += v_dt * math.cos(yaw)
        y += v_dt * math.sin(yaw)
        yaw = normalize_angle(yaw + yaw_rate_dt)
        path_x.append(x)
        path_y.append(y)
        path_yaw.append(yaw)

    return x, y, yaw, path_x, path_y, path_yaw


# ==========================================
# BỘ GIẢI REEDS-SHEPP
# ==========================================
class RSPath:
    def __init__(self, lengths, modes, total_len):
        self.lengths = lengths
        self.modes = modes
        self.length = total_len
        self.x = []
        self.y = []
        self.yaw = []


def LSL(a, b, d):
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    p_sq = 2.0 + d * d - 2.0 * math.cos(a - b) + 2.0 * d * (sa - sb)
    if p_sq < 0.0:
        return None
    tmp = math.atan2(cb - ca, d + sa - sb)
    return mod2pi(-a + tmp), math.sqrt(p_sq), mod2pi(b - tmp), ["L", "S", "L"]


def RSR(a, b, d):
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    p_sq = 2.0 + d * d - 2.0 * math.cos(a - b) + 2.0 * d * (sb - sa)
    if p_sq < 0.0:
        return None
    tmp = math.atan2(ca - cb, d - sa + sb)
    return mod2pi(a - tmp), math.sqrt(p_sq), mod2pi(-b + tmp), ["R", "S", "R"]


def LSR(a, b, d):
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    p_sq = -2.0 + d * d + 2.0 * math.cos(a - b) + 2.0 * d * (sa + sb)
    if p_sq < 0.0:
        return None
    p = math.sqrt(p_sq)
    tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
    return mod2pi(-a + tmp), p, mod2pi(-mod2pi(b) + tmp), ["L", "S", "R"]


def RSL(a, b, d):
    sa, sb, ca, cb = math.sin(a), math.sin(b), math.cos(a), math.cos(b)
    p_sq = d * d - 2.0 + 2.0 * math.cos(a - b) - 2.0 * d * (sa + sb)
    if p_sq < 0.0:
        return None
    p = math.sqrt(p_sq)
    tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
    return mod2pi(a - tmp), p, mod2pi(b - tmp), ["R", "S", "L"]


def CCC_FBF(alpha, beta, d):
    x = d * math.cos(alpha)
    y = -d * math.sin(alpha)
    phi = normalize_angle(beta - alpha)

    def calc_lrl(X, Y, PHI):
        u1 = math.hypot(X - math.sin(PHI), Y - 1.0 + math.cos(PHI))
        if u1 <= 4.0:
            P = -2.0 * math.asin(0.25 * u1)
            T = mod2pi(math.atan2(Y - 1.0 + math.cos(PHI), X - math.sin(PHI)) + 0.5 * P + math.pi)
            Q = mod2pi(PHI - T + P)
            return T, P, Q
        return None

    best = None
    min_len = float("inf")

    for sign, modes in ((1.0, ["L", "R", "L"]), (-1.0, ["R", "L", "R"])):
        res = calc_lrl(x, sign * y, sign * phi)
        if res:
            t, p, q = res
            total = abs(t) + abs(p) + abs(q)
            if total < min_len:
                min_len = total
                best = (t, p, q, modes)
    return best


_RS_FUNCS = (LSL, RSR, LSR, RSL, CCC_FBF)


def _flip_modes(modes):
    return ["R" if m == "L" else ("L" if m == "R" else "S") for m in modes]


def reeds_shepp_planning(sx, sy, syaw, ex, ey, eyaw, c):
    dx = ex - sx
    dy = ey - sy
    cs = math.cos(syaw)
    sn = math.sin(syaw)
    lex = cs * dx + sn * dy
    ley = sn * dx - cs * dy
    leyaw = normalize_angle(-(eyaw - syaw))

    D = math.hypot(lex, ley)
    d = D / c
    phi = math.atan2(ley, lex)

    alpha = normalize_angle(-phi)
    beta = normalize_angle(leyaw - phi)

    symmetries = (
        (alpha, beta, False, False),
        (normalize_angle(-alpha - math.pi), normalize_angle(-beta - math.pi), True, False),
        (normalize_angle(-alpha), normalize_angle(-beta), False, True),
        (normalize_angle(alpha + math.pi), normalize_angle(beta + math.pi), True, True),
    )

    best_p = None
    min_l = float("inf")
    max_allowed_l = D * 3.0 + 25.0

    for func in _RS_FUNCS:
        for a, b, is_timeflip, is_reflect in symmetries:
            res = func(a, b, d)
            if not res:
                continue
            t, p, q, m = res
            if is_timeflip:
                t, p, q = -t, -p, -q
            if is_reflect:
                m = _flip_modes(m)
            length = (abs(t) + abs(p) + abs(q)) * c
            if length < min_l and length < max_allowed_l:
                min_l = length
                best_p = RSPath([t, p, q], m, length)

    if best_p:
        best_p.x, best_p.y, best_p.yaw = generate_rs_points(best_p, c, sx, sy, syaw)
        return best_p
    return None


def generate_rs_points(path, c, sx, sy, syaw):
    px = [sx]
    py = [sy]
    pyaw = [syaw]
    cx, cy, cyaw = sx, sy, syaw
    step = 0.1

    for i, mode in enumerate(path.modes):
        seg_len = path.lengths[i] * c
        gear = 1.0 if seg_len >= 0.0 else -1.0
        abs_len = abs(seg_len)
        n = max(1, int(abs_len / step))
        d_step = (abs_len / n) * gear
        steer = -1.0 if mode == "L" else (1.0 if mode == "R" else 0.0)
        dyaw = (d_step / c) * steer if mode != "S" else 0.0

        for _ in range(n):
            cx += d_step * math.cos(cyaw)
            cy += d_step * math.sin(cyaw)
            if dyaw != 0.0:
                cyaw = normalize_angle(cyaw + dyaw)
            px.append(cx)
            py.append(cy)
            pyaw.append(cyaw)

    return px, py, pyaw


# ==========================================
# GÓC TIẾP TUYẾN & CHI PHÍ ĐỘ ĐỒNG HƯỚNG WAYPOINT
# ==========================================
def get_nearest_waypoint_tangent(x, y, waypoints):
    """Trả về góc tiếp tuyến của đoạn nối Waypoint gần (x, y) nhất."""
    if not waypoints or len(waypoints) < 2:
        return None

    min_dist_sq = float("inf")
    best_dx = 0.0
    best_dy = 0.0
    found = False

    for i in range(len(waypoints) - 1):
        ax, ay = waypoints[i][0], waypoints[i][1]
        bx, by = waypoints[i + 1][0], waypoints[i + 1][1]
        dx = bx - ax
        dy = by - ay
        l2 = dx * dx + dy * dy
        if l2 == 0.0:
            continue

        t = ((x - ax) * dx + (y - ay) * dy) / l2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0

        px = ax + t * dx
        py = ay + t * dy
        dist_sq = (x - px) * (x - px) + (y - py) * (y - py)
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            best_dx = dx
            best_dy = dy
            found = True

    return math.atan2(best_dy, best_dx) if found else None


def calc_trajectory_angle_cost(
    path_x,
    path_y,
    path_yaw,
    waypoints,
    curr_steer=0.0,
    prev_steer=0.0,
    w_angle=20.0,
    w_smooth=15.0,
):
    steer_jerk_cost = (curr_steer - prev_steer) ** 2
    if not waypoints or len(waypoints) < 2 or not path_x:
        return w_smooth * steer_jerk_cost

    total_angle_error = 0.0
    n_pts = len(path_x)
    for i in range(n_pts):
        wp_yaw = get_nearest_waypoint_tangent(path_x[i], path_y[i], waypoints)
        if wp_yaw is not None:
            total_angle_error += 1.0 - math.cos(path_yaw[i] - wp_yaw)

    return w_angle * (total_angle_error / n_pts) + w_smooth * steer_jerk_cost