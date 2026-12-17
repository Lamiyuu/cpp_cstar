import math

# ==========================================
# CẤU HÌNH HỆ THỐNG & THƯ MỤC
# ==========================================
WINDOW_SIZE = 700
FPS = 60
DATASET_DIR = "AC300"
RESULT_DIR = "Results"

# "AUTO": <= 250m dùng POLYGON_100, > 250m dùng IMAGE_500
MAP_PROFILE = "AUTO"

# ==========================================
# CẤU HÌNH XE & RADAR (CHỌN KHỐI 1 HOẶC KHỐI 2)
# ==========================================

# --- [KHỐI 1] MAP ĐA GIÁC NHỎ (AC300 ~ 100x100) ---
CAR_L = 3.0
CAR_WIDTH = 1.5
MAX_STEER = 0.6
VELOCITY_MAX = 4.0
VELOCITY_MIN = 2.0
DT = 0.2
SIM_TIME = 0.4

LOOKAHEAD_STEPS = 5
SENSOR_RADIUS = 15.0
DUBINS_CONNECT_DIST = 15.0
GOAL_RADIUS = 1.0

# --- [KHỐI 2] MAP ẢNH LỚN (HUST_MAP / MAP01 ~ 500x500) ---
# CAR_L = 4.0
# CAR_WIDTH = 2.0
# MAX_STEER = 0.6
# VELOCITY_MAX = 8.0
# VELOCITY_MIN = 4.0
# DT = 0.2
# SIM_TIME = 0.5
#
# LOOKAHEAD_STEPS = 10
# SENSOR_RADIUS = 50.0
# DUBINS_CONNECT_DIST = 35.0
# GOAL_RADIUS = 1.5

# ==========================================
# BẢNG THÔNG SỐ ĐỘNG HỌC MCPP (NGUỒN DUY NHẤT)
# ==========================================
MCPP_PROFILES = {
    "POLYGON_100": {
        "MACRO_STEPS": 2,
        "MACRO_SIM_TIME": 0.35,
        "LOOKAHEAD_DIST": 6.0,
        "EXPAND_WP_SCAN": 6,
        "SIMQ_WP_SCAN": 6,
        "GRID_RES_XY": 0.8,
        "GRID_RES_YAW": 10.0,
        "RS_WP_LEFT": 5,
        "RS_MAX_DIST": 16.0,
        "CORRIDOR_WIDTH": 3.5,
    },
    "IMAGE_500": {
        "MACRO_STEPS": 4,
        "MACRO_SIM_TIME": 0.5,
        "LOOKAHEAD_DIST": 20.0,
        "EXPAND_WP_SCAN": 15,
        "SIMQ_WP_SCAN": 15,
        "GRID_RES_XY": 2.0,
        "GRID_RES_YAW": 15.0,
        "RS_WP_LEFT": 8,
        "RS_MAX_DIST": 45.0,
        "CORRIDOR_WIDTH": 8.0,
    },
}


def get_mcpp_profile(bounds):
    """Trả về bộ thông số MCPP chuẩn dựa trên kích thước thực của bản đồ."""
    if MAP_PROFILE in MCPP_PROFILES:
        return MCPP_PROFILES[MAP_PROFILE]
    map_span = max(bounds[1] - bounds[0], bounds[3] - bounds[2])
    return MCPP_PROFILES["POLYGON_100"] if map_span <= 250.0 else MCPP_PROFILES["IMAGE_500"]


# --- CHƯỚNG NGẠI VẬT ĐỘNG ---
NUM_DYN_OBS = 6
DYN_OBS_RADIUS = 2.0
DYN_OBS_SPEED = 12.0

# --- DUBINS / REEDS-SHEPP ---
MIN_TURN_RADIUS = CAR_L / math.tan(MAX_STEER)
DUBINS_STEP_SIZE = VELOCITY_MAX * DT

# --- THAM SỐ RRT ---
RRT_MAX_ITER = 3000
RRT_GOAL_PROB = 0.1
PROB_REVERSE = 0.35

# --- THAM SỐ MCPP ---
MCPP_C = 1.41
MCPP_ITER = 150
MCPP_DEPTH = 60
MCPP_BRANCHES = 3
BIG_GRID_SIZE = 20.0
MAX_STEPS_PER_GRID = 25

# --- TRỌNG SỐ TỐI ƯU GÓC QUỸ ĐẠO ---
WEIGHT_TRAJ_ANGLE = 35.0
WEIGHT_STEER_SMOOTH = 25.0

# --- MÀU SẮC ---
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 0, 0)
GRAY = (200, 200, 200)
GREEN = (0, 200, 0)
BLUE = (0, 0, 255)
CAR_COLOR = (50, 50, 200)
LOOKAHEAD_COLOR = (255, 140, 0)
GHOST_GRAY = (245, 245, 245)
DUBINS_COLOR = (180, 0, 180)
REVERSE_COLOR = (255, 100, 0)
DYN_COLOR = (255, 100, 150)