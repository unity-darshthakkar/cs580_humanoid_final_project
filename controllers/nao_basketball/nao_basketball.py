"""
CS580 NAO Basketball controller (Python port of humanoid_controller.c).

MODE = "keyboard" (default) drives the robot by hand. MODE = "collect" and MODE = "auto" use an
autopilot that replays the manual key sequence (AUTOPILOT_KEYS) to reach the shooting spot.

Keys
  W / S        walk forward / backward        A / D      sidestep left / right
  LEFT / RIGHT turn 90 degrees                UP / DOWN  open / close fingers
  K            squat                          G          grip test (stay squatted)
  L            grip + stand up                H          drop the ball
  1 / 2 / 3    choose shot preset             O          shoot (physics throw)
  C            capture CNN training images    P          CNN recognizes the hoop, picks the preset
  SHIFT+arrows, F / B   while holding the ball: nudge it 1 cm (tune CARRY_OFFSET)

CNN: which hoop setup is this? (LOW / MEDIUM / HIGH -> preset 1 / 2 / 3)
  * C, standing at the shooting spot: the Supervisor shows each of the 3 hoop setups in turn
    and saves CAPTURE_PER_CLASS CameraTop images of each (with small random head and hoop
    offsets) into DATASET_DIR, labeled with the true setup. The run's real hoop comes back after.
  * MODE = "collect" does the same with no hands: autopilot, capture, reload, COLLECT_RUNS times.
  * train_hoop_cnn.py (run outside Webots) trains the network and writes hoop_cnn.pt here.
  * P, or MODE = "auto": one camera image -> CNN -> setup -> shot preset (PRESET_FOR_CLASS).

How the ball works
  * Pickup and carrying use the assisted grasp: the real ball is parked away and a
    collision-free look-alike is "snapped" to a fixed spot between the hands.
  * The shot: the arms wind up and sweep upward. In "kinematic" mode (default) the ball
    follows the hands by forward kinematics, and at release it becomes a real physics
    ball with the hands' velocity. In "squeeze" mode the real ball is held by the arms
    squeezing it. Only the sweep speed changes between the 3 presets.
"""
import csv
import json
import math
import os
import random
import time

from controller import Keyboard, Motion, Supervisor
from hoop_setup import LABELS, RIM_RADIUS, place_hoops, randomize_hoops

# --------------------------------------------------------------------------- settings
MOTION_DIR = "../../motions/"

# Fingers (phalanx motors): 0.96 = open, 0.0 = fist
PHALANX_COUNT = 8
HAND_OPEN = 0.96
HAND_CLOSED = 0.0
HAND_CARRY = 0.25
HAND_CLOSE_SECONDS = 1.8
GRIP_SETTLE_SECONDS = 1.0

# Assisted grasp gate. Torso frame: x forward, y left, z up (meters).
GRASP_MAX_DISTANCE = 0.43
GRASP_X_RANGE = (0.03, 0.36)
GRASP_MAX_Y = 0.19

# Fixed carry spot between the hands, in the torso frame. TUNE: do one grab where the
# ball sits perfectly between the hands, copy the "Measured offset" this controller
# prints, and paste it here. Every later grab snaps the ball to this exact spot.
CARRY_OFFSET = (0.18, 0.00, -0.02)

# Where the real ball waits while the robot carries the look-alike. If the world has a
# DEF PARKING_PAD (see notes), the ball goes far outside the arena, out of camera view.
# Otherwise it falls back to the arena corner the C controller used.
PARK_ON_PAD = (20.0, 20.0, 0.065)
PARK_FALLBACK = (4.5, 4.5, 0.065)
VISUAL_PARK = (205.0, 205.0, -5.0)
BALL_RADIUS = 0.06

# Arm pose at the end of Squat.motion / StandFromSquat.motion.
# It is the carry pose AND the guaranteed starting pose of every shot.
CARRY_POSE = {
    "LShoulderPitch": 0.68, "LShoulderRoll": 0.108, "LElbowRoll": -0.46, "LWristYaw": -1.35,
    "RShoulderPitch": 0.68, "RShoulderRoll": -0.108, "RElbowRoll": 0.46, "RWristYaw": 1.35,
}

# Shot settings (all TUNE). ShoulderPitch: 0 = arms straight ahead, + = down, - = up.
#   "kinematic": the ball rides with the hands (forward kinematics) until release, then
#                becomes a real physics ball. Reliable: no contact physics in the hands.
#   "squeeze":   the real ball is held by the arms squeezing it (contact physics).
SHOT_MODE = "kinematic"
SHOT_PREP_SECONDS = 0.6   # settle into CARRY_POSE first (the guaranteed starting pose)
WINDUP_PITCH = 1.10       # arms lower slowly to here before the throw (longer sweep)
WINDUP_SPEED = 0.25       # wind-up speed, fraction of max shoulder speed
WINDUP_TIMEOUT = 2.0
RELEASE_PITCH = 0.50      # let go here. Later release (smaller value) = steeper launch.
END_PITCH = -0.6          # where the sweep (and follow-through) ends
RELEASE_ROLL = 0.45       # rad each arm swings outward at release to clear the ball
SWEEP_TIMEOUT = 2.0       # safety: release anyway if the sweep takes longer than this
FOLLOW_SECONDS = 2.0      # how long to watch the ball after release
# Sweep speed as a fraction of the shoulders' max speed: one preset per hoop setup.
SHOT_PRESETS = {1: 0.8, 2: 0.9, 3: 1.55}
# 1.0 = pure physics. Above 1.0 multiplies the release velocity (an "assisted shot");
# only use it if the measured release speed can't reach the hoop.
RELEASE_BOOST = 2.6
TRACE = True              # print the ball's position (torso frame) every step of the shot

# Kinematic mode: shoulder pitch axis in the torso frame (x, z), meters. TUNE if the ball
# drifts away from the hands during the wind-up (it should stay between the palms).
SHOULDER_PIVOT_XZ = (0.0, 0.10)
CLEAR_SECONDS = 0.06      # after release the ball flies kinematically this long, so the
                          # hands are out of the way before it gets collisions back

# Squeeze mode only
SQUEEZE_ROLL = 0.15       # roll target inward of the ball; the torque limit sets the force
SQUEEZE_TORQUE = 0.2      # fraction of the roll motors' max torque used while squeezing
PIN_SECONDS = 0.4         # Supervisor holds the ball still while the arms close on it
EJECT_TOL = 0.04          # ball this far (m) from the hands before release = it squirted out

G = 9.81

# --------------------------------------------------------------------------- CNN and run modes
# "keyboard": drive by hand as before (C = capture training images, P = CNN picks the preset).
# "collect":  autopilot to the shooting spot, capture, reload the world; repeats COLLECT_RUNS times.
# "auto":     autopilot, then the CNN picks the preset and the robot shoots (the final demo).
MODE = "keyboard"
AUTOPILOT_KEYS = ("W", "W", "K", "L", "LEFT", "D")  # your manual sequence; 1/2/3 + O come from the CNN
AUTOPILOT_PAUSE = 0.5        # s between steps, like a person between key presses
AUTOPILOT_STEP_TIMEOUT = 30.0
SHOOTING_SPOT_SETTLE = 1.0   # s standing still at the shooting spot before the camera is used
COLLECT_RUNS = 25            # collect mode: runs to record (each = 3 x CAPTURE_PER_CLASS images)
COLLECT_FAST = True          # collect mode: switch the simulation to fast mode
START_JITTER_XY = 0.02       # collect mode: random start offset (m) and heading (rad), so each run
START_JITTER_YAW = 0.04      #   reaches the shooting spot in a slightly different pose
MAX_FAILED_RUNS = 3          # collect/auto: stop after this many failed runs in a row
AUTO_RUNS = 1                # auto mode: more than 1 = back-to-back trials, logged to RESULTS_CSV
PRESET_SOURCE = "cnn"        # "cnn", or "truth" = use the Supervisor's label (oracle, for comparison)
PRESET_FOR_CLASS = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}  # the preset you press for each setup

CAMERA_NAME = "CameraTop"
# The rims are 0.3-0.5 m above the camera, so a level head mostly sees the pole: look up for every
# CNN image (training and prediction). Negative = up. TUNE: press C once and check the images and
# the "rim center at pixel" lines; all three hoops should sit well inside the frame.
CAPTURE_HEAD_PITCH = -0.35
HEAD_SPEED = 2.0             # rad/s for head moves (gentle)
CAPTURE_PER_CLASS = 20       # images of each setup per capture; image 0 has no random offsets
JITTER_HOOP_XY = 0.025       # m: random hoop shift = the robot standing slightly off the spot
JITTER_HEAD_YAW = 0.08       # rad: = the robot's heading slightly off
JITTER_HEAD_PITCH = 0.04     # rad
CAPTURE_SETTLE_STEPS = 3     # steps to wait after moving a hoop or the head, before saving
MIN_CONFIDENCE = 0.7         # warn when the CNN's top probability is lower than this
DATASET_DIR = "../../dataset"           # paths are relative to this controller's folder
MANIFEST_PATH = DATASET_DIR + "/manifest.csv"
MODEL_PATH = "hoop_cnn.pt"
RESULTS_CSV = "../../results/auto_runs.csv"
RUN_STATE_PATH = "../../results/run_state.json"

MANIFEST_FIELDS = ["file", "label", "session", "source", "sample", "jitter", "head_yaw", "head_pitch",
                   "hoop_dx", "hoop_dy", "robot_x", "robot_y", "robot_yaw",
                   "rim_cam_x", "rim_cam_y", "rim_cam_z", "rim_u", "rim_v", "width", "height"]
RESULT_FIELDS = (["time", "truth", "predicted", "source", "preset", "scored", "peak_m"]
                 + [f"p_{label.lower()}" for label in LABELS])

# --------------------------------------------------------------------------- states
STANDING, SQUATTING, SQUATTED, PREPARING_GRIP, STANDING_UP = range(5)
SHOT_PREP, SHOT_PIN, SHOT_WINDUP, SHOT_SWEEP, SHOT_CLEAR, SHOT_FOLLOW = range(5, 11)
SHOT_STATES = (SHOT_PREP, SHOT_PIN, SHOT_WINDUP, SHOT_SWEEP, SHOT_CLEAR, SHOT_FOLLOW)

# Keys that act every step while held (others fire once per press).
HOLD_KEYS = {ord("W"), ord("S"), ord("A"), ord("D"),
             Keyboard.LEFT, Keyboard.RIGHT, Keyboard.UP, Keyboard.DOWN}

# While holding the ball: move the carry spot 1 cm (torso frame: 0 = x fwd, 1 = y left, 2 = z up).
NUDGE = 0.01
NUDGE_KEYS = {
    Keyboard.SHIFT + Keyboard.UP: (2, +NUDGE),     # up
    Keyboard.SHIFT + Keyboard.DOWN: (2, -NUDGE),   # down
    Keyboard.SHIFT + Keyboard.LEFT: (1, +NUDGE),   # left
    Keyboard.SHIFT + Keyboard.RIGHT: (1, -NUDGE),  # right
    ord("F"): (0, +NUDGE),                         # forward (away from the chest)
    ord("B"): (0, -NUDGE),                         # back (toward the chest)
}

MOTION_FILES = {
    "forwards": "Forwards50.motion",
    "backwards": "Backwards.motion",
    "backwards_carry": "BackwardsCarry.motion",
    "side_left": "SideStepLeft.motion",
    "side_left_carry": "SideStepLeftCarry.motion",
    "side_right": "SideStepRight.motion",
    "side_right_carry": "SideStepRightCarry.motion",
    "turn_left": "TurnLeft90.motion",
    "turn_right": "TurnRight90.motion",
    "squat": "Squat.motion",
    "stand_from_squat": "StandFromSquat.motion",
}


# --------------------------------------------------------------------------- math helpers
def finite(values):
    """True if every value is a real, reasonably sized number (guards against NaN poses)."""
    return values is not None and all(math.isfinite(x) and abs(x) < 1000.0 for x in values)


def local_to_world(R, v):
    """Rotate a torso-frame vector into the world frame. R = row-major 3x3 (9 values)."""
    return [R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2] for i in range(3)]


def world_to_local(R, v):
    """Rotate a world vector into the torso frame (multiply by R transposed)."""
    return [R[i] * v[0] + R[3 + i] * v[1] + R[6 + i] * v[2] for i in range(3)]


def matmul3(A, B):
    """Product of two row-major 3x3 matrices."""
    return [sum(A[3 * i + k] * B[3 * k + j] for k in range(3)) for i in range(3) for j in range(3)]


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return [c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0]


def axis_angle_to_matrix(rotation):
    """Webots SFRotation [x, y, z, angle] -> row-major 3x3 matrix."""
    x, y, z, a = rotation
    n = math.sqrt(x * x + y * y + z * z) or 1.0
    x, y, z = x / n, y / n, z / n
    c, s, t = math.cos(a), math.sin(a), 1.0 - math.cos(a)
    return [t * x * x + c, t * x * y - s * z, t * x * z + s * y,
            t * x * y + s * z, t * y * y + c, t * y * z - s * x,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c]


def matrix_to_axis_angle(R):
    """Row-major 3x3 rotation matrix -> Webots SFRotation [x, y, z, angle] (via a quaternion)."""
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = R
    trace = m00 + m11 + m22
    if trace > 0:
        s = 2.0 * math.sqrt(trace + 1.0)
        w, x, y, z = 0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        w, x, y, z = (m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        w, x, y, z = (m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
        w, x, y, z = (m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s
    n = math.sqrt(x * x + y * y + z * z)
    if n < 1e-12:
        return [0.0, 0.0, 1.0, 0.0]
    return [x / n, y / n, z / n, 2.0 * math.atan2(n, w)]


def key_code(name):
    """'W' -> ord('W'), 'LEFT' -> Keyboard.LEFT (names used in AUTOPILOT_KEYS)."""
    name = name.upper()
    if name in ("LEFT", "RIGHT", "UP", "DOWN"):
        return getattr(Keyboard, name)
    if len(name) == 1:
        return ord(name)
    raise ValueError(f"Unknown key name in AUTOPILOT_KEYS: {name!r}")


# --------------------------------------------------------------------------- controller
class NaoBasketball:
    def __init__(self):
        self.robot = Supervisor()
        self.ts = int(self.robot.getBasicTimeStep())
        self.dt = self.ts / 1000.0
        self.keyboard = self.robot.getKeyboard()
        self.keyboard.enable(self.ts)

        self.posture = STANDING
        self.phase_time = 0.0
        self.grip_settle = 0.0
        self.grip_only_test = False
        self.current_motion = None
        self.shot_preset = 2
        self.shot_log = {}
        self.pin_target = None
        self.fk_carry = False
        self.prev_pitch = 0.0
        self.clear_p0 = None
        self.clear_v0 = None
        self.pending_velocity = None
        self.last_shot = None          # shot log of the last finished shot (auto mode reads it)
        self.task = None               # running multi-step task (capture, predict, autopilot)
        self.classifier = None         # the CNN, loaded the first time it's needed
        self.last_prediction = None
        print(f"Basic time step: {self.ts} ms")

        self._init_fingers()
        self._init_arms()
        self._init_head_and_camera()
        self._load_motions()
        self._init_supervisor()
        self._start_mode()

    # ---------------------------------------------------------------- fingers
    def _init_fingers(self):
        self.phalanx = []
        for side in ("L", "R"):
            for i in range(1, PHALANX_COUNT + 1):
                motor = self.robot.getDevice(f"{side}Phalanx{i}")
                if motor is not None:
                    self.phalanx.append(motor)
        self.hand_angle = HAND_OPEN
        self.hand_target = HAND_OPEN
        self._set_fingers(HAND_OPEN)

    def _set_fingers(self, angle):
        for motor in self.phalanx:
            lo, hi = motor.getMinPosition(), motor.getMaxPosition()
            motor.setPosition(angle if lo == hi else min(max(angle, lo), hi))

    def _update_fingers(self):
        """Close/open the fingers gradually instead of snapping."""
        step = HAND_OPEN * self.dt / HAND_CLOSE_SECONDS
        if self.hand_angle < self.hand_target:
            self.hand_angle = min(self.hand_angle + step, self.hand_target)
        elif self.hand_angle > self.hand_target:
            self.hand_angle = max(self.hand_angle - step, self.hand_target)
        self._set_fingers(self.hand_angle)

    # ---------------------------------------------------------------- arms
    def _init_arms(self):
        self.arm = {name: self.robot.getDevice(name) for name in CARRY_POSE}
        self.l_pitch_sensor = self.arm["LShoulderPitch"].getPositionSensor()
        self.r_pitch_sensor = self.arm["RShoulderPitch"].getPositionSensor()
        self.l_pitch_sensor.enable(self.ts)
        self.r_pitch_sensor.enable(self.ts)
        print(f"Shoulder max speed: {self.arm['LShoulderPitch'].getMaxVelocity():.2f} rad/s")

    def _set_arm(self, name, angle, speed_frac=1.0):
        motor = self.arm[name]
        motor.setVelocity(speed_frac * motor.getMaxVelocity())
        motor.setPosition(angle)

    def _set_arm_pose(self, pose):
        for name, angle in pose.items():
            self._set_arm(name, angle)

    def _restore_arms(self):
        # Motion files only set positions, so a slowed or weakened motor would stay that way.
        for motor in self.arm.values():
            motor.setVelocity(motor.getMaxVelocity())
            motor.setAvailableTorque(motor.getMaxTorque())

    def _pitch(self):
        """Average measured shoulder pitch of both arms."""
        return 0.5 * (self.l_pitch_sensor.getValue() + self.r_pitch_sensor.getValue())

    # ---------------------------------------------------------------- motions
    def _load_motions(self):
        self.motions = {}
        for key, filename in MOTION_FILES.items():
            motion = Motion(MOTION_DIR + filename)
            if motion.isValid():
                self.motions[key] = motion
            else:
                print(f"Motion missing: {MOTION_DIR}{filename}")

    def start_motion(self, key):
        motion = self.motions.get(key)
        if motion is None:
            return False
        if self.current_motion is not None:
            self.current_motion.stop()
        motion.play()
        self.current_motion = motion
        return True

    def _motion_over(self, key):
        motion = self.motions.get(key)
        return motion is not None and motion.isOver()

    def _motion_busy(self):
        return self.current_motion is not None and not self.current_motion.isOver()

    # ---------------------------------------------------------------- supervisor setup
    def _init_supervisor(self):
        r = self.robot
        self.robot_node = r.getSelf()
        self.ball = r.getFromDef("BASKETBALL")
        self.visual = r.getFromDef("CARRIED_BASKETBALL_VISUAL")
        self.ball_tr = self.ball.getField("translation") if self.ball else None
        self.visual_tr = self.visual.getField("translation") if self.visual else None
        if not (self.ball_tr and self.visual_tr):
            print("SETUP ERROR: the NAO needs supervisor TRUE, and the world needs "
                  "DEF BASKETBALL and DEF CARRIED_BASKETBALL_VISUAL.")
        self.park = PARK_ON_PAD if r.getFromDef("PARKING_PAD") else PARK_FALLBACK
        if self.park == PARK_FALLBACK:
            print("No DEF PARKING_PAD: parking the real ball inside the arena (camera may see it).")
        if self.visual_tr:
            self.visual_tr.setSFVec3f(list(VISUAL_PARK))
        self.ball_attached = False
        self.offset = list(CARRY_OFFSET)
        self.offset_tuned = False
        self.hoop_setup = randomize_hoops(r)

    # ---------------------------------------------------------------- assisted grasp
    def _world_point(self, local):
        """Torso-frame point -> world: torso position + R * local."""
        p = self.robot_node.getPosition()
        R = self.robot_node.getOrientation()
        if not (finite(p) and finite(R)):
            print("INVALID NAO POSE (NaN/Inf): reset the simulation.")
            return None
        off = local_to_world(R, local)
        return [p[i] + off[i] for i in range(3)]

    def _carried_position(self):
        """World position of the fixed carry spot (arms in CARRY_POSE)."""
        return self._world_point(self.offset)

    def _fk_offset(self, delta):
        """Forward kinematics: the carry spot rotated about the shoulder pitch axis by delta."""
        px, pz = SHOULDER_PIVOT_XZ
        rx, rz = self.offset[0] - px, self.offset[2] - pz
        c, s = math.cos(delta), math.sin(delta)
        return [px + rx * c + rz * s, self.offset[1], pz - rx * s + rz * c]

    def _hand_position(self):
        """World position of the spot between the hands, wherever the shoulders are now."""
        delta = self._pitch() - CARRY_POSE["LShoulderPitch"]
        return self._world_point(self._fk_offset(delta))

    def _hand_velocity(self, omega):
        """World velocity of that spot when the shoulders turn at omega rad/s."""
        delta = self._pitch() - CARRY_POSE["LShoulderPitch"]
        px, pz = SHOULDER_PIVOT_XZ
        x, _, z = self._fk_offset(delta)
        local_v = [omega * (z - pz), 0.0, -omega * (x - px)]
        return local_to_world(self.robot_node.getOrientation(), local_v)

    def _park_real_ball(self):
        self.ball_tr.setSFVec3f(list(self.park))
        self.ball.setVelocity([0.0] * 6)
        self.ball.resetPhysics()

    def attach_ball(self):
        if self.ball_attached:
            return True
        if not (self.ball_tr and self.visual_tr):
            print("Cannot attach: Supervisor setup incomplete.")
            return False
        p = self.robot_node.getPosition()
        b = self.ball.getPosition()
        R = self.robot_node.getOrientation()
        if not (finite(p) and finite(b) and finite(R)):
            print("Grasp rejected: invalid NAO/ball pose. Reset the simulation.")
            return False

        delta = [b[i] - p[i] for i in range(3)]
        dist = math.sqrt(sum(d * d for d in delta))
        local = world_to_local(R, delta)
        print(f"Measured offset: ({local[0]:.3f}, {local[1]:.3f}, {local[2]:.3f}) m, "
              f"distance {dist:.3f} m")
        in_front = GRASP_X_RANGE[0] <= local[0] <= GRASP_X_RANGE[1] and abs(local[1]) <= GRASP_MAX_Y
        if dist > GRASP_MAX_DISTANCE or not in_front:
            print("Grasp not engaged: the ball isn't in front of both hands.")
            return False

        if not self.offset_tuned:
            self.offset = list(CARRY_OFFSET)  # snap: same spot between the hands every grab
        target = self._carried_position()
        if target is None:
            return False
        self._park_real_ball()
        self.visual_tr.setSFVec3f(target)
        self.ball_attached = True
        print("Assisted grasp ENGAGED: ball snapped between the hands.")
        return True

    def _follow_ball(self):
        if not self.ball_attached:
            return
        target = self._hand_position() if self.fk_carry else self._carried_position()
        if target is not None:
            self.visual_tr.setSFVec3f(target)

    def drop_ball(self):
        """Put the real ball just in front of the hands and let it fall."""
        if not self.ball_attached:
            print("The ball isn't attached.")
            return
        target = self._carried_position()
        if target is None:
            return
        R = self.robot_node.getOrientation()
        forward = local_to_world(R, [1.0, 0.0, 0.0])
        target = [target[i] + 0.12 * forward[i] for i in range(3)]
        target[2] += 0.035  # z is up in this world
        self.visual_tr.setSFVec3f(list(VISUAL_PARK))
        self.ball_tr.setSFVec3f(target)
        self.ball.resetPhysics()
        self.ball.setVelocity([0.0] * 6)
        self.ball_attached = False
        self.hand_target = HAND_OPEN
        print("Ball dropped.")

    # ---------------------------------------------------------------- shot
    def start_shot(self):
        if not self.ball_attached:
            print("Pick up the ball first.")
            return
        if self.current_motion is not None:
            self.current_motion.stop()
            self.current_motion = None
        self._set_arm_pose(CARRY_POSE)  # guaranteed starting pose
        self.shot_log = {}
        self.last_shot = None
        self._enter(SHOT_PREP)
        print(f"Shot ({SHOT_MODE} mode), preset {self.shot_preset} "
              f"({SHOT_PRESETS[self.shot_preset]:.0%} of max shoulder speed).")

    def _handoff_to_physics(self):
        """Squeeze mode: swap the look-alike for the real ball at the same spot, then squeeze."""
        target = self._carried_position()
        if target is None:
            return False
        self.visual_tr.setSFVec3f(list(VISUAL_PARK))
        self.ball_attached = False
        self.pin_target = target
        self.ball_tr.setSFVec3f(target)
        self.ball.resetPhysics()
        self.ball.setVelocity([0.0] * 6)
        # Force-limited squeeze: aim past the ball, but cap the torque so the arms press gently
        # instead of crushing into it (deep overlap makes the ball shoot out when let go).
        for name in ("LShoulderRoll", "RShoulderRoll"):
            motor = self.arm[name]
            motor.setAvailableTorque(SQUEEZE_TORQUE * motor.getMaxTorque())
        # LShoulderRoll + = outward, RShoulderRoll - = outward, so these move both arms inward.
        self._set_arm("LShoulderRoll", CARRY_POSE["LShoulderRoll"] - SQUEEZE_ROLL)
        self._set_arm("RShoulderRoll", CARRY_POSE["RShoulderRoll"] + SQUEEZE_ROLL)
        return True

    def _pin_ball(self):
        """Squeeze mode: hold the real ball still while the arms close on it."""
        self.ball_tr.setSFVec3f(self.pin_target)
        self.ball.setVelocity([0.0] * 6)

    def _start_windup(self):
        self._set_arm("LShoulderPitch", WINDUP_PITCH, WINDUP_SPEED)
        self._set_arm("RShoulderPitch", WINDUP_PITCH, WINDUP_SPEED)
        self._enter(SHOT_WINDUP)

    def _start_sweep(self):
        frac = SHOT_PRESETS[self.shot_preset]
        self._set_arm("LShoulderPitch", END_PITCH, frac)
        self._set_arm("RShoulderPitch", END_PITCH, frac)
        self.prev_pitch = self._pitch()
        self._enter(SHOT_SWEEP)

    def _squeeze_ejected(self, phase):
        """Squeeze mode: did the ball leave the hands before release?"""
        if SHOT_MODE != "squeeze":
            return False
        hand = self._hand_position()
        ball = self.ball.getPosition()
        if hand is None:
            return False
        gap = math.sqrt(sum((ball[i] - hand[i]) ** 2 for i in range(3)))
        if gap <= EJECT_TOL:
            return False
        v = self.ball.getVelocity()
        print(f"Ball left the hands early during the {phase}: {gap * 100:.0f} cm from the hands, "
              f"moving {math.sqrt(sum(c * c for c in v[:3])):.2f} m/s.")
        self.shot_log = {"release": list(ball), "peak": ball[2], "landing": None, "scored": False, "prev": None}
        self._enter(SHOT_FOLLOW)
        return True

    def _release(self, omega):
        # Spread the arms so they clear the ball; the sweep keeps going as a follow-through.
        self._set_arm("LShoulderRoll", CARRY_POSE["LShoulderRoll"] + RELEASE_ROLL)
        self._set_arm("RShoulderRoll", CARRY_POSE["RShoulderRoll"] - RELEASE_ROLL)
        self.hand_target = HAND_OPEN

        if SHOT_MODE == "squeeze":
            pos = list(self.ball.getPosition())
            v = list(self.ball.getVelocity()[:3])
        else:
            pos = self._hand_position()
            v = self._hand_velocity(omega)
            self.ball_attached = False
            self.fk_carry = False
        if RELEASE_BOOST != 1.0:
            v = [c * RELEASE_BOOST for c in v]
            if SHOT_MODE == "squeeze":
                self.ball.setVelocity(v + [0.0, 0.0, 0.0])

        horizontal = math.hypot(v[0], v[1])
        speed = math.hypot(horizontal, v[2])
        angle = math.degrees(math.atan2(v[2], horizontal))
        self.shot_log = {"release": list(pos), "peak": pos[2], "landing": None, "scored": False, "prev": None}
        print(f"RELEASE at pitch {self._pitch():.2f}: {speed:.2f} m/s at {angle:.0f} deg, "
              f"height {pos[2]:.2f} m" + (f" (boost x{RELEASE_BOOST})" if RELEASE_BOOST != 1.0 else ""))

        if SHOT_MODE == "squeeze":
            self._enter(SHOT_FOLLOW)
        else:
            self.clear_p0, self.clear_v0 = pos, v
            self._enter(SHOT_CLEAR)

    def _update_clear(self):
        """Kinematic mode: fly the look-alike ballistically, then hand over to the real ball."""
        t = self.phase_time
        p = [self.clear_p0[i] + self.clear_v0[i] * t for i in range(3)]
        p[2] -= 0.5 * G * t * t
        if t < CLEAR_SECONDS:
            self.visual_tr.setSFVec3f(p)
            return
        v = list(self.clear_v0)
        v[2] -= G * (t + self.dt)  # it waits one step before the velocity is applied
        self.visual_tr.setSFVec3f(list(VISUAL_PARK))
        self.ball_tr.setSFVec3f(p)
        self.ball.resetPhysics()
        # resetPhysics() is applied after setVelocity() within the same step and would wipe it
        # out, so the velocity is set on the next step (see _update_shot, SHOT_FOLLOW).
        self.pending_velocity = v + [0.0, 0.0, 0.0]
        self._enter(SHOT_FOLLOW)

    def _trace(self, phase):
        """Print where the ball is relative to the torso (x fwd, y left, z up)."""
        if not TRACE:
            return
        physical = SHOT_MODE == "squeeze" or self.posture == SHOT_FOLLOW
        pos = self.ball.getPosition() if physical else self._hand_position()
        p = self.robot_node.getPosition()
        R = self.robot_node.getOrientation()
        if pos is None or not (finite(p) and finite(R)):
            return
        loc = world_to_local(R, [pos[i] - p[i] for i in range(3)])
        line = (f"[{phase:6s}] t={self.phase_time:.3f}s pitch={self._pitch():+.2f} "
                f"ball=({loc[0]:+.3f}, {loc[1]:+.3f}, {loc[2]:+.3f})")
        if physical:
            v = self.ball.getVelocity()
            line += f" speed={math.sqrt(sum(c * c for c in v[:3])):.2f}"
        print(line)

    def _track_ball(self):
        pos = self.ball.getPosition()
        log = self.shot_log
        log["peak"] = max(log["peak"], pos[2])
        # Scored = the ball's center drops through the rim's plane inside the ring.
        rim, prev = self.hoop_setup.get("rim_center"), log.get("prev")
        if rim and prev and not log.get("scored") and prev[2] > rim[2] >= pos[2]:
            f = (prev[2] - rim[2]) / (prev[2] - pos[2])
            x, y = prev[0] + f * (pos[0] - prev[0]), prev[1] + f * (pos[1] - prev[1])
            log["scored"] = math.hypot(x - rim[0], y - rim[1]) < RIM_RADIUS
        log["prev"] = list(pos)
        if log["landing"] is None and self.phase_time > 0.05 and pos[2] <= BALL_RADIUS + 0.01:
            log["landing"] = list(pos)

    def _report_shot(self):
        log = self.shot_log
        r = log["release"]
        msg = f"SHOT preset {self.shot_preset}: peak height {log['peak']:.2f} m"
        if log["landing"] is not None:
            d = math.hypot(log["landing"][0] - r[0], log["landing"][1] - r[1])
            msg += f", landed {d:.2f} m from the release point"
        msg += ", THROUGH THE HOOP" if log.get("scored") else ", missed the hoop"
        print(msg)
        self.last_shot = {k: v for k, v in log.items() if k != "prev"}

    def _update_shot(self):
        self.phase_time += self.dt
        state = self.posture
        if state == SHOT_PREP:
            if self.phase_time >= SHOT_PREP_SECONDS:
                if SHOT_MODE == "squeeze":
                    self._enter(SHOT_PIN if self._handoff_to_physics() else STANDING)
                else:
                    self.fk_carry = True  # ball now follows the hands, not the torso
                    self._start_windup()
        elif state == SHOT_PIN:
            self._pin_ball()
            self._trace("pin")
            if self.phase_time >= PIN_SECONDS:
                self._start_windup()
        elif state == SHOT_WINDUP:
            if self._squeeze_ejected("wind-up"):
                return
            self._trace("windup")
            if abs(self._pitch() - WINDUP_PITCH) < 0.02 or self.phase_time >= WINDUP_TIMEOUT:
                self._start_sweep()
        elif state == SHOT_SWEEP:
            if self._squeeze_ejected("sweep"):
                return
            self._trace("sweep")
            pitch = self._pitch()
            omega = (pitch - self.prev_pitch) / self.dt
            self.prev_pitch = pitch
            if pitch <= RELEASE_PITCH or self.phase_time >= SWEEP_TIMEOUT:
                self._release(omega)
        elif state == SHOT_CLEAR:
            self._update_clear()
        elif state == SHOT_FOLLOW:
            if self.pending_velocity is not None:
                self.ball.setVelocity(self.pending_velocity)
                self.pending_velocity = None
            self._track_ball()
            if self.phase_time <= 0.25:
                self._trace("flight")
            if self.phase_time >= FOLLOW_SECONDS:
                self._report_shot()
                self._restore_arms()
                self.fk_carry = False
                self._enter(STANDING)

    # ---------------------------------------------------------------- head and camera
    def _init_head_and_camera(self):
        self.head = {}
        for name in ("HeadYaw", "HeadPitch"):
            motor = self.robot.getDevice(name)
            sensor = motor.getPositionSensor()
            sensor.enable(self.ts)
            motor.setVelocity(min(HEAD_SPEED, motor.getMaxVelocity()))
            self.head[name] = (motor, sensor)
        self.camera = self.robot.getDevice(CAMERA_NAME)
        self.camera.enable(self.ts)  # also fills the camera overlay in the 3D view
        try:  # the camera's own node gives its exact pose (used to report where the rim is)
            self.camera_node = self.robot.getFromDevice(self.camera._tag)
        except Exception:
            self.camera_node = None

    def _head_angles(self):
        return self.head["HeadYaw"][1].getValue(), self.head["HeadPitch"][1].getValue()

    def _move_head(self, yaw, pitch, timeout=0.6):
        """Task step: turn the head, wait until it's there, then a few steps for the camera."""
        targets = []
        for name, angle in (("HeadYaw", yaw), ("HeadPitch", pitch)):
            motor = self.head[name][0]
            target = min(max(angle, motor.getMinPosition()), motor.getMaxPosition())
            motor.setPosition(target)
            targets.append(target)
        yield from self._wait_until(
            lambda: max(abs(a - t) for a, t in zip(self._head_angles(), targets)) < 0.01, timeout)
        yield from self._wait_steps(CAPTURE_SETTLE_STEPS)

    def _camera_rgb(self):
        """Current camera image as an HxWx3 uint8 RGB numpy array (None if there's none yet)."""
        import numpy as np
        try:
            raw = self.camera.getImage()
        except ValueError:  # no image received yet
            return None
        if not raw:
            return None
        bgra = np.frombuffer(raw, dtype=np.uint8).reshape(self.camera.getHeight(), self.camera.getWidth(), 4)
        return np.ascontiguousarray(bgra[:, :, 2::-1])  # BGRA -> RGB

    def _rim_in_camera(self, rim_world):
        """Rim center in the camera frame (x forward, y left, z up) and its pixel (u, v)."""
        if self.camera_node is None:
            return None, None
        p, R = self.camera_node.getPosition(), self.camera_node.getOrientation()
        if not (finite(p) and finite(R)):
            return None, None
        local = world_to_local(R, [rim_world[i] - p[i] for i in range(3)])
        if local[0] < 0.05:
            return local, None
        w, h = self.camera.getWidth(), self.camera.getHeight()
        f = 0.5 * w / math.tan(0.5 * self.camera.getFov())
        return local, (0.5 * w - f * local[1] / local[0], 0.5 * h - f * local[2] / local[0])

    # ---------------------------------------------------------------- multi-step tasks
    # A task is a generator: every `yield` waits one simulation step, so a long sequence (walk,
    # squat, capture 60 images...) reads top to bottom. update() advances the current task.
    def _start_task(self, task):
        if self.task is not None:
            print("Busy: wait for the current task to finish.")
            return False
        self.task = task
        return True

    def _run_task(self):
        if self.task is None:
            return
        try:
            next(self.task)
        except StopIteration:
            self.task = None
        except Exception:
            import traceback
            traceback.print_exc()
            print("Task stopped because of the error above.")
            self.task = None

    def _wait_steps(self, n):
        for _ in range(max(1, int(n))):
            yield

    def _wait_seconds(self, seconds):
        yield from self._wait_steps(round(seconds / self.dt))

    def _wait_until(self, condition, timeout):
        """Wait until condition() is true. Returns False on timeout or if the robot falls."""
        waited = 0.0
        while not condition():
            if waited >= timeout or self._fallen():
                return False
            waited += self.dt
            yield
        return True

    def _fallen(self):
        R = self.robot_node.getOrientation()
        return not finite(R) or R[8] < 0.5  # torso tilted more than 60 degrees

    def _idle(self):
        return self.posture in (STANDING, SQUATTED) and not self._motion_busy()

    # ---------------------------------------------------------------- CNN: capture and predict
    def _capture_task(self, source):
        """At the shooting spot: photograph all three hoop setups from this exact pose.

        Image 0 of each setup is the plain view; the others add small random offsets (hoop
        shifted, head turned) that imitate the robot stopping a little off the spot. Moving the
        hoops instead of the robot keeps everything else identical, so the only thing that
        differs between the classes is the hoop."""
        session = f"{source}_{time.strftime('%Y%m%d_%H%M%S')}_{random.randrange(16 ** 4):04x}"
        for label in LABELS:
            os.makedirs(os.path.join(DATASET_DIR, label), exist_ok=True)
        true_label = self.hoop_setup["label"]
        head_before = self._head_angles()
        p, R = self.robot_node.getPosition(), self.robot_node.getOrientation()
        robot = {"robot_x": p[0], "robot_y": p[1], "robot_yaw": math.atan2(R[3], R[0])}
        w, h = self.camera.getWidth(), self.camera.getHeight()
        print(f"CAPTURE {session}: {CAPTURE_PER_CLASS} images x {len(LABELS)} setups "
              f"-> {os.path.abspath(DATASET_DIR)}")
        if not self.ball_attached:
            print("  Note: the robot isn't holding the ball (it will be in real runs).")

        saved = 0
        for label in LABELS:
            for k in range(CAPTURE_PER_CLASS):
                j = 0.0 if k == 0 else 1.0  # image 0: no random offsets
                dx = j * random.uniform(-JITTER_HOOP_XY, JITTER_HOOP_XY)
                dy = j * random.uniform(-JITTER_HOOP_XY, JITTER_HOOP_XY)
                setup = place_hoops(self.robot, label, dx, dy)
                yield from self._move_head(j * random.uniform(-JITTER_HEAD_YAW, JITTER_HEAD_YAW),
                                           CAPTURE_HEAD_PITCH + j * random.uniform(-JITTER_HEAD_PITCH,
                                                                                   JITTER_HEAD_PITCH))
                rim_cam, pixel = self._rim_in_camera(setup["rim_center"])
                if k == 0 and pixel is not None:
                    u, v = pixel
                    inside = 0.1 * w <= u <= 0.9 * w and 0.1 * h <= v <= 0.9 * h
                    print(f"  {label}: rim center at pixel ({u:.0f}, {v:.0f}) of {w}x{h}"
                          + ("" if inside else "  <- at the edge or outside: adjust CAPTURE_HEAD_PITCH"))
                rel = f"{label}/{session}_{label}_{k:03d}.png"
                if self.camera.saveImage(os.path.join(DATASET_DIR, rel), 100) != 0:
                    print(f"  Could not save {rel}.")
                    continue
                yaw, pitch = self._head_angles()
                row = {"file": rel, "label": label, "session": session, "source": source, "sample": k,
                       "jitter": int(k > 0), "head_yaw": yaw, "head_pitch": pitch, "hoop_dx": dx,
                       "hoop_dy": dy, "width": w, "height": h, **robot}
                if rim_cam is not None:
                    row.update(rim_cam_x=rim_cam[0], rim_cam_y=rim_cam[1], rim_cam_z=rim_cam[2])
                if pixel is not None:
                    row.update(rim_u=pixel[0], rim_v=pixel[1])
                self._append_csv(MANIFEST_PATH, MANIFEST_FIELDS, row)
                saved += 1

        self.hoop_setup = place_hoops(self.robot, true_label)  # put this run's real hoop back
        yield from self._move_head(*head_before)
        print(f"CAPTURE done: {saved} images saved (session {session}).")
        return saved

    def _get_classifier(self):
        if self.classifier is not None:
            return self.classifier
        try:
            from hoop_cnn import HoopClassifier
        except ImportError as e:
            print(f"CNN unavailable ({e}). Install PyTorch in the Python that Webots runs "
                  "(Tools > Preferences > Python command): pip install torch numpy")
            return None
        if not os.path.exists(MODEL_PATH):
            print(f"No model at {os.path.abspath(MODEL_PATH)}: collect images (C), then run train_hoop_cnn.py.")
            return None
        self.classifier = HoopClassifier(MODEL_PATH)
        meta = self.classifier.meta
        pitch = meta.get("capture_head_pitch")
        if pitch is not None and abs(pitch - CAPTURE_HEAD_PITCH) > 0.01:
            print(f"WARNING: the model was trained on images taken at head pitch {pitch:+.3f} rad, "
                  f"but CAPTURE_HEAD_PITCH is {CAPTURE_HEAD_PITCH:+.3f}. Retrain or change it back.")
        accuracy = meta.get("test_accuracy")
        print(f"Loaded {MODEL_PATH} (trained {meta.get('trained_at', '?')}"
              + (f", test accuracy {accuracy:.1%})." if accuracy is not None else ")."))
        return self.classifier

    def _predict_task(self, shoot=False):
        """Look at the hoop the same way the training images were taken; the CNN picks the preset."""
        truth = self.hoop_setup["label"]
        probs = None
        if PRESET_SOURCE == "truth":
            label = truth  # oracle baseline: perfect perception
        else:
            classifier = self._get_classifier()
            if classifier is None:
                return None
            head_before = self._head_angles()
            yield from self._move_head(0.0, CAPTURE_HEAD_PITCH)
            rgb = self._camera_rgb()
            if rgb is None:
                print("No camera image yet.")
                return None
            label, probs = classifier.predict(rgb)
            if not shoot:
                yield from self._move_head(*head_before)

        self.shot_preset = PRESET_FOR_CLASS[label]
        scores = "" if probs is None else " (" + ", ".join(f"{c} {p:.2f}" for c, p in zip(LABELS, probs)) + ")"
        verdict = "correct" if label == truth else "WRONG"
        print(f"{PRESET_SOURCE.upper()}: hoop setup {label}{scores} -> shot preset {self.shot_preset}. "
              f"[true setup: {truth}, {verdict}]")
        if probs is not None and max(probs) < MIN_CONFIDENCE:
            print("  Low confidence: check that the robot is at the shooting spot and the hoop is in view.")
        self.last_prediction = {"truth": truth, "predicted": label, "probs": probs, "preset": self.shot_preset}
        if shoot:
            self.start_shot()
        return self.last_prediction

    # ---------------------------------------------------------------- autopilot and run modes
    def _start_mode(self):
        if MODE == "keyboard":
            return
        if MODE not in ("collect", "auto"):
            print(f"Unknown MODE {MODE!r}: using the keyboard.")
            return
        if MODE == "collect":
            done, target = self._count_capture_runs(), COLLECT_RUNS
        else:
            done, target = self._count_results(), AUTO_RUNS
        if MODE == "collect" or AUTO_RUNS > 1:
            if done >= target:
                print(f"{MODE.upper()}: {done} of {target} runs already recorded. Raise "
                      f"{'COLLECT_RUNS' if MODE == 'collect' else 'AUTO_RUNS'} (or move the old files) to do more.")
                self._pause()
                return
            print(f"{MODE.upper()}: run {done + 1} of {target}.")
        if MODE == "collect":
            if COLLECT_FAST:
                self.robot.simulationSetMode(Supervisor.SIMULATION_MODE_FAST)
            self._jitter_start_pose()
        self._start_task(self._autopilot_task())

    def _jitter_start_pose(self):
        """Collect mode: start each run from a slightly different spot and heading."""
        if START_JITTER_XY <= 0 and START_JITTER_YAW <= 0:
            return
        tr, rot = self.robot_node.getField("translation"), self.robot_node.getField("rotation")
        t, r = tr.getSFVec3f(), rot.getSFRotation()
        dx = random.uniform(-START_JITTER_XY, START_JITTER_XY)
        dy = random.uniform(-START_JITTER_XY, START_JITTER_XY)
        dyaw = random.uniform(-START_JITTER_YAW, START_JITTER_YAW)
        tr.setSFVec3f([t[0] + dx, t[1] + dy, t[2]])
        rot.setSFRotation(matrix_to_axis_angle(matmul3(rot_z(dyaw), axis_angle_to_matrix(r))))
        self.robot_node.resetPhysics()
        print(f"Start pose offset: {dx * 100:+.1f} cm, {dy * 100:+.1f} cm, {math.degrees(dyaw):+.1f} deg.")

    def _autopilot_task(self):
        """Press AUTOPILOT_KEYS one by one, each when the robot is idle, then capture (collect
        mode) or let the CNN choose the preset and shoot (auto mode)."""
        print("AUTOPILOT: " + " ".join(AUTOPILOT_KEYS))
        yield from self._wait_seconds(AUTOPILOT_PAUSE)
        for name in AUTOPILOT_KEYS:
            self.handle_key(key_code(name), new_press=True)
            yield
            finished = yield from self._wait_until(self._idle, AUTOPILOT_STEP_TIMEOUT)
            if not finished:
                return self._end_run(failure=f"step {name} didn't finish (timeout, or the robot fell)")
            if name.upper() == "L" and not self.ball_attached:
                return self._end_run(failure="the grasp didn't engage")
            yield from self._wait_seconds(AUTOPILOT_PAUSE)
        yield from self._wait_seconds(SHOOTING_SPOT_SETTLE)
        if self._fallen():
            return self._end_run(failure="the robot fell")

        if MODE == "collect":
            saved = yield from self._capture_task("auto")
            if not saved:
                return self._end_run(failure="no images were saved")
        else:
            prediction = yield from self._predict_task(shoot=True)
            if prediction is None:
                print("AUTO: stopped (no prediction).")
                return None
            yield from self._wait_until(lambda: self.posture == STANDING, 20.0)
            self._log_result(prediction, self.last_shot or {}, save=AUTO_RUNS > 1)
        return self._end_run()

    def _end_run(self, failure=None):
        """End of a collect/auto run: reload the world for the next one, or stop when done."""
        if failure:
            print(f"RUN FAILED: {failure}.")
        if MODE == "auto" and AUTO_RUNS <= 1:
            return None  # single demo run: stay here, the keyboard works again
        failures = self._read_failures() + 1 if failure else 0
        self._write_failures(failures)
        if failures >= MAX_FAILED_RUNS:
            print(f"Stopping after {failures} failed runs in a row. Check AUTOPILOT_KEYS and the timings.")
            self._write_failures(0)
            self._pause()
            return None
        if MODE == "collect":
            done, target = self._count_capture_runs(), COLLECT_RUNS
        else:
            done, target = self._count_results(), AUTO_RUNS
        if done >= target:
            print(f"{MODE.upper()} finished: {done} runs recorded.")
            if MODE == "auto":
                self._print_results_summary()
            self._pause()
        else:
            print(f"{MODE.upper()}: {done} of {target} runs done. Reloading the world for the next one...")
            self.robot.worldReload()
        return None

    def _pause(self):
        self.robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)

    # ---------------------------------------------------------------- files
    @staticmethod
    def _append_csv(path, fields, row):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                writer.writeheader()
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})

    @staticmethod
    def _read_csv(path):
        if not os.path.exists(path):
            return []
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def _count_capture_runs(self):
        return len({r["session"] for r in self._read_csv(MANIFEST_PATH) if r.get("source") == "auto"})

    def _count_results(self):
        return len(self._read_csv(RESULTS_CSV))

    def _read_failures(self):
        try:
            with open(RUN_STATE_PATH) as f:
                return int(json.load(f).get("failures_in_a_row", 0))
        except (OSError, ValueError):
            return 0

    def _write_failures(self, n):
        os.makedirs(os.path.dirname(RUN_STATE_PATH), exist_ok=True)
        with open(RUN_STATE_PATH, "w") as f:
            json.dump({"failures_in_a_row": n}, f)

    def _log_result(self, prediction, shot, save):
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "truth": prediction["truth"],
               "predicted": prediction["predicted"], "source": PRESET_SOURCE, "preset": prediction["preset"],
               "scored": int(bool(shot.get("scored"))), "peak_m": shot.get("peak")}
        for label, p in zip(LABELS, prediction["probs"] or [None] * len(LABELS)):
            row[f"p_{label.lower()}"] = p
        print(f"RUN RESULT: true setup {prediction['truth']}, chose {prediction['predicted']}, "
              f"{'scored' if row['scored'] else 'missed'}.")
        if save:
            self._append_csv(RESULTS_CSV, RESULT_FIELDS, row)
            print(f"  Logged to {os.path.abspath(RESULTS_CSV)}")

    def _print_results_summary(self):
        rows = self._read_csv(RESULTS_CSV)
        if not rows:
            return
        n = len(rows)
        correct = sum(r["truth"] == r["predicted"] for r in rows)
        scored = sum(r["scored"] == "1" for r in rows)
        print(f"SUMMARY over {n} runs: setup recognized {correct}/{n} ({correct / n:.0%}), "
              f"ball through the hoop {scored}/{n} ({scored / n:.0%}).")

    # ---------------------------------------------------------------- posture
    def _enter(self, state):
        self.posture = state
        self.phase_time = 0.0

    def _start_grip(self, test_only):
        self.grip_only_test = test_only
        self.hand_target = HAND_CARRY
        self.grip_settle = GRIP_SETTLE_SECONDS
        self.posture = PREPARING_GRIP

    def _update_posture(self):
        if self.posture == PREPARING_GRIP:
            # Close the fingers partway, wait a moment, then attach and (maybe) stand.
            if abs(self.hand_angle - HAND_CARRY) <= 0.005:
                self.grip_settle -= self.dt
                if self.grip_settle <= 0.0:
                    if not self.attach_ball():
                        self.posture = SQUATTED
                        print("Pickup aborted: line the ball up with the hands first.")
                    elif self.grip_only_test:
                        self.posture = SQUATTED
                        print("Grip test complete. Press L to stand.")
                    elif self.start_motion("stand_from_squat"):
                        self.posture = STANDING_UP
                        print("Grip reached; standing up.")
                    else:
                        self.posture = SQUATTED
            return
        if self.posture == SQUATTING and self._motion_over("squat"):
            self.posture = SQUATTED
            self.current_motion = None
            print("Squat complete. Press L to grab and stand.")
        elif self.posture == STANDING_UP and self._motion_over("stand_from_squat"):
            self.posture = STANDING
            self.current_motion = None
            print("Standing.")

    def update(self):
        self._run_task()
        self._update_fingers()
        if self.posture in SHOT_STATES:
            self._update_shot()
        else:
            self._update_posture()
        self._follow_ball()

    # ---------------------------------------------------------------- keyboard
    def handle_key(self, key, new_press=True):
        if self.posture in SHOT_STATES:
            return
        # Walking/turning/finger keys repeat while held; everything else fires once per press.
        if not new_press and key not in HOLD_KEYS:
            return

        # Carry-offset tuning: nudge the held ball 1 cm at a time, then paste the printed line.
        if self.ball_attached and key in NUDGE_KEYS:
            axis, step = NUDGE_KEYS[key]
            self.offset[axis] += step
            self.offset_tuned = True  # keep the tuned spot for later grabs this session
            x, y, z = self.offset
            print(f"CARRY_OFFSET = ({x:.3f}, {y:.3f}, {z:.3f})")
            return

        if key == Keyboard.UP:
            self.hand_target = HAND_OPEN
            if self.ball_attached:
                self.drop_ball()
            if self.posture == PREPARING_GRIP:
                self.posture = SQUATTED
            return
        if key == Keyboard.DOWN:
            self.hand_target = HAND_CLOSED
            if self.posture == PREPARING_GRIP:
                self.posture = SQUATTED
            return
        if key == ord("K"):
            if self.posture == STANDING and not self._motion_busy() and self.start_motion("squat"):
                self.posture = SQUATTING
                print("Squatting...")
            return
        if key == ord("G"):
            if self.posture == SQUATTED and not self.ball_attached:
                self._start_grip(test_only=True)
            return
        if key == ord("L"):
            if self.posture != SQUATTED:
                print("L ignored: squat first.")
            elif self.ball_attached:
                if self.start_motion("stand_from_squat"):
                    self.posture = STANDING_UP
            else:
                self._start_grip(test_only=False)
            return
        if key == ord("H"):
            self.drop_ball()
            return
        if key in (ord("1"), ord("2"), ord("3")):
            self.shot_preset = key - ord("0")
            print(f"Shot preset {self.shot_preset} selected.")
            return
        if key in (ord("C"), ord("P")):
            if self.posture != STANDING or self._motion_busy():
                print("Stand still at the shooting spot first (C = capture images, P = CNN prediction).")
            elif key == ord("C"):
                self._start_task(self._capture_task("manual"))
            else:
                self._start_task(self._predict_task(shoot=False))
            return

        if self.posture != STANDING:
            return  # don't walk or shoot while squatted

        carrying = self.ball_attached
        actions = {
            ord("W"): "forwards",
            ord("S"): "backwards_carry" if carrying else "backwards",
            ord("A"): "side_left_carry" if carrying else "side_left",
            ord("D"): "side_right_carry" if carrying else "side_right",
            Keyboard.LEFT: "turn_left",
            Keyboard.RIGHT: "turn_right",
        }
        if key == ord("O"):
            self.start_shot()
        elif key in actions:
            self.start_motion(actions[key])


def main():
    nao = NaoBasketball()
    print("NAO: W/S walk, A/D sidestep, LEFT/RIGHT turn, UP open, DOWN fist, K squat, "
          "G grip test, L grip+stand, H drop, 1/2/3 shot preset, O shoot.\n"
          "CNN: C capture training images, P recognize the hoop and pick the preset.\n"
          "While holding the ball: SHIFT+arrows move it up/down/left/right, F/B forward/back.")
    last_key = -1
    while nao.robot.step(nao.ts) != -1:
        nao.update()
        key = nao.keyboard.getKey()
        if key != -1 and nao.task is None:  # keys are ignored while a task (capture, autopilot...) runs
            nao.handle_key(key, new_press=(key != last_key))
        last_key = key


if __name__ == "__main__":
    main()