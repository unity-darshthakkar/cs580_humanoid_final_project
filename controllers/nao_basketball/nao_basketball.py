"""
CS580 NAO Basketball controller (Python port of humanoid_controller.c).

Still keyboard-driven for testing; the autonomous state machine is the next step.

Keys
  W / S        walk forward / backward        A / D      sidestep left / right
  LEFT / RIGHT turn 90 degrees                UP / DOWN  open / close fingers
  K            squat                          G          grip test (stay squatted)
  L            grip + stand up                H          drop the ball
  1 / 2 / 3    choose shot preset             O          shoot (physics throw)
  SHIFT+arrows, F / B   while holding the ball: nudge it 1 cm (tune CARRY_OFFSET)

How the ball works
  * Pickup and carrying use the assisted grasp: the real ball is parked away and a
    collision-free look-alike is "snapped" to a fixed spot between the hands.
  * The shot: the arms wind up and sweep upward. In "kinematic" mode (default) the ball
    follows the hands by forward kinematics, and at release it becomes a real physics
    ball with the hands' velocity. In "squeeze" mode the real ball is held by the arms
    squeezing it. Only the sweep speed changes between the 3 presets.
"""
import math

from controller import Keyboard, Motion, Supervisor
from hoop_setup import randomize_hoops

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
SHOT_PRESETS = {1: 0.8, 2: 1.0, 3: 1.5}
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
        print(f"Basic time step: {self.ts} ms")

        self._init_fingers()
        self._init_arms()
        self._load_motions()
        self._init_supervisor()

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
        self.shot_log = {"release": list(ball), "peak": ball[2], "landing": None}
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
        self.shot_log = {"release": list(pos), "peak": pos[2], "landing": None}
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
        if log["landing"] is None and self.phase_time > 0.05 and pos[2] <= BALL_RADIUS + 0.01:
            log["landing"] = list(pos)

    def _report_shot(self):
        log = self.shot_log
        r = log["release"]
        msg = f"SHOT preset {self.shot_preset}: peak height {log['peak']:.2f} m"
        if log["landing"] is not None:
            d = math.hypot(log["landing"][0] - r[0], log["landing"][1] - r[1])
            msg += f", landed {d:.2f} m from the release point"
        print(msg)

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
          "While holding the ball: SHIFT+arrows move it up/down/left/right, F/B forward/back.")
    last_key = -1
    while nao.robot.step(nao.ts) != -1:
        nao.update()
        key = nao.keyboard.getKey()
        if key != -1:
            nao.handle_key(key, new_press=(key != last_key))
        last_key = key


if __name__ == "__main__":
    main()