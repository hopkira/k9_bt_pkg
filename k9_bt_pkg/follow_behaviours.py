"""Follow-me executive behaviours for the K9 behaviour tree.

The geometry and state machine live in :mod:`follow_logic`. This module is the
thin ROS layer: it routes voice intents into the executive, publishes the
requested right-hand heel pose, runs the Nav2 turn-about action and emits the
deterministic "lost target" cries through the normal priority speech server.
"""
from __future__ import annotations

from collections import deque
import math

import py_trees
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from nav2_msgs.action import Spin
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import Bool, String

from k9_interfaces_pkg.action import SpeakText

try:
    from .follow_logic import (
        ARC_TURN_STATES,
        FOLLOW_ACKNOWLEDGEMENTS,
        SPIN_TURN_STATES,
        FollowState,
        FollowStateMachine,
        TURN_STATES,
        heel_pose,
        speech_for_event,
    )
    from .k9_blackboard import BlackboardKey, DialogueState
except ImportError:  # direct execution from the source directory
    from follow_logic import (
        ARC_TURN_STATES,
        FOLLOW_ACKNOWLEDGEMENTS,
        SPIN_TURN_STATES,
        FollowState,
        FollowStateMachine,
        TURN_STATES,
        heel_pose,
        speech_for_event,
    )
    from k9_blackboard import BlackboardKey, DialogueState


def _yaw_from_quaternion(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def _yaw_to_quaternion(yaw: float):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def _stamp_seconds(header) -> float:
    return float(header.stamp.sec) + float(header.stamp.nanosec) * 1e-9


class FollowVoiceCommand(py_trees.behaviour.Behaviour):
    """Map one recognised follow-me intent to a one-shot follow command."""

    def __init__(
        self,
        *,
        node: Node | None = None,
        name: str = "Follow Voice Command",
    ) -> None:
        super().__init__(name=name)
        self.node = node
        self.blackboard = self.attach_blackboard_client(
            name=name,
            namespace="k9",
        )
        self.blackboard.register_key(
            key=BlackboardKey.DIALOGUE_INTENT,
            access=py_trees.common.Access.READ,
        )
        for key in (
            BlackboardKey.FOLLOW_COMMAND,
            BlackboardKey.DIALOGUE_PENDING_RESPONSE,
            BlackboardKey.DIALOGUE_STATE,
        ):
            self.blackboard.register_key(
                key=key,
                access=py_trees.common.Access.WRITE,
            )
        self.command = ""

    def update(self) -> py_trees.common.Status:
        intent = str(
            self.blackboard.get(BlackboardKey.DIALOGUE_INTENT) or ""
        ).strip().upper()
        if intent not in FOLLOW_ACKNOWLEDGEMENTS:
            self.feedback_message = (
                f"{intent or 'NONE'} is not a follow command"
            )
            return py_trees.common.Status.FAILURE

        self.command = intent
        self.blackboard.set(
            BlackboardKey.FOLLOW_COMMAND,
            intent,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.DIALOGUE_PENDING_RESPONSE,
            FOLLOW_ACKNOWLEDGEMENTS[intent],
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.DIALOGUE_STATE,
            DialogueState.WAITING_TO_SPEAK,
            overwrite=True,
        )
        self.feedback_message = f"follow command: {intent}"
        return py_trees.common.Status.SUCCESS


class FollowMeManager(py_trees.behaviour.Behaviour):
    """Tick the follow-me state machine and publish its target/heel outputs."""

    def __init__(
        self,
        node: Node,
        *,
        name: str = "Follow Me Manager",
    ) -> None:
        super().__init__(name=name)
        self.node = node

        self.right_offset_m = float(
            node.declare_parameter(
                "follow_me.right_offset_m", 0.55
            ).value
        )
        self.forward_offset_m = float(
            node.declare_parameter(
                "follow_me.forward_offset_m", 0.056
            ).value
        )
        self.spin_timeout_s = float(
            node.declare_parameter(
                "follow_me.spin_timeout_s", 10.0
            ).value
        )
        self.spin_server_wait_s = float(
            node.declare_parameter(
                "follow_me.spin_server_wait_s", 3.0
            ).value
        )
        self.turn_arc_timeout_s = float(
            node.declare_parameter(
                "follow_me.turn_arc_timeout_s", 10.0
            ).value
        )
        if (
            not math.isfinite(self.turn_arc_timeout_s)
            or self.turn_arc_timeout_s <= 0.0
        ):
            raise ValueError(
                "follow_me.turn_arc_timeout_s must be finite and positive"
            )
        self.heel_publish_rate_hz = float(
            node.declare_parameter(
                "follow_me.heel_publish_rate_hz", 50.0
            ).value
        )
        if (
            not math.isfinite(self.heel_publish_rate_hz)
            or self.heel_publish_rate_hz <= 0.0
        ):
            raise ValueError(
                "follow_me.heel_publish_rate_hz must be finite and positive"
            )

        self.machine = FollowStateMachine()
        self.blackboard = self.attach_blackboard_client(
            name=name,
            namespace="k9",
        )
        for key in (
            BlackboardKey.FOLLOW_COMMAND,
            BlackboardKey.FOLLOW_STATE,
            BlackboardKey.FOLLOW_LAST_EVENT,
            BlackboardKey.FOLLOW_LAST_EVENT_ID,
            BlackboardKey.FOLLOW_TARGET_AVAILABLE,
            BlackboardKey.FOLLOW_TARGET_X,
            BlackboardKey.FOLLOW_TARGET_Y,
            BlackboardKey.FOLLOW_TARGET_YAW,
            BlackboardKey.FOLLOW_TARGET_AGE_S,
            BlackboardKey.FOLLOW_TARGET_SPEED_MPS,
            BlackboardKey.FOLLOW_HEEL_X,
            BlackboardKey.FOLLOW_HEEL_Y,
            BlackboardKey.FOLLOW_HEEL_YAW,
            BlackboardKey.FOLLOW_HEEL_DISTANCE_M,
            BlackboardKey.FOLLOW_TURN_ABOUT_ACTIVE,
            BlackboardKey.FOLLOW_TURN_ACTIVE,
            BlackboardKey.FOLLOW_TURN_MODE,
            BlackboardKey.FOLLOW_TURN_DIRECTION,
            BlackboardKey.FOLLOW_SPEECH_TEXT,
            BlackboardKey.FOLLOW_SPEECH_ID,
            BlackboardKey.FOLLOW_ERROR,
        ):
            self.blackboard.register_key(
                key=key,
                access=py_trees.common.Access.READ,
            )
            self.blackboard.register_key(
                key=key,
                access=py_trees.common.Access.WRITE,
            )

        self.state_pub = node.create_publisher(
            String, "/k9/follow/state", 10
        )
        self.heel_pub = node.create_publisher(
            PoseStamped, "/k9/follow/heel_goal", 10
        )
        self.turn_active_pub = node.create_publisher(
            Bool, "/k9/follow/turn_about_active", 10
        )
        self.turn_any_pub = node.create_publisher(
            Bool, "/k9/follow/turn_active", 10
        )

        self.target_sub = node.create_subscription(
            PoseStamped,
            "/k9/follow/target_pose",
            self._target_callback,
            10,
        )
        self.odom_sub = node.create_subscription(
            Odometry,
            "/odom",
            self._odom_callback,
            10,
        )
        # Commissioning/simulation command input. Production voice intents
        # still reach the same manager through FOLLOW_COMMAND on the
        # blackboard; this topic avoids needing STT/TTS in headless sims.
        self.request_sub = node.create_subscription(
            String,
            "/k9/follow/request",
            self._request_callback,
            10,
        )
        self.turn_status_sub = node.create_subscription(
            String,
            "/k9/follow/turn_status",
            self._turn_status_callback,
            10,
        )
        self.requested_command = ""
        self._heel_timer = node.create_timer(
            1.0 / self.heel_publish_rate_hz, self._publish_heel_timer_callback
        )

        self.spin_client = ActionClient(node, Spin, "/spin")
        self.speech_client = ActionClient(node, SpeakText, "/voice/speak")
        self.speech_queue = deque(maxlen=4)
        self.speech_goal_future = None
        self.speech_active = False

        self.target_msg = None
        self.target_stamp_s = None
        self.target_speed_mps = 0.0
        self.last_target_pose = None
        self.robot_pose = None

        self._last_state = FollowState.IDLE
        self._spin_active_state = None
        self._spin_target_yaw = math.pi
        self._spin_label = "turn-about"
        self._turn_goal_future = None
        self._turn_goal_handle = None
        self._turn_result_future = None
        self._turn_done = False
        self._turn_failed = False
        self._turn_wait_started = None
        self._spin_error = ""
        self._turn_error = ""
        self._arc_active_state = None
        self._arc_started_at = None
        self._arc_seen_running = False
        self._arc_done = False
        self._arc_failed = False
        self._turn_status_msg = ""

    # ------------------------------------------------------------------
    # ROS callbacks
    # ------------------------------------------------------------------

    def _target_callback(self, msg: PoseStamped) -> None:
        frame = str(msg.header.frame_id).strip()
        if frame not in ("", "odom"):
            self.blackboard.set(
                BlackboardKey.FOLLOW_ERROR,
                f"target pose must be in odom, got {frame!r}",
                overwrite=True,
            )
            return
        stamp = _stamp_seconds(msg.header)
        if not math.isfinite(stamp):
            return
        x = float(msg.pose.position.x)
        y = float(msg.pose.position.y)
        yaw = _yaw_from_quaternion(msg.pose.orientation)
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            return
        if self.last_target_pose is not None:
            last_x, last_y, last_stamp = self.last_target_pose
            dt = stamp - last_stamp
            if dt > 1e-4:
                self.target_speed_mps = math.hypot(x - last_x, y - last_y) / dt
        self.last_target_pose = (x, y, stamp)
        self.target_msg = msg
        self.target_stamp_s = stamp

    def _odom_callback(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        x = float(p.x)
        y = float(p.y)
        yaw = _yaw_from_quaternion(q)
        if all(math.isfinite(v) for v in (x, y, yaw)):
            self.robot_pose = (x, y, yaw)

    def _request_callback(self, msg: String) -> None:
        command = str(msg.data).strip().upper()
        if command:
            self.requested_command = command

    def _turn_status_callback(self, msg: String) -> None:
        self._turn_status_msg = str(msg.data).strip().upper()

    # ------------------------------------------------------------------
    # Turn actions, controller arcs and speech helpers
    # ------------------------------------------------------------------

    def _reset_spin_runtime(self, *, cancel: bool = False) -> None:
        if (
            cancel
            and self._turn_goal_handle is not None
            and self._spin_active_state is not None
        ):
            cancel_fn = getattr(
                self._turn_goal_handle, "cancel_goal_async", None
            )
            if cancel_fn is not None:
                try:
                    cancel_fn()
                except Exception:
                    pass
        self._spin_active_state = None
        self._turn_goal_future = None
        self._turn_goal_handle = None
        self._turn_result_future = None
        self._turn_done = False
        self._turn_failed = False
        self._turn_wait_started = None

    def _reset_arc_runtime(self) -> None:
        self._arc_active_state = None
        self._arc_started_at = None
        self._arc_seen_running = False
        self._arc_done = False
        self._arc_failed = False

    def _begin_spin(self, state: str, now_s: float) -> None:
        self._spin_active_state = state
        if state == FollowState.TURN_LEFT_PIVOT:
            self._spin_target_yaw = math.pi / 2.0
            self._spin_label = "turn-left"
        elif state == FollowState.TURN_RIGHT_PIVOT:
            self._spin_target_yaw = -math.pi / 2.0
            self._spin_label = "turn-right"
        else:
            self._spin_target_yaw = math.pi
            self._spin_label = "turn-about"
        self._turn_goal_future = None
        self._turn_goal_handle = None
        self._turn_result_future = None
        self._turn_done = False
        self._turn_failed = False
        self._turn_wait_started = now_s
        self._spin_error = ""
        self._turn_error = ""
        self._reset_arc_runtime()

    def _begin_arc(self, state: str, now_s: float) -> None:
        self._arc_active_state = state
        self._arc_started_at = now_s
        self._arc_seen_running = False
        self._arc_done = False
        self._arc_failed = False
        self._turn_error = ""
        self._reset_spin_runtime(cancel=True)

    def _pump_spin(self, now_s: float) -> tuple[bool, bool]:
        if self._turn_done or self._turn_failed:
            return self._turn_done, self._turn_failed

        if self._turn_result_future is not None:
            if not self._turn_result_future.done():
                return False, False
            try:
                wrapped = self._turn_result_future.result()
                status = getattr(wrapped, "status", None)
                result = getattr(wrapped, "result", None)
                if result is not None and getattr(result, "error_msg", ""):
                    self._spin_error = str(result.error_msg)
            except Exception as exc:  # rclpy future exception
                self._turn_failed = True
                self._spin_error = f"{self._spin_label} result failed: {exc}"
                return False, True
            if status == GoalStatus.STATUS_SUCCEEDED:
                self._turn_done = True
            else:
                self._turn_failed = True
                if not self._spin_error:
                    self._spin_error = (
                        f"{self._spin_label} stopped with status {status}"
                    )
            return self._turn_done, self._turn_failed

        if self._turn_goal_future is not None:
            if not self._turn_goal_future.done():
                return False, False
            try:
                handle = self._turn_goal_future.result()
            except Exception as exc:
                self._turn_failed = True
                self._spin_error = f"{self._spin_label} goal failed: {exc}"
                return False, True
            self._turn_goal_future = None
            if handle is None or not handle.accepted:
                self._turn_failed = True
                self._spin_error = f"{self._spin_label} goal rejected"
                return False, True
            self._turn_goal_handle = handle
            self._turn_result_future = handle.get_result_async()
            return False, False

        if self._turn_goal_handle is None:
            if self.spin_client.server_is_ready():
                goal = Spin.Goal()
                goal.target_yaw = float(self._spin_target_yaw)
                goal.time_allowance.sec = int(self.spin_timeout_s)
                goal.time_allowance.nanosec = int(
                    (self.spin_timeout_s % 1.0) * 1e9
                )
                if hasattr(goal, "disable_collision_checks"):
                    goal.disable_collision_checks = False
                self._turn_goal_future = self.spin_client.send_goal_async(goal)
            elif (
                self._turn_wait_started is not None
                and now_s - self._turn_wait_started >= self.spin_server_wait_s
            ):
                self._turn_failed = True
                self._spin_error = (
                    f"{self._spin_label} spin action server unavailable"
                )
            return False, False
        return False, False

    def _pump_arc(self, now_s: float) -> tuple[bool, bool]:
        if self._arc_done or self._arc_failed:
            return self._arc_done, self._arc_failed
        expected = f"{self.machine.state}:"
        if self._turn_status_msg.startswith(expected):
            status = self._turn_status_msg[len(expected):].strip()
            if status == "RUNNING":
                self._arc_seen_running = True
            elif self._arc_seen_running and status == "DONE":
                self._arc_done = True
            elif self._arc_seen_running and status == "FAILED":
                self._arc_failed = True
                self._turn_error = "turn arc failed"
        if (
            not self._arc_done
            and self._arc_started_at is not None
            and now_s - self._arc_started_at >= self.turn_arc_timeout_s
        ):
            self._arc_failed = True
            self._turn_error = "turn arc timed out"
        return self._arc_done, self._arc_failed

    def _request_speech(self, text: str) -> None:
        if not text:
            return
        self.speech_queue.append(text)
        speech_id = int(
            self.blackboard.get(BlackboardKey.FOLLOW_SPEECH_ID) or 0
        ) + 1
        self.blackboard.set(
            BlackboardKey.FOLLOW_SPEECH_ID,
            speech_id,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_SPEECH_TEXT,
            text,
            overwrite=True,
        )

    def _pump_speech(self) -> None:
        if self.speech_active:
            if (
                self.speech_goal_future is not None
                and self.speech_goal_future.done()
            ):
                self.speech_goal_future = None
                self.speech_active = False
            return
        if not self.speech_queue:
            return
        if not self.speech_client.server_is_ready():
            return
        text = self.speech_queue.popleft()
        goal = SpeakText.Goal()
        goal.text = text
        goal.owner = "follow"
        goal.priority = 80
        goal.interrupt_lower_priority = False
        goal.clear_lower_priority = False
        self.speech_active = True
        self.speech_goal_future = self.speech_client.send_goal_async(goal)

    def _current_heel_goal(self, now_s: float):
        if self.target_msg is None or self.target_stamp_s is None:
            return None
        age_s = max(0.0, now_s - self.target_stamp_s)
        if age_s > self.machine.target_timeout_s:
            return None
        if self.machine.state not in (
            FollowState.COME_TO_HEEL,
            FollowState.HEEL_HOLD,
            FollowState.FOLLOW,
        ):
            return None
        target_x = float(self.target_msg.pose.position.x)
        target_y = float(self.target_msg.pose.position.y)
        target_yaw = _yaw_from_quaternion(
            self.target_msg.pose.orientation
        )
        return heel_pose(
            target_x,
            target_y,
            target_yaw,
            right_offset_m=self.right_offset_m,
            forward_offset_m=self.forward_offset_m,
        )

    def _publish_heel_timer_callback(self) -> None:
        now = self.node.get_clock().now()
        now_s = now.nanoseconds * 1e-9
        goal = self._current_heel_goal(now_s)
        if goal is not None:
            self._publish_heel_goal(*goal, now.to_msg())

    def _publish_heel_goal(self, heel_x: float, heel_y: float, heel_yaw: float,
                           now_msg) -> None:
        msg = PoseStamped()
        msg.header.stamp = now_msg
        msg.header.frame_id = "odom"
        msg.pose.position.x = float(heel_x)
        msg.pose.position.y = float(heel_y)
        msg.pose.position.z = 0.0
        qx, qy, qz, qw = _yaw_to_quaternion(heel_yaw)
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self.heel_pub.publish(msg)

    # ------------------------------------------------------------------
    # py_trees tick
    # ------------------------------------------------------------------

    def update(self) -> py_trees.common.Status:
        now = self.node.get_clock().now()
        now_s = now.nanoseconds * 1e-9

        if self.target_msg is not None and self.target_stamp_s is not None:
            age_s = max(0.0, now_s - self.target_stamp_s)
            target_fresh = age_s <= self.machine.target_timeout_s
        else:
            age_s = 999.0
            target_fresh = False
        if not target_fresh:
            self.target_speed_mps = 0.0

        target_x = target_y = target_yaw = 0.0
        heel_x = heel_y = heel_yaw = 0.0
        heel_distance_m = math.inf
        if self.target_msg is not None:
            target_x = float(self.target_msg.pose.position.x)
            target_y = float(self.target_msg.pose.position.y)
            target_yaw = _yaw_from_quaternion(
                self.target_msg.pose.orientation
            )
            heel_x, heel_y, heel_yaw = heel_pose(
                target_x,
                target_y,
                target_yaw,
                right_offset_m=self.right_offset_m,
                forward_offset_m=self.forward_offset_m,
            )
            if self.robot_pose is not None:
                rx, ry, _ = self.robot_pose
                heel_distance_m = math.hypot(
                    heel_x - rx, heel_y - ry
                )

        command = str(
            self.blackboard.get(BlackboardKey.FOLLOW_COMMAND) or ""
        ).strip().upper()
        if command:
            self.blackboard.set(
                BlackboardKey.FOLLOW_COMMAND,
                "",
                overwrite=True,
            )
        if self.requested_command:
            command = self.requested_command
            self.requested_command = ""

        turn_done = False
        turn_failed = False
        if self.machine.state in SPIN_TURN_STATES:
            turn_done, turn_failed = self._pump_spin(now_s)
            if turn_failed and not self._spin_error:
                self._spin_error = f"{self._spin_label} failed"
            if turn_failed:
                self._turn_error = self._spin_error
        elif self.machine.state in ARC_TURN_STATES:
            turn_done, turn_failed = self._pump_arc(now_s)
        if self._turn_error and (turn_done or turn_failed):
            self.blackboard.set(
                BlackboardKey.FOLLOW_ERROR,
                self._turn_error,
                overwrite=True,
            )

        decision = self.machine.step(
            now_s=now_s,
            command=command,
            target_fresh=target_fresh,
            target_age_s=age_s,
            target_speed_mps=self.target_speed_mps,
            heel_distance_m=heel_distance_m,
            turn_done=turn_done,
            turn_failed=turn_failed,
        )

        if decision.state in SPIN_TURN_STATES:
            if self._spin_active_state != decision.state:
                self._begin_spin(decision.state, now_s)
        elif decision.state in ARC_TURN_STATES:
            if self._arc_active_state != decision.state:
                self._begin_arc(decision.state, now_s)
        elif (
            self._spin_active_state is not None
            or self._arc_active_state is not None
        ):
            self._reset_spin_runtime(cancel=True)
            self._reset_arc_runtime()

        if decision.events:
            event_id = int(
                self.blackboard.get(BlackboardKey.FOLLOW_LAST_EVENT_ID) or 0
            )
            for event in decision.events:
                event_id += 1
                self.blackboard.set(
                    BlackboardKey.FOLLOW_LAST_EVENT,
                    event,
                    overwrite=True,
                )
                self.blackboard.set(
                    BlackboardKey.FOLLOW_LAST_EVENT_ID,
                    event_id,
                    overwrite=True,
                )
                phrase = speech_for_event(event)
                if phrase:
                    self._request_speech(phrase)

        self.blackboard.set(
            BlackboardKey.FOLLOW_STATE,
            decision.state,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TARGET_AVAILABLE,
            bool(target_fresh),
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TARGET_X,
            target_x,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TARGET_Y,
            target_y,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TARGET_YAW,
            target_yaw,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TARGET_AGE_S,
            float(age_s),
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TARGET_SPEED_MPS,
            float(self.target_speed_mps if target_fresh else 0.0),
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_HEEL_X,
            heel_x,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_HEEL_Y,
            heel_y,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_HEEL_YAW,
            heel_yaw,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_HEEL_DISTANCE_M,
            (
                float(heel_distance_m)
                if math.isfinite(heel_distance_m)
                else 999.0
            ),
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TURN_ABOUT_ACTIVE,
            decision.state == FollowState.TURN_ABOUT,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TURN_ACTIVE,
            decision.state in TURN_STATES,
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TURN_MODE,
            self.machine.turn_mode or "",
            overwrite=True,
        )
        self.blackboard.set(
            BlackboardKey.FOLLOW_TURN_DIRECTION,
            self.machine.turn_direction or "",
            overwrite=True,
        )

        self.state_pub.publish(String(data=decision.state))
        self.turn_active_pub.publish(
            Bool(data=decision.state == FollowState.TURN_ABOUT)
        )
        self.turn_any_pub.publish(
            Bool(data=decision.state in TURN_STATES)
        )
        if (
            target_fresh
            and decision.state in (
                FollowState.COME_TO_HEEL,
                FollowState.HEEL_HOLD,
                FollowState.FOLLOW,
            )
        ):
            self._publish_heel_goal(
                heel_x, heel_y, heel_yaw, now.to_msg()
            )

        self._pump_speech()
        self._last_state = decision.state
        self.feedback_message = (
            f"{decision.state}; target_fresh={target_fresh}; "
            f"heel_distance={heel_distance_m:.2f} m"
        )
        return py_trees.common.Status.RUNNING
