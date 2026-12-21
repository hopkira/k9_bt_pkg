"""Pure follow-me geometry and state-machine logic for the K9 executive.

This module deliberately has no ROS or py_trees imports so it can be tested
offline and reused by both the behaviour-tree wrapper and simulation tools.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


class FollowState:
    IDLE = "IDLE"
    ACQUIRE = "ACQUIRE"
    COME_TO_HEEL = "COME_TO_HEEL"
    HEEL_HOLD = "HEEL_HOLD"
    FOLLOW = "FOLLOW"
    TARGET_LOST = "TARGET_LOST"
    TURN_ABOUT = "TURN_ABOUT"
    STAY = "STAY"
    ERROR = "ERROR"


FOLLOW_COMMAND_INTENTS = (
    "FOLLOW_ME",
    "COME_HERE",
    "STAY",
    "TURN_ABOUT",
)


FOLLOW_ACKNOWLEDGEMENTS = {
    "FOLLOW_ME": "Affirmative. Coming to heel.",
    "COME_HERE": "Affirmative. Coming to you.",
    "STAY": "Affirmative. I will stay here.",
    "TURN_ABOUT": "Affirmative. Turning around.",
}


FOLLOW_SPEECH = {
    "TARGET_LOST": "Warning. I have lost track of you.",
    "ACQUIRE_TIMEOUT": (
        "Warning. I have failed to reacquire your location. Please return."
    ),
    "TARGET_STILL_LOST": "Waiting for you to return.",
    "TURN_ABOUT_FAILED": "Requested movement blocked.",
}


def normalise_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def heel_pose(
    target_x: float,
    target_y: float,
    target_yaw: float,
    *,
    right_offset_m: float = 0.55,
    trailing_offset_m: float = 0.15,
) -> tuple[float, float, float]:
    """Return the heel pose on the right-hand side of a target in odom."""
    if not all(math.isfinite(v) for v in (
        target_x, target_y, target_yaw, right_offset_m, trailing_offset_m
    )):
        raise ValueError("heel_pose requires finite inputs")
    if right_offset_m < 0.0 or trailing_offset_m < 0.0:
        raise ValueError("heel offsets must be non-negative")

    c, s = math.cos(target_yaw), math.sin(target_yaw)
    # Person frame: +x forward, +y left. The right side is -y; trailing is -x.
    x = target_x - trailing_offset_m * c + right_offset_m * s
    y = target_y - trailing_offset_m * s - right_offset_m * c
    return x, y, normalise_angle(target_yaw)


def distance_xy(ax: float, ay: float, bx: float, by: float) -> float:
    return math.hypot(bx - ax, by - ay)


@dataclass(frozen=True)
class FollowDecision:
    state: str
    events: tuple[str, ...]


class FollowStateMachine:
    """Voice-triggered follow states with explicit stale-target fallbacks.

    The state machine does not move the robot itself. It produces the current
    state and transition events. The ROS wrapper publishes the heel goal and
    handles speech and the Nav2 turn-about action.
    """

    def __init__(
        self,
        *,
        heel_reach_tolerance_m: float = 0.14,
        target_timeout_s: float = 0.60,
        acquire_timeout_s: float = 5.0,
        lost_cry_period_s: float = 4.0,
        moving_speed_mps: float = 0.05,
    ) -> None:
        if heel_reach_tolerance_m <= 0.0:
            raise ValueError("heel reach tolerance must be positive")
        if target_timeout_s <= 0.0:
            raise ValueError("target timeout must be positive")
        if acquire_timeout_s <= 0.0:
            raise ValueError("acquire timeout must be positive")
        if lost_cry_period_s <= 0.0:
            raise ValueError("lost cry period must be positive")
        if moving_speed_mps < 0.0:
            raise ValueError("moving speed threshold cannot be negative")

        self.heel_reach_tolerance_m = float(heel_reach_tolerance_m)
        self.target_timeout_s = float(target_timeout_s)
        self.acquire_timeout_s = float(acquire_timeout_s)
        self.lost_cry_period_s = float(lost_cry_period_s)
        self.moving_speed_mps = float(moving_speed_mps)

        self.state = FollowState.IDLE
        self.follow_enabled = False
        self.state_entered_at = 0.0
        self.next_lost_cry_at = 0.0

    def _transition(
        self,
        new_state: str,
        now_s: float,
        events: list[str],
        event: str | None = None,
    ) -> None:
        if new_state != self.state:
            self.state = new_state
            self.state_entered_at = now_s
            if event:
                events.append(event)
        elif event and event not in events:
            events.append(event)
        if new_state == FollowState.TARGET_LOST:
            self.next_lost_cry_at = now_s + self.lost_cry_period_s

    def _command(self, command: str, now_s: float, events: list[str]) -> None:
        command = str(command or "").strip().upper()
        if not command:
            return
        if command == "STAY":
            self.follow_enabled = False
            self._transition(
                FollowState.STAY, now_s, events, "COMMAND_STAY"
            )
        elif command == "TURN_ABOUT":
            self._transition(
                FollowState.TURN_ABOUT, now_s, events, "COMMAND_TURN_ABOUT"
            )
        elif command == "FOLLOW_ME":
            self.follow_enabled = True
            self._transition(
                FollowState.ACQUIRE, now_s, events, "COMMAND_FOLLOW_ME"
            )
        elif command == "COME_HERE":
            self.follow_enabled = False
            self._transition(
                FollowState.ACQUIRE, now_s, events, "COMMAND_COME_HERE"
            )

    def _heel_state(self, *, moving: bool) -> str:
        if self.follow_enabled and moving:
            return FollowState.FOLLOW
        return FollowState.HEEL_HOLD

    def step(
        self,
        *,
        now_s: float,
        command: str = "",
        target_fresh: bool = False,
        target_age_s: float = 0.0,
        target_speed_mps: float = 0.0,
        heel_distance_m: float = math.inf,
        turn_about_done: bool = False,
        turn_about_failed: bool = False,
    ) -> FollowDecision:
        if not math.isfinite(now_s):
            raise ValueError("now_s must be finite")
        if not math.isfinite(target_speed_mps):
            target_speed_mps = 0.0
        if target_age_s < 0.0 and math.isfinite(target_age_s):
            target_age_s = 0.0

        events: list[str] = []
        self._command(command, now_s, events)

        if self.state == FollowState.TURN_ABOUT:
            if turn_about_failed:
                events.append("TURN_ABOUT_FAILED")
                self.follow_enabled = False
                self._transition(FollowState.IDLE, now_s, events)
            elif turn_about_done:
                if self.follow_enabled:
                    self._transition(
                        FollowState.ACQUIRE, now_s, events,
                        "TURN_ABOUT_DONE",
                    )
                else:
                    self._transition(
                        FollowState.IDLE, now_s, events,
                        "TURN_ABOUT_DONE",
                    )
            return FollowDecision(self.state, tuple(events))

        if self.state in (FollowState.IDLE, FollowState.STAY):
            return FollowDecision(self.state, tuple(events))

        if self.state == FollowState.ACQUIRE:
            if not target_fresh:
                if now_s - self.state_entered_at >= self.acquire_timeout_s:
                    self._transition(
                        FollowState.TARGET_LOST, now_s, events,
                        "ACQUIRE_TIMEOUT",
                    )
                return FollowDecision(self.state, tuple(events))
            moving = target_speed_mps > self.moving_speed_mps
            if heel_distance_m <= self.heel_reach_tolerance_m:
                new_state = self._heel_state(moving=moving)
            else:
                new_state = FollowState.COME_TO_HEEL
            self._transition(
                new_state, now_s, events, "TARGET_ACQUIRED"
            )
            return FollowDecision(self.state, tuple(events))

        if self.state == FollowState.TARGET_LOST:
            if not target_fresh:
                if now_s >= self.next_lost_cry_at:
                    events.append("TARGET_STILL_LOST")
                    self.next_lost_cry_at = (
                        now_s + self.lost_cry_period_s
                    )
                return FollowDecision(self.state, tuple(events))
            moving = target_speed_mps > self.moving_speed_mps
            if heel_distance_m <= self.heel_reach_tolerance_m:
                new_state = self._heel_state(moving=moving)
            else:
                new_state = FollowState.COME_TO_HEEL
            self._transition(
                new_state, now_s, events, "TARGET_REACQUIRED"
            )
            return FollowDecision(self.state, tuple(events))

        if not target_fresh:
            self._transition(
                FollowState.TARGET_LOST, now_s, events, "TARGET_LOST"
            )
            return FollowDecision(self.state, tuple(events))

        if self.state == FollowState.COME_TO_HEEL:
            if heel_distance_m <= self.heel_reach_tolerance_m:
                moving = target_speed_mps > self.moving_speed_mps
                self._transition(
                    self._heel_state(moving=moving),
                    now_s, events, "HEEL_REACHED",
                )
            return FollowDecision(self.state, tuple(events))

        if self.state == FollowState.FOLLOW:
            if target_speed_mps <= self.moving_speed_mps:
                self._transition(
                    FollowState.HEEL_HOLD, now_s, events,
                    "TARGET_STOPPED",
                )
            return FollowDecision(self.state, tuple(events))

        if self.state == FollowState.HEEL_HOLD:
            if self.follow_enabled and (
                target_speed_mps > self.moving_speed_mps
            ):
                self._transition(
                    FollowState.FOLLOW, now_s, events,
                    "TARGET_MOVING",
                )
            return FollowDecision(self.state, tuple(events))

        # Any unexpected state must fail safely, not continue driving.
        self.follow_enabled = False
        self._transition(
            FollowState.ERROR, now_s, events, "INVALID_STATE"
        )
        return FollowDecision(self.state, tuple(events))


def speech_for_event(event: str) -> str | None:
    return FOLLOW_SPEECH.get(str(event).strip().upper())
