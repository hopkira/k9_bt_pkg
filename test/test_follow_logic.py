"""Offline tests for the follow-me state machine and heel geometry."""
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k9_bt_pkg.follow_logic import (  # noqa: E402
    FOLLOW_ACKNOWLEDGEMENTS,
    FollowState,
    FollowStateMachine,
    heel_pose,
    speech_for_event,
)


class HeelGeometryTest(unittest.TestCase):
    def test_right_hand_heel_for_forward_target(self):
        x, y, yaw = heel_pose(1.0, 0.0, 0.0)
        self.assertAlmostEqual(x, 0.85)
        self.assertAlmostEqual(y, -0.55)
        self.assertAlmostEqual(yaw, 0.0)

    def test_right_hand_side_rotates_with_target_heading(self):
        # Facing -Y (a right turn from +X), the person's right is -X.
        x, y, yaw = heel_pose(1.0, 0.0, -math.pi / 2.0)
        self.assertAlmostEqual(x, 0.45)
        self.assertAlmostEqual(y, 0.15)
        self.assertAlmostEqual(yaw, -math.pi / 2.0)

    def test_heel_offsets_can_be_disabled(self):
        self.assertEqual(
            heel_pose(1.0, 2.0, 0.3, right_offset_m=0.0,
                      trailing_offset_m=0.0),
            (1.0, 2.0, 0.3),
        )

    def test_invalid_heel_arguments_rejected(self):
        with self.assertRaises(ValueError):
            heel_pose(float('nan'), 0.0, 0.0)
        with self.assertRaises(ValueError):
            heel_pose(0.0, 0.0, 0.0, right_offset_m=-0.1)


class FollowStateMachineTest(unittest.TestCase):
    def test_follow_me_acquires_and_comes_to_heel_when_far(self):
        machine = FollowStateMachine()
        decision = machine.step(
            now_s=1.0,
            command="FOLLOW_ME",
            target_fresh=True,
            target_speed_mps=0.15,
            heel_distance_m=1.2,
        )
        self.assertEqual(decision.state, FollowState.COME_TO_HEEL)
        self.assertIn("COMMAND_FOLLOW_ME", decision.events)
        self.assertIn("TARGET_ACQUIRED", decision.events)

    def test_follow_me_already_at_heel_moving_enters_follow(self):
        machine = FollowStateMachine()
        decision = machine.step(
            now_s=1.0,
            command="FOLLOW_ME",
            target_fresh=True,
            target_speed_mps=0.15,
            heel_distance_m=0.05,
        )
        self.assertEqual(decision.state, FollowState.FOLLOW)

    def test_come_here_holds_heel_without_following(self):
        machine = FollowStateMachine()
        machine.step(
            now_s=1.0,
            command="COME_HERE",
            target_fresh=True,
            target_speed_mps=0.15,
            heel_distance_m=0.2,
        )
        decision = machine.step(
            now_s=2.0,
            target_fresh=True,
            target_speed_mps=0.15,
            heel_distance_m=0.05,
        )
        self.assertEqual(decision.state, FollowState.HEEL_HOLD)
        self.assertIn("HEEL_REACHED", decision.events)
        # Even if the person starts walking, COME_HERE does not enable follow.
        decision = machine.step(
            now_s=3.0,
            target_fresh=True,
            target_speed_mps=0.4,
            heel_distance_m=0.2,
        )
        self.assertEqual(decision.state, FollowState.HEEL_HOLD)

    def test_follow_stops_and_moves_with_target(self):
        machine = FollowStateMachine()
        machine.step(
            now_s=1.0, command="FOLLOW_ME", target_fresh=True,
            target_speed_mps=0.15, heel_distance_m=0.05,
        )
        stopped = machine.step(
            now_s=2.0, target_fresh=True, target_speed_mps=0.0,
            heel_distance_m=0.05,
        )
        self.assertEqual(stopped.state, FollowState.HEEL_HOLD)
        self.assertIn("TARGET_STOPPED", stopped.events)
        moving = machine.step(
            now_s=3.0, target_fresh=True, target_speed_mps=0.15,
            heel_distance_m=0.05,
        )
        self.assertEqual(moving.state, FollowState.FOLLOW)
        self.assertIn("TARGET_MOVING", moving.events)

    def test_target_loss_escalates_to_cries_and_recovers(self):
        machine = FollowStateMachine(lost_cry_period_s=4.0)
        machine.step(
            now_s=1.0, command="FOLLOW_ME", target_fresh=True,
            target_speed_mps=0.15, heel_distance_m=0.05,
        )
        lost = machine.step(
            now_s=2.0, target_fresh=False, target_age_s=0.8,
            heel_distance_m=0.05,
        )
        self.assertEqual(lost.state, FollowState.TARGET_LOST)
        self.assertIn("TARGET_LOST", lost.events)
        still = machine.step(
            now_s=6.0, target_fresh=False, target_age_s=4.8,
            heel_distance_m=0.05,
        )
        self.assertIn("TARGET_STILL_LOST", still.events)
        recovered = machine.step(
            now_s=7.0, target_fresh=True, target_speed_mps=0.1,
            heel_distance_m=0.8,
        )
        self.assertEqual(recovered.state, FollowState.COME_TO_HEEL)
        self.assertIn("TARGET_REACQUIRED", recovered.events)

    def test_unseen_target_times_out_from_acquire(self):
        machine = FollowStateMachine(acquire_timeout_s=5.0)
        waiting = machine.step(
            now_s=1.0, command="FOLLOW_ME", target_fresh=False,
            heel_distance_m=math.inf,
        )
        self.assertEqual(waiting.state, FollowState.ACQUIRE)
        timed_out = machine.step(
            now_s=6.5, target_fresh=False, heel_distance_m=math.inf,
        )
        self.assertEqual(timed_out.state, FollowState.TARGET_LOST)
        self.assertIn("ACQUIRE_TIMEOUT", timed_out.events)

    def test_stay_stops_following_and_follow_me_restarts(self):
        machine = FollowStateMachine()
        machine.step(
            now_s=1.0, command="FOLLOW_ME", target_fresh=True,
            target_speed_mps=0.15, heel_distance_m=0.05,
        )
        stay = machine.step(
            now_s=2.0, command="STAY", target_fresh=True,
            target_speed_mps=0.15, heel_distance_m=0.05,
        )
        self.assertEqual(stay.state, FollowState.STAY)
        later = machine.step(
            now_s=3.0, target_fresh=True, target_speed_mps=0.15,
            heel_distance_m=0.5,
        )
        self.assertEqual(later.state, FollowState.STAY)
        again = machine.step(
            now_s=4.0, command="FOLLOW_ME", target_fresh=True,
            target_speed_mps=0.15, heel_distance_m=0.05,
        )
        self.assertEqual(again.state, FollowState.FOLLOW)

    def test_turn_about_finishes_and_returns_to_previous_mode(self):
        machine = FollowStateMachine()
        machine.step(
            now_s=1.0, command="FOLLOW_ME", target_fresh=True,
            target_speed_mps=0.15, heel_distance_m=0.05,
        )
        turning = machine.step(
            now_s=2.0, command="TURN_ABOUT", target_fresh=True,
            target_speed_mps=0.0, heel_distance_m=0.05,
        )
        self.assertEqual(turning.state, FollowState.TURN_ABOUT)
        finished = machine.step(
            now_s=4.0, target_fresh=True, turn_about_done=True,
            heel_distance_m=0.05,
        )
        self.assertEqual(finished.state, FollowState.ACQUIRE)
        self.assertIn("TURN_ABOUT_DONE", finished.events)
        resumed = machine.step(
            now_s=5.0, target_fresh=True, target_speed_mps=0.15,
            heel_distance_m=0.05,
        )
        self.assertEqual(resumed.state, FollowState.FOLLOW)

    def test_turn_about_failure_returns_to_idle(self):
        machine = FollowStateMachine()
        machine.step(
            now_s=1.0, command="TURN_ABOUT", target_fresh=True,
            heel_distance_m=0.1,
        )
        failed = machine.step(
            now_s=2.0, target_fresh=True, turn_about_failed=True,
            heel_distance_m=0.1,
        )
        self.assertEqual(failed.state, FollowState.IDLE)
        self.assertIn("TURN_ABOUT_FAILED", failed.events)

    def test_speech_helpers_cover_all_voice_commands_and_cries(self):
        self.assertEqual(
            FOLLOW_ACKNOWLEDGEMENTS,
            {
                "FOLLOW_ME": "Affirmative. Coming to heel.",
                "COME_HERE": "Affirmative. Coming to you.",
                "STAY": "Affirmative. I will stay here.",
                "TURN_ABOUT": "Affirmative. Turning around.",
            },
        )
        self.assertEqual(
            {event: speech_for_event(event) for event in (
                "TARGET_LOST", "ACQUIRE_TIMEOUT",
                "TARGET_STILL_LOST", "TURN_ABOUT_FAILED",
            )},
            {
                "TARGET_LOST": "Warning. I have lost track of you.",
                "ACQUIRE_TIMEOUT": (
                    "Warning. I have failed to reacquire your location. "
                    "Please return."
                ),
                "TARGET_STILL_LOST": "Waiting for you to return.",
                "TURN_ABOUT_FAILED": "Requested movement blocked.",
            },
        )
        self.assertIsNone(speech_for_event("HEEL_REACHED"))


if __name__ == '__main__':
    unittest.main()
