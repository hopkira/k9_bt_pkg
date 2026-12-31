"""BT dialogue leaf for spoken shutdown authorisation."""

from __future__ import annotations

import json
import threading
import time
import py_trees
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from k9_interfaces_pkg.action import SpeakText
from k9_interfaces_pkg.msg import IntentResult

try:
    from .shutdown_auth import is_shutdown_authorisation
except ImportError:  # direct execution from source directory
    from shutdown_auth import is_shutdown_authorisation


AUTHORISATION_PROMPT = 'Shutdown authorisation code required'
AUTHORISATION_FAILED = 'Authorisation not received'
AUTHORISATION_ACCEPTED = 'Authorisation received. Powering down'
SHUTDOWN_FAILED = 'Shutdown failed'


class SystemShutdownDialogue(py_trees.behaviour.Behaviour):
    """Prompt for the authorised phrase, then request dual-host shutdown."""

    def __init__(
        self,
        *,
        node: Node,
        name: str = 'System Shutdown Dialogue',
    ) -> None:
        super().__init__(name=name)
        self.node = node
        self.timeout_seconds = max(1.0, float(
            self._param('shutdown.auth_timeout_seconds', 10.0)
        ))
        self._service_wait_seconds = max(1.0, float(
            self._param('shutdown.service_wait_seconds', 3.0)
        ))

        self.speak_client = ActionClient(
            node,
            SpeakText,
            '/voice/speak',
        )
        self.shutdown_client = node.create_client(
            Trigger,
            '/system/shutdown',
        )
        self.intent_context_publisher = node.create_publisher(
            String,
            '/intent/context',
            10,
        )
        self.intent_subscription = node.create_subscription(
            IntentResult,
            '/intent/result',
            self._intent_callback,
            10,
        )

        self.stage = 'IDLE'
        self._lock = threading.Lock()
        self._received_text = None
        self._deadline = 0.0
        self._service_deadline = 0.0
        self._shutdown_deadline = 0.0
        self._speak_future = None
        self._speak_handle = None
        self._speak_result_future = None
        self._shutdown_future = None
        self._error_text = ''

    def _param(self, name: str, default):
        if not self.node.has_parameter(name):
            self.node.declare_parameter(name, default)
        return self.node.get_parameter(name).value

    def initialise(self) -> None:
        with self._lock:
            self._received_text = None
        self.stage = 'START'
        self._deadline = 0.0
        self._service_deadline = 0.0
        self._shutdown_deadline = 0.0
        self._speak_future = None
        self._speak_handle = None
        self._speak_result_future = None
        self._shutdown_future = None
        self._error_text = ''

    def _intent_callback(self, msg: IntentResult) -> None:
        if self.stage != 'WAIT_RESPONSE':
            return
        intent = str(msg.intent or '').strip().upper()
        if intent != 'SHUTDOWN_AUTH_RESPONSE':
            return
        text = str(msg.text or '').strip()
        with self._lock:
            if self._received_text is None:
                self._received_text = text

    def _publish_auth_context(self, pending: bool) -> None:
        if pending:
            payload = {'shutdown_authorisation_pending': True}
        else:
            payload = {}
        self.intent_context_publisher.publish(String(
            data=json.dumps(payload, separators=(',', ':'))
        ))

    def _start_speech(self, text: str) -> bool:
        if not self.speak_client.server_is_ready():
            return False
        goal = SpeakText.Goal()
        goal.text = text
        goal.owner = 'dialogue'
        goal.priority = 100
        goal.interrupt_lower_priority = True
        goal.clear_lower_priority = True
        self._speak_future = self.speak_client.send_goal_async(goal)
        self._speak_handle = None
        self._speak_result_future = None
        return True

    def _poll_speech(self):
        """Return None while pending, True on success, False on failure."""
        if self._speak_handle is None:
            if self._speak_future is None or not self._speak_future.done():
                return None
            try:
                handle = self._speak_future.result()
            except Exception as exc:
                self.node.get_logger().warning(
                    f'Shutdown speech goal failed: {exc}'
                )
                return False
            if handle is None or not handle.accepted:
                self.node.get_logger().warning(
                    'Shutdown speech goal was rejected'
                )
                return False
            self._speak_handle = handle
            self._speak_result_future = handle.get_result_async()
            return None

        if (
            self._speak_result_future is None
            or not self._speak_result_future.done()
        ):
            return None
        try:
            wrapped = self._speak_result_future.result()
            return bool(wrapped.result.success)
        except Exception as exc:
            self.node.get_logger().warning(
                f'Shutdown speech result failed: {exc}'
            )
            return False

    def _finish(self) -> py_trees.common.Status:
        self._publish_auth_context(False)
        self.stage = 'IDLE'
        return py_trees.common.Status.SUCCESS

    def update(self) -> py_trees.common.Status:
        now = time.monotonic()

        if self.stage == 'START':
            self._publish_auth_context(True)
            self.stage = 'SEND_PROMPT'
            self.feedback_message = 'preparing shutdown authorisation prompt'
            return py_trees.common.Status.RUNNING

        if self.stage == 'SEND_PROMPT':
            if not self._start_speech(AUTHORISATION_PROMPT):
                self.feedback_message = 'waiting for /voice/speak'
                return py_trees.common.Status.RUNNING
            self.stage = 'WAIT_PROMPT_SPEECH'
            self.feedback_message = 'speaking shutdown authorisation prompt'
            return py_trees.common.Status.RUNNING

        if self.stage == 'WAIT_PROMPT_SPEECH':
            result = self._poll_speech()
            if result is None:
                self.feedback_message = 'speaking shutdown authorisation prompt'
                return py_trees.common.Status.RUNNING
            if not result:
                self._publish_auth_context(False)
                self.stage = 'IDLE'
                return py_trees.common.Status.SUCCESS
            with self._lock:
                self._received_text = None
            self._deadline = time.monotonic() + self.timeout_seconds
            self.stage = 'WAIT_RESPONSE'
            self.feedback_message = 'waiting for shutdown authorisation'
            return py_trees.common.Status.RUNNING

        if self.stage == 'WAIT_RESPONSE':
            with self._lock:
                response = self._received_text
            if response is None and time.monotonic() < self._deadline:
                self.feedback_message = 'waiting for shutdown authorisation'
                return py_trees.common.Status.RUNNING

            self._publish_auth_context(False)
            if (
                response is not None
                and is_shutdown_authorisation(response)
            ):
                self.stage = 'SEND_SUCCESS_SPEECH'
                self.feedback_message = 'shutdown authorised'
            else:
                self.stage = 'SEND_FAILURE_SPEECH'
                self.feedback_message = 'shutdown authorisation failed'
            return py_trees.common.Status.RUNNING

        if self.stage == 'SEND_SUCCESS_SPEECH':
            if not self._start_speech(AUTHORISATION_ACCEPTED):
                self.feedback_message = 'waiting for /voice/speak'
                return py_trees.common.Status.RUNNING
            self.stage = 'WAIT_SUCCESS_SPEECH'
            return py_trees.common.Status.RUNNING

        if self.stage == 'WAIT_SUCCESS_SPEECH':
            result = self._poll_speech()
            if result is None:
                self.feedback_message = 'speaking authorisation received'
                return py_trees.common.Status.RUNNING
            self.stage = 'CALL_SHUTDOWN'
            self._service_deadline = time.monotonic() + self._service_wait_seconds
            return py_trees.common.Status.RUNNING

        if self.stage == 'CALL_SHUTDOWN':
            if not self.shutdown_client.service_is_ready():
                if time.monotonic() < self._service_deadline:
                    self.feedback_message = 'waiting for shutdown service'
                    return py_trees.common.Status.RUNNING
                self.node.get_logger().warning(
                    'Shutdown service unavailable after authorisation'
                )
                self._error_text = SHUTDOWN_FAILED
                self.stage = 'SEND_ERROR_SPEECH'
                return py_trees.common.Status.RUNNING
            self._shutdown_future = self.shutdown_client.call_async(
                Trigger.Request()
            )
            self.stage = 'WAIT_SHUTDOWN'
            self.feedback_message = 'requesting shutdown'
            return py_trees.common.Status.RUNNING

        if self.stage == 'WAIT_SHUTDOWN':
            if self._shutdown_future is None or not self._shutdown_future.done():
                self.feedback_message = 'requesting shutdown'
                return py_trees.common.Status.RUNNING
            try:
                response = self._shutdown_future.result()
            except Exception as exc:
                self.node.get_logger().warning(
                    f'Shutdown service call failed: {exc}'
                )
                self._error_text = SHUTDOWN_FAILED
                self.stage = 'SEND_ERROR_SPEECH'
                return py_trees.common.Status.RUNNING
            if response is not None and response.success:
                self.node.get_logger().info(
                    'System shutdown scheduled: '
                    f'{getattr(response, "message", "")}'
                )
                self._shutdown_deadline = time.monotonic() + 15.0
                self.stage = 'SHUTDOWN_SCHEDULED'
                self.feedback_message = 'shutdown scheduled'
                return py_trees.common.Status.RUNNING
            message = getattr(response, 'message', '') if response else ''
            self.node.get_logger().warning(
                f'Shutdown request was rejected: {message}'
            )
            self._error_text = SHUTDOWN_FAILED
            self.stage = 'SEND_ERROR_SPEECH'
            return py_trees.common.Status.RUNNING

        if self.stage == 'SHUTDOWN_SCHEDULED':
            if time.monotonic() >= self._shutdown_deadline:
                self.node.get_logger().warning(
                    'Shutdown was scheduled but the system is still running'
                )
                return self._finish()
            self.feedback_message = 'shutdown scheduled'
            return py_trees.common.Status.RUNNING

        if self.stage == 'SEND_FAILURE_SPEECH':
            if not self._start_speech(AUTHORISATION_FAILED):
                self.feedback_message = 'waiting for /voice/speak'
                return py_trees.common.Status.RUNNING
            self.stage = 'WAIT_FAILURE_SPEECH'
            return py_trees.common.Status.RUNNING

        if self.stage == 'WAIT_FAILURE_SPEECH':
            result = self._poll_speech()
            if result is None:
                self.feedback_message = 'speaking authorisation failure'
                return py_trees.common.Status.RUNNING
            return self._finish()

        if self.stage == 'SEND_ERROR_SPEECH':
            if not self._start_speech(self._error_text or SHUTDOWN_FAILED):
                self.feedback_message = 'waiting for /voice/speak'
                return py_trees.common.Status.RUNNING
            self.stage = 'WAIT_ERROR_SPEECH'
            return py_trees.common.Status.RUNNING

        if self.stage == 'WAIT_ERROR_SPEECH':
            result = self._poll_speech()
            if result is None:
                self.feedback_message = 'speaking shutdown failure'
                return py_trees.common.Status.RUNNING
            return self._finish()

        return self._finish()
