"""Tests for the shutdown authorisation BT dialogue stages."""

from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import py_trees
    from k9_bt_pkg.shutdown_behaviour import (
        AUTHORISATION_ACCEPTED,
        AUTHORISATION_FAILED,
        AUTHORISATION_PROMPT,
        SHUTDOWN_FAILED,
        SystemShutdownDialogue,
    )
except Exception as exc:  # pragma: no cover
    py_trees = None
    SystemShutdownDialogue = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


class FakeFuture:
    def __init__(self, result):
        self._result = result

    def done(self):
        return True

    def result(self):
        return self._result


class FakeShutdownClient:
    def __init__(self, success=True):
        self.success = success
        self.calls = 0

    def service_is_ready(self):
        return True

    def call_async(self, request):
        del request
        self.calls += 1
        return FakeFuture(SimpleNamespace(
            success=self.success,
            message='ok' if self.success else 'denied',
        ))


class FakeLogger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(('info', message))

    def warning(self, message):
        self.messages.append(('warning', message))


def make_leaf(success=True):
    leaf = object.__new__(SystemShutdownDialogue)
    py_trees.behaviour.Behaviour.__init__(leaf, name='test')
    leaf._lock = threading.Lock()
    leaf.timeout_seconds = 10.0
    leaf._service_wait_seconds = 3.0
    leaf.stage = 'IDLE'
    leaf._received_text = None
    leaf._deadline = 0.0
    leaf._service_deadline = 0.0
    leaf._shutdown_deadline = 0.0
    leaf._speak_future = None
    leaf._speak_handle = None
    leaf._speak_result_future = None
    leaf._shutdown_future = None
    leaf._error_text = ''
    leaf.spoken = []
    leaf.contexts = []
    leaf.shutdown_client = FakeShutdownClient(success)
    leaf.node = SimpleNamespace(get_logger=lambda: FakeLogger())
    leaf._start_speech = lambda text: (leaf.spoken.append(text) or True)
    leaf._poll_speech = lambda: True
    leaf._publish_auth_context = (
        lambda pending: leaf.contexts.append(pending)
    )
    return leaf


@unittest.skipIf(SystemShutdownDialogue is None, f'ROS unavailable: {IMPORT_ERROR}')
class ShutdownDialogueTest(unittest.TestCase):
    def _advance_to_wait_response(self, leaf):
        leaf.initialise()
        leaf.update()
        leaf.update()
        leaf.update()
        self.assertEqual(leaf.stage, 'WAIT_RESPONSE')

    def test_authorisation_accepts_and_calls_shutdown(self):
        leaf = make_leaf()
        self._advance_to_wait_response(leaf)
        leaf._intent_callback(SimpleNamespace(
            intent='SHUTDOWN_AUTH_RESPONSE',
            text='Sierra Uniform Delta Oscar 700',
        ))
        leaf.update()
        leaf.update()
        leaf.update()
        leaf.update()
        status = leaf.update()
        self.assertEqual(leaf.spoken, [
            AUTHORISATION_PROMPT,
            AUTHORISATION_ACCEPTED,
        ])
        self.assertEqual(leaf.shutdown_client.calls, 1)
        self.assertEqual(leaf.stage, 'SHUTDOWN_SCHEDULED')
        self.assertTrue(py_trees.common.Status.RUNNING == status)
        self.assertEqual(leaf.contexts[-1], False)

    def test_wrong_code_says_not_received_and_returns(self):
        leaf = make_leaf()
        self._advance_to_wait_response(leaf)
        leaf._intent_callback(SimpleNamespace(
            intent='SHUTDOWN_AUTH_RESPONSE',
            text='Sierra Uniform Delta Oscar seven',
        ))
        leaf.update()
        leaf.update()
        status = leaf.update()
        self.assertEqual(leaf.spoken, [
            AUTHORISATION_PROMPT,
            AUTHORISATION_FAILED,
        ])
        self.assertEqual(leaf.shutdown_client.calls, 0)
        self.assertTrue(py_trees.common.Status.SUCCESS == status)
        self.assertEqual(leaf.contexts[-1], False)

    def test_timeout_says_not_received_and_returns(self):
        leaf = make_leaf()
        self._advance_to_wait_response(leaf)
        leaf._deadline = time.monotonic() - 1.0
        leaf.update()
        leaf.update()
        status = leaf.update()
        self.assertEqual(leaf.spoken, [
            AUTHORISATION_PROMPT,
            AUTHORISATION_FAILED,
        ])
        self.assertEqual(leaf.shutdown_client.calls, 0)
        self.assertTrue(py_trees.common.Status.SUCCESS == status)

    def test_shutdown_service_failure_reports_failure(self):
        leaf = make_leaf(success=False)
        self._advance_to_wait_response(leaf)
        leaf._intent_callback(SimpleNamespace(
            intent='SHUTDOWN_AUTH_RESPONSE',
            text='Sierra Uniform Delta Oscar seven hundred',
        ))
        leaf.update()
        leaf.update()
        leaf.update()
        leaf.update()
        leaf.update()
        leaf.update()
        status = leaf.update()
        self.assertEqual(leaf.spoken, [
            AUTHORISATION_PROMPT,
            AUTHORISATION_ACCEPTED,
            SHUTDOWN_FAILED,
        ])
        self.assertTrue(py_trees.common.Status.SUCCESS == status)


if __name__ == '__main__':
    unittest.main()
