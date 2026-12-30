"""BT-managed proactive speech with diary-gating and calendar lead-ins."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import threading
import time

import py_trees
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from std_msgs.msg import String

from k9_interfaces_pkg.action import SpeakText

try:
    from .k9_blackboard import (
        BlackboardKey,
        DialogueState,
        SystemMode,
    )
    from .proactive_logic import (
        find_calendar_reminder,
        format_calendar_reminder_text,
        format_proactive_news_text,
        is_diary_clear,
        news_item_key,
        select_news_item,
    )
except ImportError:  # direct execution from source directory
    from k9_blackboard import (
        BlackboardKey,
        DialogueState,
        SystemMode,
    )
    from proactive_logic import (
        find_calendar_reminder,
        format_calendar_reminder_text,
        format_proactive_news_text,
        is_diary_clear,
        news_item_key,
        select_news_item,
    )


class ProactiveInitiativeManager(py_trees.behaviour.Behaviour):
    """Speak fresh news or calendar reminders during silent conversation idle."""

    def __init__(
        self,
        node: Node,
        name: str = 'Proactive Initiative Manager',
    ) -> None:
        super().__init__(name=name)
        self.node = node

        self.enabled = bool(self._param(
            'proactive.enabled',
            True,
        ))
        self.silence_seconds = max(0.0, float(self._param(
            'proactive.silence_seconds',
            30.0,
        )))
        self.diary_buffer_minutes = max(0.0, float(self._param(
            'proactive.diary_buffer_minutes',
            15.0,
        )))
        self.calendar_lead_minutes = max(0.0, float(self._param(
            'proactive.calendar_reminder_lead_minutes',
            15.0,
        )))
        self.global_cooldown_seconds = max(0.0, float(self._param(
            'proactive.global_cooldown_seconds',
            60.0,
        )))
        self.news_cooldown_seconds = max(0.0, float(self._param(
            'proactive.news_cooldown_seconds',
            3600.0,
        )))
        self.news_ttl_seconds = max(1.0, float(self._param(
            'proactive.news_candidate_ttl_seconds',
            3600.0,
        )))
        self.calendar_max_age_seconds = max(1.0, float(self._param(
            'proactive.calendar_max_age_seconds',
            900.0,
        )))
        self.activity_topic = str(self._param(
            'proactive.activity_topic',
            '/interaction/activity',
        ))
        self.calendar_events_topic = str(self._param(
            'proactive.calendar_events_topic',
            '/calendar/events',
        ))
        self.news_topic = str(self._param(
            'proactive.news_topic',
            '/news/briefing',
        ))

        self.blackboard = self.attach_blackboard_client(
            name=name,
            namespace='k9',
        )
        for key in (
            BlackboardKey.DIALOGUE_CONVERSATION_ACTIVE,
            BlackboardKey.DIALOGUE_STATE,
            BlackboardKey.DIALOGUE_COMMAND,
            BlackboardKey.DIALOGUE_PENDING_RESPONSE,
            BlackboardKey.AUDIO_IS_TALKING,
            BlackboardKey.AUDIO_HEARD_TEXT,
            BlackboardKey.AUDIO_LAST_EVENT,
            BlackboardKey.AUDIO_DESIRED_MODE,
            BlackboardKey.SYSTEM_MODE,
            BlackboardKey.SAFETY_EMERGENCY_ACTIVE,
        ):
            self.blackboard.register_key(
                key=key,
                access=py_trees.common.Access.READ,
            )

        self.speak_client = ActionClient(
            node,
            SpeakText,
            '/voice/speak',
        )

        self._lock = threading.Lock()
        self._interaction_activity = 'IDLE'
        self._calendar_events = []
        self._calendar_seen_at = 0.0
        self._news_initialized = False
        self._news_seen_keys = set()
        self._pending_news = []
        self._reminded_calendar_keys = set()

        self._last_activity_at = None
        self._last_heard_text = ''
        self._last_audio_event = ''
        self._last_dialogue_state = None
        self._last_conversation_active = False
        self._voice_active = False
        self._voice_text = ''
        self._voice_kind = ''
        self._voice_key = None
        self._goal_future = None
        self._goal_handle = None
        self._result_future = None
        self._global_next_allowed = 0.0
        self._news_next_allowed = 0.0

        latched_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        node.create_subscription(
            String,
            self.activity_topic,
            self._activity_callback,
            10,
        )
        node.create_subscription(
            String,
            self.calendar_events_topic,
            self._calendar_callback,
            latched_qos,
        )
        node.create_subscription(
            String,
            self.news_topic,
            self._news_callback,
            latched_qos,
        )

    def _param(self, name: str, default):
        if not self.node.has_parameter(name):
            self.node.declare_parameter(name, default)
        return self.node.get_parameter(name).value

    # ------------------------------------------------------------------
    # ROS callbacks
    # ------------------------------------------------------------------

    def _activity_callback(self, msg: String) -> None:
        value = str(msg.data).strip().upper() or 'IDLE'
        with self._lock:
            self._interaction_activity = value

    def _calendar_callback(self, msg: String) -> None:
        try:
            payload = json.loads(str(msg.data))
        except (TypeError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        events = payload.get('events')
        if not isinstance(events, list):
            return
        with self._lock:
            self._calendar_events = [
                event for event in events
                if isinstance(event, dict)
            ]
            self._calendar_seen_at = time.monotonic()

    def _news_callback(self, msg: String) -> None:
        try:
            payload = json.loads(str(msg.data))
        except (TypeError, ValueError):
            return
        if not isinstance(payload, dict):
            return
        items = payload.get('items')
        if not isinstance(items, list):
            return
        now = time.monotonic()
        with self._lock:
            if not self._news_initialized:
                self._news_seen_keys = {
                    key for item in items
                    if isinstance(item, dict)
                    and (key := news_item_key(item))
                }
                self._news_initialized = True
                self.node.get_logger().info(
                    'Proactive news baseline captured: '
                    f'{len(self._news_seen_keys)} items'
                )
                return

            new_items = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                key = news_item_key(item)
                if not key or key in self._news_seen_keys:
                    continue
                self._news_seen_keys.add(key)
                new_items.append(item)

            selected = select_news_item(new_items) if new_items else None
            if selected is not None:
                key = news_item_key(selected)
                self._pending_news.append({
                    'key': key,
                    'speech': format_proactive_news_text(selected),
                    'created_at': now,
                    'expires_at': now + self.news_ttl_seconds,
                    'source': str(selected.get('source') or 'News'),
                })
                self.node.get_logger().info(
                    'Proactive news candidate queued: '
                    f'{self._pending_news[-1]["speech"]!r}'
                )

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _calendar_snapshot(self, now_monotonic: float):
        with self._lock:
            events = list(self._calendar_events)
            seen_at = self._calendar_seen_at
        if not events and seen_at <= 0.0:
            return None, False
        if seen_at <= 0.0:
            return None, False
        if now_monotonic - seen_at > self.calendar_max_age_seconds:
            return None, False
        return events, True

    def _next_news_candidate(self, now_monotonic: float):
        with self._lock:
            self._pending_news = [
                candidate for candidate in self._pending_news
                if candidate.get('expires_at', 0.0) > now_monotonic
            ]
            if not self._pending_news:
                return None
            candidate = self._pending_news.pop(0)
        return candidate

    def _update_silence_timer(
        self,
        *,
        now: float,
        conversation_active: bool,
        dialogue_state: str,
        command: str,
        pending_response: str,
        talking: bool,
        heard_text: str,
        audio_event: str,
        activity: str,
    ) -> None:
        busy = (
            not conversation_active
            or dialogue_state != DialogueState.IDLE
            or bool(command)
            or bool(pending_response)
            or talking
            or activity != 'IDLE'
        )
        if not conversation_active:
            self._last_activity_at = None
        elif (
            busy
            or not self._last_conversation_active
            or heard_text != self._last_heard_text
            or audio_event != self._last_audio_event
            or dialogue_state != self._last_dialogue_state
            or self._voice_active
        ):
            self._last_activity_at = now
        elif self._last_activity_at is None:
            self._last_activity_at = now

        self._last_conversation_active = conversation_active
        self._last_heard_text = heard_text
        self._last_audio_event = audio_event
        self._last_dialogue_state = dialogue_state

    # ------------------------------------------------------------------
    # Speech action
    # ------------------------------------------------------------------

    def _start_speech(
        self,
        text: str,
        *,
        kind: str,
        key,
        now: float,
    ) -> bool:
        if not self.speak_client.server_is_ready():
            self.feedback_message = 'waiting for /voice/speak'
            return False

        goal = SpeakText.Goal()
        goal.text = text
        goal.owner = 'proactive'
        goal.priority = 60
        goal.interrupt_lower_priority = False
        goal.clear_lower_priority = False

        self._voice_active = True
        self._voice_text = text
        self._voice_kind = kind
        self._voice_key = key
        self._goal_future = self.speak_client.send_goal_async(goal)
        self._goal_handle = None
        self._result_future = None
        self._last_activity_at = now
        self.feedback_message = 'proactive speech queued'
        self.node.get_logger().info(
            f'Proactive speech queued ({kind}): {text!r}'
        )
        return True

    def _finish_speech(self, now: float, success: bool) -> None:
        kind = self._voice_kind
        text = self._voice_text
        if success:
            self.node.get_logger().info(
                f'Proactive speech complete ({kind}): {text!r}'
            )
        else:
            self.node.get_logger().warning(
                f'Proactive speech failed ({kind}): {text!r}'
            )
        if kind == 'news':
            self._news_next_allowed = now + self.news_cooldown_seconds
        self._global_next_allowed = now + self.global_cooldown_seconds
        self._voice_active = False
        self._voice_text = ''
        self._voice_kind = ''
        self._voice_key = None
        self._goal_future = None
        self._goal_handle = None
        self._result_future = None
        self._last_activity_at = now

    def _progress_speech(self, now: float) -> None:
        if not self._voice_active:
            return
        self._last_activity_at = now

        if self._goal_handle is None:
            if self._goal_future is None or not self._goal_future.done():
                self.feedback_message = 'proactive speech pending'
                return
            try:
                handle = self._goal_future.result()
            except Exception as exc:
                self.node.get_logger().warning(
                    f'Proactive speech goal failed: {exc}'
                )
                self._finish_speech(now, False)
                return
            if handle is None or not handle.accepted:
                self.node.get_logger().warning(
                    'Proactive speech goal was rejected'
                )
                self._finish_speech(now, False)
                return
            self._goal_handle = handle
            self._result_future = handle.get_result_async()
            if self._voice_kind == 'calendar' and self._voice_key is not None:
                self._reminded_calendar_keys.add(self._voice_key)
            self.feedback_message = 'proactive speaking'
            return

        if self._result_future is None or not self._result_future.done():
            self.feedback_message = 'proactive speaking'
            return

        success = False
        try:
            wrapped = self._result_future.result()
            success = bool(wrapped.result.success)
        except Exception as exc:
            self.node.get_logger().warning(
                f'Proactive speech result failed: {exc}'
            )
        self._finish_speech(now, success)

    # ------------------------------------------------------------------
    # BT update
    # ------------------------------------------------------------------

    def update(self) -> py_trees.common.Status:
        if not self.enabled:
            self.feedback_message = 'proactive speech disabled'
            return py_trees.common.Status.RUNNING

        now = time.monotonic()
        now_dt = datetime.now(timezone.utc)

        conversation_active = bool(self.blackboard.get(
            BlackboardKey.DIALOGUE_CONVERSATION_ACTIVE
        ))
        dialogue_state = str(self.blackboard.get(
            BlackboardKey.DIALOGUE_STATE
        ) or '')
        command = str(self.blackboard.get(
            BlackboardKey.DIALOGUE_COMMAND
        ) or '').strip()
        pending_response = str(self.blackboard.get(
            BlackboardKey.DIALOGUE_PENDING_RESPONSE
        ) or '').strip()
        talking = bool(self.blackboard.get(
            BlackboardKey.AUDIO_IS_TALKING
        ))
        heard_text = str(self.blackboard.get(
            BlackboardKey.AUDIO_HEARD_TEXT
        ) or '')
        audio_event = str(self.blackboard.get(
            BlackboardKey.AUDIO_LAST_EVENT
        ) or '')
        system_mode = str(self.blackboard.get(
            BlackboardKey.SYSTEM_MODE
        ) or SystemMode.NORMAL).upper()
        emergency = bool(self.blackboard.get(
            BlackboardKey.SAFETY_EMERGENCY_ACTIVE
        ))
        with self._lock:
            activity = self._interaction_activity

        self._update_silence_timer(
            now=now,
            conversation_active=conversation_active,
            dialogue_state=dialogue_state,
            command=command,
            pending_response=pending_response,
            talking=talking,
            heard_text=heard_text,
            audio_event=audio_event,
            activity=activity,
        )

        if self._voice_active:
            self._progress_speech(now)
            return py_trees.common.Status.RUNNING

        calendar_events, calendar_fresh = (
            self._calendar_snapshot(now)
        )

        if not conversation_active:
            self.feedback_message = 'not in conversation'
            return py_trees.common.Status.RUNNING
        if emergency or system_mode != SystemMode.NORMAL:
            self.feedback_message = 'blocked by safety/system mode'
            return py_trees.common.Status.RUNNING
        if (
            dialogue_state != DialogueState.IDLE
            or command
            or pending_response
            or talking
            or activity != 'IDLE'
        ):
            self.feedback_message = 'dialogue or audio busy'
            return py_trees.common.Status.RUNNING
        if not calendar_fresh:
            self.feedback_message = 'waiting for calendar data'
            return py_trees.common.Status.RUNNING
        if (
            self._last_activity_at is None
            or now - self._last_activity_at < self.silence_seconds
        ):
            self.feedback_message = 'waiting for silence period'
            return py_trees.common.Status.RUNNING

        reminder = find_calendar_reminder(
            calendar_events,
            now_dt,
            lead_minutes=self.calendar_lead_minutes,
            reminded_keys=self._reminded_calendar_keys,
        )
        if reminder is not None:
            text = format_calendar_reminder_text(
                reminder['summary'],
                reminder['minutes'],
            )
            self._start_speech(
                text,
                kind='calendar',
                key=reminder['key'],
                now=now,
            )
            return py_trees.common.Status.RUNNING

        if now < self._global_next_allowed:
            self.feedback_message = 'global proactive cooldown'
            return py_trees.common.Status.RUNNING
        if now < self._news_next_allowed:
            self.feedback_message = 'news proactive cooldown'
            return py_trees.common.Status.RUNNING
        if not is_diary_clear(
            calendar_events,
            now_dt,
            buffer_minutes=self.diary_buffer_minutes,
        ):
            self.feedback_message = 'diary slot busy'
            return py_trees.common.Status.RUNNING

        candidate = self._next_news_candidate(now)
        if candidate is None:
            self.feedback_message = 'no proactive candidate'
            return py_trees.common.Status.RUNNING

        if not self._start_speech(
            candidate['speech'],
            kind='news',
            key=candidate['key'],
            now=now,
        ):
            with self._lock:
                self._pending_news.insert(0, candidate)
            return py_trees.common.Status.RUNNING

        return py_trees.common.Status.RUNNING
