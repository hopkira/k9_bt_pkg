"""Offline tests for proactive speech trigger rules."""

from datetime import datetime, timezone
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k9_bt_pkg.proactive_logic import (  # noqa: E402
    find_calendar_reminder,
    format_calendar_reminder_text,
    format_proactive_news_text,
    is_diary_clear,
    news_item_key,
    normalise_events,
    select_news_item,
)


NOW = datetime(2026, 12, 30, 10, 0, tzinfo=timezone.utc)


def ev(summary, start, end, all_day=False):
    return {
        "summary": summary,
        "start_utc": start,
        "end_utc": end,
        "all_day": all_day,
    }


class ProactiveLogicTest(unittest.TestCase):
    def test_diary_buffer_rules(self):
        self.assertTrue(is_diary_clear([], NOW, 15))
        self.assertFalse(is_diary_clear(
            [ev("Current", "2026-12-30T09:50:00+00:00",
                "2026-12-30T10:05:00+00:00")],
            NOW,
            15,
        ))
        self.assertFalse(is_diary_clear(
            [ev("Soon", "2026-12-30T10:10:00+00:00",
                "2026-12-30T10:30:00+00:00")],
            NOW,
            15,
        ))
        self.assertTrue(is_diary_clear(
            [ev("Later", "2026-12-30T10:16:00+00:00",
                "2026-12-30T10:30:00+00:00")],
            NOW,
            15,
        ))
        self.assertTrue(is_diary_clear(
            [ev("Finished", "2026-12-30T09:30:00+00:00",
                "2026-12-30T09:44:00+00:00")],
            NOW,
            15,
        ))
        self.assertFalse(is_diary_clear(
            [ev("All day", "2026-12-30T00:00:00+00:00",
                "2026-12-31T00:00:00+00:00", all_day=True)],
            NOW,
            15,
        ))

    def test_calendar_lead_in_reminder(self):
        reminder = find_calendar_reminder(
            [ev("Standup", "2026-12-30T10:15:00+00:00",
                "2026-12-30T10:30:00+00:00")],
            NOW,
            lead_minutes=15,
        )
        self.assertIsNotNone(reminder)
        self.assertEqual(reminder["summary"], "Standup")
        self.assertEqual(reminder["minutes"], 15)
        self.assertEqual(
            format_calendar_reminder_text("Standup", 15),
            "You have Standup in 15 minutes.",
        )
        self.assertIsNone(find_calendar_reminder(
            [ev("Too late", "2026-12-30T10:16:00+00:00",
                "2026-12-30T10:30:00+00:00")],
            NOW,
            lead_minutes=15,
        ))
        self.assertIsNone(find_calendar_reminder(
            [ev("Already", "2026-12-30T10:15:00+00:00",
                "2026-12-30T10:30:00+00:00")],
            NOW,
            lead_minutes=15,
            reminded_keys=[(
                "Already",
                "2026-12-30T10:15:00+00:00",
            )],
        ))
        self.assertIsNone(find_calendar_reminder(
            [ev("All day", "2026-12-30T00:00:00+00:00",
                "2026-12-31T00:00:00+00:00", all_day=True)],
            NOW,
            lead_minutes=15,
        ))

    def test_calendar_reminder_skips_when_another_meeting_active(self):
        events = [
            ev("Previous", "2026-12-30T09:50:00+00:00",
               "2026-12-30T10:05:00+00:00"),
            ev("Standup", "2026-12-30T10:15:00+00:00",
               "2026-12-30T10:30:00+00:00"),
        ]
        self.assertIsNone(find_calendar_reminder(
            events,
            NOW,
            lead_minutes=15,
        ))
        later = datetime(2026, 12, 30, 10, 5, tzinfo=timezone.utc)
        reminder = find_calendar_reminder(
            events,
            later,
            lead_minutes=15,
        )
        self.assertIsNotNone(reminder)
        self.assertEqual(reminder["minutes"], 10)

    def test_news_selection_and_formatting(self):
        items = [
            {
                "source": "BBC Science",
                "title": "Older BBC item",
                "link": "https://bbc/old",
                "published": "2026-12-30T09:00:00+00:00",
            },
            {
                "source": "Nature",
                "title": "Newest Nature item",
                "link": "https://nature/new",
                "published": "2026-12-30T11:00:00+00:00",
            },
        ]
        selected = select_news_item(items)
        self.assertEqual(selected["title"], "Newest Nature item")
        self.assertEqual(
            news_item_key(selected),
            "url:https://nature/new",
        )
        self.assertEqual(
            format_proactive_news_text(selected),
            "Nature has a new item: Newest Nature item.",
        )
        self.assertEqual(
            format_proactive_news_text({
                "source": "arXiv",
                "title": "Robot paper.",
            }),
            "A new arXiv paper is titled: Robot paper.",
        )
        self.assertEqual(normalise_events([{"summary": "bad"}]), [])


if __name__ == "__main__":
    unittest.main()
