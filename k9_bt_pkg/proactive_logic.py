"""Pure scheduling and trigger-selection helpers for proactive speech."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


NEWS_SOURCE_RANK = {
    'BBC Science': 0,
    'Nature': 1,
    'arXiv': 2,
}


def parse_iso_datetime(value: Any) -> Optional[datetime]:
    text = str(value or '').strip()
    if not text:
        return None
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def normalise_events(
    events: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    result = []
    for raw in events:
        if not isinstance(raw, dict):
            continue
        start = parse_iso_datetime(
            raw.get('start_utc', raw.get('start'))
        )
        end = parse_iso_datetime(
            raw.get('end_utc', raw.get('end'))
        )
        if start is None or end is None:
            continue
        if end <= start:
            if bool(raw.get('all_day', False)):
                end = start + timedelta(days=1)
            else:
                end = start + timedelta(seconds=1)
        result.append({
            'summary': str(raw.get('summary') or 'Untitled event'),
            'start': start,
            'end': end,
            'all_day': bool(raw.get('all_day', False)),
        })
    result.sort(key=lambda item: (item['start'], item['summary']))
    return result


def event_key(event: Dict[str, Any]) -> Tuple[str, str]:
    start = event['start']
    if isinstance(start, str):
        start = parse_iso_datetime(start)
    return (
        str(event.get('summary') or 'Untitled event'),
        start.isoformat() if start is not None else '',
    )


def is_diary_clear(
    events: Iterable[Dict[str, Any]],
    now: datetime,
    buffer_minutes: float = 15.0,
) -> bool:
    """True when no event overlaps [now-buffer, now+buffer]."""
    normalised = normalise_events(events)
    buffer_delta = timedelta(minutes=max(0.0, float(buffer_minutes)))
    window_start = now - buffer_delta
    window_end = now + buffer_delta
    for event in normalised:
        if event['start'] < window_end and event['end'] > window_start:
            return False
    return True


def find_calendar_reminder(
    events: Iterable[Dict[str, Any]],
    now: datetime,
    lead_minutes: float = 15.0,
    reminded_keys: Optional[Iterable[Tuple[str, str]]] = None,
) -> Optional[Dict[str, Any]]:
    """Return the next timed event due for a lead-in reminder."""
    reminded = set(reminded_keys or ())
    normalised = normalise_events(events)
    lead_seconds = max(0.0, float(lead_minutes)) * 60.0
    candidates = []

    for event in normalised:
        if event['all_day']:
            continue
        key = event_key(event)
        if key in reminded:
            continue
        seconds_until = (event['start'] - now).total_seconds()
        if seconds_until <= 0.0 or seconds_until > lead_seconds:
            continue
        other_meeting = any(
            event_key(other) != key
            and not other['all_day']
            and other['start'] <= now < other['end']
            for other in normalised
        )
        if other_meeting:
            continue
        minutes = max(1, int(round(seconds_until / 60.0)))
        candidates.append((
            event['start'],
            key,
            {
                'key': key,
                'summary': event['summary'],
                'start': event['start'],
                'end': event['end'],
                'minutes': minutes,
            },
        ))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def news_item_key(item: Dict[str, Any]) -> str:
    link = str(item.get('link') or '').strip()
    if link:
        return 'url:' + link
    title = ' '.join(str(item.get('title') or '').split()).lower()
    if title:
        return 'title:' + title
    return ''


def select_news_item(
    items: Iterable[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    valid = [
        item for item in items
        if isinstance(item, dict) and news_item_key(item)
    ]
    if not valid:
        return None

    def sort_key(item: Dict[str, Any]):
        published = parse_iso_datetime(item.get('published'))
        timestamp = published.timestamp() if published else 0.0
        return (
            -timestamp,
            NEWS_SOURCE_RANK.get(str(item.get('source') or ''), 9),
            str(item.get('title') or ''),
        )

    return sorted(valid, key=sort_key)[0]


def _with_period(text: str) -> str:
    value = str(text or '').strip()
    if not value:
        return value
    if not value.endswith(('.', '?', '!')):
        value += '.'
    return value


def format_proactive_news_text(item: Dict[str, Any]) -> str:
    source = str(item.get('source') or 'News')
    title = ' '.join(str(item.get('title') or '').split())
    if len(title) > 140:
        title = title[:137].rstrip() + '...'
    if source == 'BBC Science':
        return _with_period(f'BBC Science reports: {title}')
    if source == 'Nature':
        return _with_period(f'Nature has a new item: {title}')
    if source == 'arXiv':
        return _with_period(f'A new arXiv paper is titled: {title}')
    return _with_period(f'News update: {title}')


def format_calendar_reminder_text(
    summary: str,
    minutes: int,
) -> str:
    unit = 'minute' if int(minutes) == 1 else 'minutes'
    return _with_period(
        f'You have {summary} in {int(minutes)} {unit}'
    )
