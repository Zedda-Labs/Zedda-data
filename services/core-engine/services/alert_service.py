"""
AutoSage Core Engine — Outbound Alert Channels & Webhook Dispatcher (Phase A)
Formats and delivers Slack, Discord, and generic JSON alerts on drift spikes,
auto-retrain failures, and LLM monthly budget threshold breaches.
"""

import ipaddress
import logging
import socket
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from models.orm_models import AlertChannel, utc_now
from services import auth_service

logger = logging.getLogger("autosage.alerts")

_BLOCKED_WEBHOOK_HOSTS = {"localhost", "localhost.localdomain", "metadata.google.internal"}


_NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")


def _is_disallowed_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            addr = addr.ipv4_mapped
        elif addr in _NAT64_PREFIX:
            addr = ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
    return bool(
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    )


def validate_webhook_url(url: str) -> str:
    clean = (url or "").strip()
    parsed = urlparse(clean)
    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if parsed.scheme not in ("http", "https") or not parsed.netloc or not hostname:
        raise ValueError("Webhook URL must be a valid http:// or https:// endpoint")
    if hostname in _BLOCKED_WEBHOOK_HOSTS or hostname.endswith((".local", ".internal", ".localhost")):
        raise ValueError("Webhook URL cannot target internal or loopback hosts")
    if _is_disallowed_ip(hostname):
        raise ValueError("Webhook URL cannot target private, loopback, or link-local IP ranges")
    # Resolve hostname if possible and reject internal DNS answers (non-fatal if offline/unresolvable).
    try:
        infos = socket.getaddrinfo(hostname, None)
        for info in infos:
            ip = info[4][0].split("%", 1)[0]
            if _is_disallowed_ip(ip):
                raise ValueError("Webhook URL resolves to a private or internal IP address")
    except OSError:
        pass
    return clean


def redact_webhook_url(url: str) -> str:
    parsed = urlparse(url or "")
    tail = url[-6:] if len(url) > 12 else "***"
    return f"{parsed.scheme}://{parsed.netloc}/***{tail}"


def build_alert_payload(
    channel_type: str,
    *,
    event: str,
    title: str,
    message: str,
    project_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    meta = metadata or {}
    if channel_type == "slack":
        meta_lines = "\n".join(f"• *{k}*: `{v}`" for k, v in meta.items())
        body_text = f"*{title}*\n{message}" + (f"\n{meta_lines}" if meta_lines else "")
        return {
            "text": f"[{title}] {message}",
            "blocks": [
                {"type": "section", "text": {"type": "mrkdwn", "text": body_text}},
            ],
        }
    if channel_type == "discord":
        color = 15158332 if event in ("drift", "budget_cap", "retrain_failed") else 3066993
        return {
            "content": f"**{title}** — {message}",
            "embeds": [
                {
                    "title": title,
                    "description": message,
                    "color": color,
                    "fields": [
                        {"name": str(k), "value": str(v), "inline": True}
                        for k, v in list(meta.items())[:8]
                    ],
                }
            ],
        }
    return {
        "event": event,
        "title": title,
        "message": message,
        "project_id": project_id,
        "metadata": meta,
        "timestamp": utc_now().isoformat(),
    }


async def send_channel_webhook(
    channel: AlertChannel,
    *,
    event: str,
    title: str,
    message: str,
    project_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    http_client: Optional[httpx.AsyncClient] = None,
) -> Dict[str, Any]:
    """Deliver a single alert notification safely without crashing callers."""
    try:
        url = auth_service.decrypt_secret(channel.encrypted_url)
    except Exception as e:
        channel.last_error = f"Decrypt failed: {e}"
        return {"channel_id": channel.id, "sent": False, "status_code": None, "error": channel.last_error}

    payload = build_alert_payload(
        channel.channel_type or "slack",
        event=event,
        title=title,
        message=message,
        project_id=project_id,
        metadata=metadata,
    )

    try:
        if http_client is not None:
            resp = await http_client.post(url, json=payload, timeout=8.0)
        else:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(url, json=payload)
        channel.last_triggered_at = utc_now()
        if resp.status_code >= 400:
            channel.last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            return {"channel_id": channel.id, "sent": False, "status_code": resp.status_code, "error": channel.last_error}
        channel.last_error = None
        return {"channel_id": channel.id, "sent": True, "status_code": resp.status_code, "error": None}
    except Exception as e:
        channel.last_error = str(e)[:300]
        logger.warning(f"Alert webhook delivery failed for channel {channel.id}: {e}")
        return {"channel_id": channel.id, "sent": False, "status_code": None, "error": channel.last_error}


async def dispatch_alerts(
    db: AsyncSession,
    *,
    event: str,
    title: str,
    message: str,
    org_id: Optional[str] = None,
    project_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
    http_client: Optional[httpx.AsyncClient] = None,
) -> List[Dict[str, Any]]:
    """Query matching enabled AlertChannels for (org_id, project_id, event) and dispatch asynchronously."""
    stmt = select(AlertChannel).where(AlertChannel.enabled.is_(True))
    if org_id is not None:
        stmt = stmt.where(AlertChannel.org_id == org_id)
    else:
        stmt = stmt.where(AlertChannel.org_id.is_(None))

    if project_id is not None:
        stmt = stmt.where((AlertChannel.project_id == project_id) | (AlertChannel.project_id.is_(None)))

    channels = (await db.execute(stmt)).scalars().all()
    results: List[Dict[str, Any]] = []
    for ch in channels:
        events = ch.events_json or ["drift", "budget_cap", "retrain_failed"]
        if event != "test" and event not in events:
            continue
        res = await send_channel_webhook(
            ch,
            event=event,
            title=title,
            message=message,
            project_id=project_id,
            metadata=metadata,
            http_client=http_client,
        )
        results.append(res)
    if results:
        await db.flush()
    return results
