from __future__ import annotations

import pytest

from fxbot import notify


def test_send_without_telegram_configuration_prints_only(monkeypatch, capsys):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    notify.send("test signal")
    assert "test signal" in capsys.readouterr().out


def test_send_rejects_token_without_chat_id(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    with pytest.raises(RuntimeError, match="TELEGRAM_CHAT_ID"):
        notify.send("test signal")


def test_send_raises_when_telegram_rejects_message(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test-token")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "111,222")
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    calls = []

    def fake_post(url, payload):
        calls.append(payload["chat_id"])
        return payload["chat_id"] == "111", "HTTP 403 bot blocked"

    monkeypatch.setattr(notify, "_post", fake_post)
    with pytest.raises(RuntimeError, match="Telegram delivery failed"):
        notify.send("test signal")
    assert calls == ["111", "222"]
