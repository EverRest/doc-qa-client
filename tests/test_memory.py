"""Tests for conversation memory: Redis operations, window trimming, budget management."""

from unittest.mock import MagicMock, patch

import pytest

from api.services.memory_service import ConversationMemory, history_to_messages, trim_history_to_budget

pytestmark = pytest.mark.unit


class TestTrimHistoryToBudget:
    def test_empty_history(self):
        assert trim_history_to_budget([], token_budget=1000) == []

    def test_zero_budget_returns_empty(self):
        history = [{"role": "user", "content": "hello"}]
        assert trim_history_to_budget(history, token_budget=0) == []

    def test_single_message_fits(self):
        history = [{"role": "user", "content": "hello"}]
        result = trim_history_to_budget(history, token_budget=100)
        assert len(result) == 1
        assert result[0]["content"] == "hello"

    def test_trims_oldest_messages_first(self):
        history = [
            {"role": "user", "content": "old question " * 20},
            {"role": "assistant", "content": "old answer " * 20},
            {"role": "user", "content": "new question"},
            {"role": "assistant", "content": "new answer"},
        ]
        result = trim_history_to_budget(history, token_budget=20)
        assert len(result) < 4
        assert result[-1]["content"] == "new answer"

    def test_preserves_chronological_order(self):
        history = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": "third"},
        ]
        result = trim_history_to_budget(history, token_budget=10000)
        contents = [m["content"] for m in result]
        assert contents == ["first", "second", "third"]

    def test_all_fit_returns_all(self):
        history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        result = trim_history_to_budget(history, token_budget=10000)
        assert len(result) == 2

    def test_negative_budget_returns_empty(self):
        history = [{"role": "user", "content": "hello"}]
        assert trim_history_to_budget(history, token_budget=-5) == []


class TestHistoryToMessages:
    def test_converts_correctly(self):
        history = [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]
        messages = history_to_messages(history)
        assert messages == [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}]

    def test_empty_history(self):
        assert history_to_messages([]) == []


class TestConversationMemoryWithMockedRedis:
    @pytest.fixture
    def mock_redis(self):
        with patch("api.services.memory_service.redis") as mock_redis_module:
            mock_client = MagicMock()
            mock_redis_module.from_url.return_value = mock_client
            mock_client.ping.return_value = True
            yield mock_client

    @pytest.fixture
    def memory(self, mock_redis):
        return ConversationMemory(redis_url="redis://localhost:6379/0", window_size=10, ttl_seconds=3600)

    def test_available_when_connected(self, memory):
        assert memory.available is True

    def test_add_message_calls_rpush_and_trim(self, memory, mock_redis):
        memory.add_message("sess-1", "user", "hello")
        mock_redis.rpush.assert_called_once()
        mock_redis.ltrim.assert_called_once()
        mock_redis.expire.assert_called_once()

    def test_get_history_returns_parsed_messages(self, memory, mock_redis):
        import json

        mock_redis.lrange.return_value = [
            json.dumps({"role": "user", "content": "hello"}),
            json.dumps({"role": "assistant", "content": "hi there"}),
        ]
        history = memory.get_history("sess-1")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[1]["content"] == "hi there"

    def test_get_history_empty_session(self, memory, mock_redis):
        mock_redis.lrange.return_value = []
        history = memory.get_history("sess-new")
        assert history == []

    def test_clear_deletes_key(self, memory, mock_redis):
        memory.clear("sess-1")
        mock_redis.delete.assert_called_once_with("session:sess-1:messages")

    def test_get_session_ids(self, memory, mock_redis):
        mock_redis.keys.return_value = ["session:abc:messages", "session:def:messages"]
        ids = memory.get_session_ids()
        assert "abc" in ids
        assert "def" in ids


class TestConversationMemoryUnavailable:
    def test_unavailable_when_connection_fails(self):
        with patch("api.services.memory_service.redis") as mock_redis_module:
            mock_redis_module.from_url.side_effect = ConnectionError("refused")
            mem = ConversationMemory(redis_url="redis://bad:6379/0")
            assert mem.available is False

    def test_operations_noop_when_unavailable(self):
        with patch("api.services.memory_service.redis") as mock_redis_module:
            mock_redis_module.from_url.side_effect = ConnectionError("refused")
            mem = ConversationMemory(redis_url="redis://bad:6379/0")
            mem.add_message("sess", "user", "hello")
            assert mem.get_history("sess") == []
            mem.clear("sess")
            assert mem.get_session_ids() == []

    def test_graceful_on_redis_error_during_get(self):
        with patch("api.services.memory_service.redis") as mock_redis_module:
            mock_client = MagicMock()
            mock_redis_module.from_url.return_value = mock_client
            mock_client.ping.return_value = True
            mem = ConversationMemory(redis_url="redis://localhost:6379/0")
            mock_client.lrange.side_effect = Exception("Redis error")
            assert mem.get_history("sess-1") == []

    def test_graceful_on_redis_error_during_add(self):
        with patch("api.services.memory_service.redis") as mock_redis_module:
            mock_client = MagicMock()
            mock_redis_module.from_url.return_value = mock_client
            mock_client.ping.return_value = True
            mem = ConversationMemory(redis_url="redis://localhost:6379/0")
            mock_client.rpush.side_effect = Exception("Redis error")
            mem.add_message("sess-1", "user", "test")
