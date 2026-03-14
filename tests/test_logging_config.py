"""Tests for the structured logging configuration."""

import json
import logging

import pytest

from api.logging_config import get_logger, setup_logging

pytestmark = pytest.mark.unit


class TestSetupLogging:
    def test_creates_log_directory(self, tmp_path, monkeypatch):
        log_dir = tmp_path / "logs"
        log_file = log_dir / "app.jsonl"
        monkeypatch.setattr("api.logging_config._LOG_DIR", log_dir)
        monkeypatch.setattr("api.logging_config._LOG_FILE", log_file)
        setup_logging("INFO")
        assert log_dir.exists()

    def test_writes_json_to_file(self, tmp_path, monkeypatch):
        log_dir = tmp_path / "logs"
        log_file = log_dir / "app.jsonl"
        monkeypatch.setattr("api.logging_config._LOG_DIR", log_dir)
        monkeypatch.setattr("api.logging_config._LOG_FILE", log_file)
        setup_logging("DEBUG")
        logger = logging.getLogger("test.json_output")
        logger.info("test_event", extra={"key": "value"})
        content = log_file.read_text()
        assert content.strip()
        line = json.loads(content.strip().split("\n")[-1])
        assert "event" in line
        assert "timestamp" in line

    def test_log_level_respected(self, tmp_path, monkeypatch):
        log_dir = tmp_path / "logs"
        log_file = log_dir / "app.jsonl"
        monkeypatch.setattr("api.logging_config._LOG_DIR", log_dir)
        monkeypatch.setattr("api.logging_config._LOG_FILE", log_file)
        setup_logging("ERROR")
        root = logging.getLogger()
        assert root.level == logging.ERROR


class TestGetLogger:
    def test_returns_bound_logger(self):
        log = get_logger("test.module")
        assert log is not None
        assert hasattr(log, "info")
        assert hasattr(log, "error")
        assert hasattr(log, "warning")
