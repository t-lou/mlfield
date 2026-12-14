import logging

from components.utils.logger import configure_logger


def test_configure_logger_writes_to_optional_directory_and_reconfigures(tmp_path):
    root_logger = logging.getLogger()
    previous_handlers = list(root_logger.handlers)
    previous_state = (root_logger.name, root_logger.level, root_logger.propagate)
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"

    try:
        configured_logger = configure_logger("test_logger", log_dir=first_dir)
        configured_logger.info("first destination")
        first_files = list(first_dir.glob("test_logger_*.log"))
        assert len(first_files) == 1
        assert "first destination" in first_files[0].read_text(encoding="utf-8")

        configured_logger = configure_logger("test_logger", log_dir=second_dir)
        configured_logger.info("second destination")
        second_files = list(second_dir.glob("test_logger_*.log"))
        assert len(second_files) == 1
        assert "second destination" in second_files[0].read_text(encoding="utf-8")
        assert (
            len([handler for handler in configured_logger.handlers if getattr(handler, "_mlfield_configured", False)])
            == 2
        )
    finally:
        for handler in root_logger.handlers[:]:
            if handler not in previous_handlers:
                root_logger.removeHandler(handler)
                handler.close()
        root_logger.handlers[:] = previous_handlers
        root_logger.name, root_logger.level, root_logger.propagate = previous_state
