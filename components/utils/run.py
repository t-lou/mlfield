"""One call that starts every run the same way: output directory, log file in it, config snapshot in it."""

from datetime import datetime
from pathlib import Path

import yaml

from components.utils.config import args_to_dict, config_to_text
from components.utils.logger import configure_logger, logger

CONFIG_NAME = "config.yaml"


def _snapshot(text: str, output_dir: Path) -> Path:
    """``config.yaml`` on the first start; a resumed run with changed values adds ``config_<time>.yaml``
    instead of overwriting the original."""
    path = output_dir / CONFIG_NAME
    if path.exists() and path.read_text(encoding="utf-8") != text:
        path = output_dir / f"config_{datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')}.yaml"
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    return path


def setup_run(name: str, output_dir: str | Path, cfg=None, *, args=None, level: str = "INFO") -> Path:
    """Create ``output_dir``, log to ``<output_dir>/<name>_<time>.log`` (and the console), snapshot the config.

    ``cfg`` is a dataclass config (written with ``dump_yaml`` conventions); scripts without one pass the parsed
    ``argparse`` namespace as ``args``. Returns the output directory.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logger(name, level=level, log_dir=output_dir)
    if cfg is not None:
        text = config_to_text(cfg)
    elif args is not None:
        text = yaml.safe_dump(args_to_dict(args), sort_keys=False)
    else:
        return output_dir
    path = _snapshot(text, output_dir)
    logger.info("Run setup of %s, config saved to %s:\n%s", name, path, text)
    return output_dir
