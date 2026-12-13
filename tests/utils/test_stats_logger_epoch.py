"""``StatsLogger.log`` records ``time/epoch`` and prefixes the console header when ``epoch`` is passed."""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from typing import Any

from platoon.utils.stats_logger import StatsLogger, StatsLoggerConfig, WandBConfig


def test_stats_logger_logs_time_epoch_and_header_when_epoch_is_passed(tmp_path, monkeypatch, caplog):
    logged: list[tuple[dict[str, Any], int | None]] = []
    wandb: Any = SimpleNamespace(log=lambda stats, step=None: logged.append((dict(stats), step)))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    config = StatsLoggerConfig(log_dir=str(tmp_path), wandb=WandBConfig(mode="disabled"), print_stats=True)
    stats_logger = StatsLogger(config)
    started: Any = object()
    stats_logger._wandb_run = started  # as if W&B had started

    with caplog.at_level(logging.INFO, logger="platoon.utils.stats_logger"):
        stats_logger.log(step=1, stats={"train/loss": 1.0}, epoch=0)
        stats_logger.log(step=2, stats={"train/loss": 0.5}, epoch=1)

    assert [(stats["time/step"], stats["time/epoch"], step) for stats, step in logged] == [
        (1, 0, 1),
        (2, 1, 2),
    ]
    assert "Epoch 0 | Step 1" in caplog.text
    assert "Epoch 1 | Step 2" in caplog.text
