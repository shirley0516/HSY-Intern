"""取数、建库、训练和预测共用的文件日志。"""

from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional


_FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"
_DATEFMT = "%Y%m%d %H:%M:%S"


def setup_logger(
    log_path: str | Path,
    name: str,
    *,
    verbose: bool = True,
) -> logging.Logger:
    """UTF-8 追加写入。同一文件再次运行时保留上次记录。"""

    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"{name}:{path.resolve()}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    class _ModuleName(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            record.name = name
            return True

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.addFilter(_ModuleName())
    logger.addHandler(file_handler)

    if verbose:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        stream_handler.addFilter(_ModuleName())
        logger.addHandler(stream_handler)
    return logger


def close_logger(logger: logging.Logger) -> None:
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)


@contextmanager
def log_stage(path: str | Path, name: str, *, verbose: bool = True) -> Iterator[logging.Logger]:
    """记录阶段起止。失败时写 ERROR 并原样抛出。"""

    logger = setup_logger(path, name, verbose=verbose)
    try:
        logger.info("开始")
        yield logger
        logger.info("完成")
    except Exception as error:
        logger.error("失败, %s", error)
        raise
    finally:
        close_logger(logger)


def setup_run_logger(log_path: Path, verbose: bool) -> logging.Logger:
    """兼容旧训练入口：返回可写文件日志的 logger。"""

    return setup_logger(log_path, "training", verbose=verbose)
