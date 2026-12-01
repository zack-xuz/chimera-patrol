"""SOP 判定超时配置：独立于 vlm.timeout_s，默认 90 秒，非正数被拒绝。"""
from pathlib import Path

import pytest
from pydantic import ValidationError

from chimera_patrol.config import SopSection, load_config

ROOT = Path(__file__).resolve().parents[2]
TEST_ENV = {"VLM_API_KEY": "dummy-for-test"}


def test_sop_check_timeout_defaults_to_90_seconds() -> None:
    assert SopSection().check_timeout_s == 90


@pytest.mark.parametrize("bad", [0, -1])
def test_sop_check_timeout_must_be_positive(bad: float) -> None:
    with pytest.raises(ValidationError):
        SopSection(check_timeout_s=bad)


@pytest.mark.parametrize("name", ["config.yaml", "config.demo.yaml"])
def test_shipped_configs_set_sop_timeout_independently_of_review(name: str) -> None:
    cfg = load_config(ROOT / name, env=TEST_ENV)
    assert cfg.sop.check_timeout_s == 90
    # 评审、兜底的超时保持 20 秒，SOP 超时不影响它们。
    assert cfg.vlm.timeout_s == 20
