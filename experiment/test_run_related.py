"""挑测试的脚本 ``experiment/run_related.py``：每个测试文件恰好归在一个组里。

新加了测试文件没归组，或者一个文件归进了两个组，这里过不了。
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiment"))

import run_related  # noqa: E402


def test_every_test_file_belongs_to_exactly_one_group():
    listed = [name for topic in run_related.TOPICS for name in run_related.GROUPS[topic]]
    listed = [name for name in listed if (REPO / name).exists()]     # tests/ 只在本地
    assert sorted(listed) == sorted(run_related.every())
    assert len(listed) == len(set(listed))
