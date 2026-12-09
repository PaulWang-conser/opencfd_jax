"""第八步 U2：输出间隔的校验；Step 8 二阶段 D 的编译缓存配置键。

锁两件事：
  1. ``--kstep-show``、``--kstep-save`` 不是正整数时，单块运行在启动时报一行“配置错误”，
     退出码 2，没有 traceback，没有输出文件；
  2. 直接调用 ``main.run`` 拿到的是 ``ConfigError``。

正常值照常运行、存盘的文件名不变，由走正式入口的测试守着。

编译缓存（``numerics.compile_cache``、``numerics.compile_cache_dir``）：缺省关；开了以后地址
缺省是 ``<output.dir>/jax-cache``；环境变量已经设过就不动；目录写不进去就关掉并打一行提示。
"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from opencfd_jax.src import config

config.enable_x64()

import jax  # noqa: E402

from opencfd_jax.src import init, main, runtime_config  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
BAD = [("--kstep-save", "kstep_save", "0"), ("--kstep-show", "kstep_show", "0"),
       ("--kstep-save", "kstep_save", "-1"), ("--kstep-show", "kstep_show", "-1")]
IDS = ["kstep-save=0", "kstep-show=0", "kstep-save=-1", "kstep-show=-1"]


@pytest.mark.parametrize("option, name, value", BAD, ids=IDS)
def test_non_positive_output_interval_is_rejected_at_startup(tmp_path, option, name, value):
    """Covers AE5。"""
    out = tmp_path / "out"
    done = subprocess.run(
        [sys.executable, "-m", "opencfd_jax.src.main", "--dt", "1e-4", "--end-time", "1e-4",
         option, value, "--out-dir", str(out)],
        cwd=PROJECT, capture_output=True, text=True)
    assert done.returncode == 2, done.stderr
    assert "Traceback" not in done.stderr
    reported = [line for line in done.stderr.splitlines() if "config error" in line]
    assert len(reported) == 1 and name in reported[0], done.stderr
    assert not out.exists() or not list(out.iterdir())


@pytest.mark.parametrize("option, name, value", BAD, ids=IDS)
def test_main_run_raises_config_error(option, name, value):
    args = main.build_parser().parse_args(
        ["--dt", "1e-4", "--end-time", "1e-4", option, value])
    with pytest.raises(runtime_config.ConfigError, match=name):
        main.run(args)


# ---- 编译缓存（V1.0 计划 Step 8 二阶段 D） ----


@pytest.fixture
def cache_switch(monkeypatch):
    """改动 JAX 的编译缓存开关前后都还原，环境变量也清掉，别漏给同一进程里的别的用例。"""
    for key in ("JAX_ENABLE_COMPILATION_CACHE", "JAX_COMPILATION_CACHE_DIR"):
        monkeypatch.delenv(key, raising=False)
    before = (jax.config.jax_enable_compilation_cache, jax.config.jax_compilation_cache_dir)
    yield
    jax.config.update("jax_enable_compilation_cache", before[0])
    jax.config.update("jax_compilation_cache_dir", before[1])


def test_the_compile_cache_is_off_unless_the_config_asks_for_it(cache_switch, tmp_path):
    args = SimpleNamespace(out_dir=str(tmp_path / "out"))
    init.configure_runtime(args)
    assert jax.config.jax_enable_compilation_cache is False
    assert not (tmp_path / "out" / "jax-cache").exists()


def test_the_cache_goes_into_the_output_folder_by_default(cache_switch, tmp_path):
    args = SimpleNamespace(compile_cache=True, out_dir=str(tmp_path / "out"))
    init.configure_runtime(args)
    assert jax.config.jax_enable_compilation_cache is True
    assert jax.config.jax_compilation_cache_dir == str(tmp_path / "out" / "jax-cache")
    assert (tmp_path / "out" / "jax-cache").is_dir()


def test_an_unwritable_cache_folder_turns_the_cache_off(cache_switch, tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")            # 目录名被一个文件占了，建不出来
    init.configure_runtime(SimpleNamespace(compile_cache=True, compile_cache_dir=str(blocker)))
    assert jax.config.jax_enable_compilation_cache is False
    assert "compile cache is off" in capsys.readouterr().out


def test_environment_variables_win_over_the_config(cache_switch, monkeypatch, tmp_path):
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", str(tmp_path / "from-env"))
    init.configure_runtime(SimpleNamespace(compile_cache=True, out_dir=str(tmp_path / "out")))
    assert jax.config.jax_compilation_cache_dir != str(tmp_path / "out" / "jax-cache")


def test_the_cache_keys_are_validated_and_relative_paths_follow_the_config(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(json.dumps({"numerics": {"compile_cache": True,
                                             "compile_cache_dir": "cache-here"}}),
                    encoding="utf-8")
    parsed = runtime_config.load_config(str(path))
    assert parsed.values["compile_cache"] is True
    assert parsed.values["compile_cache_dir"] == str(tmp_path / "cache-here")
    path.write_text(json.dumps({"numerics": {"compile_cache": "yes"}}), encoding="utf-8")
    with pytest.raises(runtime_config.ConfigError, match="compile_cache"):
        runtime_config.load_config(str(path))
