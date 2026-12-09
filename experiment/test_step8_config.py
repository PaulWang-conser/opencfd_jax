"""第八步 U2：输出间隔的校验；Step 8 二阶段 D 的编译缓存配置键。

锁两件事：
  1. ``--kstep-show``、``--kstep-save`` 不是正整数时，单块运行在启动时报一行“配置错误”，
     退出码 2，没有 traceback，没有输出文件；
  2. 直接调用 ``main.run`` 拿到的是 ``ConfigError``。

正常值照常运行、存盘的文件名不变，由走正式入口的测试守着。

编译缓存（``numerics.compile_cache``、``numerics.compile_cache_dir``）：没给这个键就什么都不做；
明确写 ``true`` 才在首次编译前按 JSON 设一次，地址缺省是 ``<output.dir>/jax-cache``；之后再来的
配置不切换、只打诊断；明确写 ``false`` 也不去关已经开着的缓存；环境变量（进程启动值）优先；
目录写不进去就不开并打一行提示。
"""

import json
import os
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


def test_nothing_happens_without_the_key(cache_switch, tmp_path):
    """没给这个键就什么都不做：库调用不能把调用者自己开着的缓存关掉。"""
    init.configure_runtime(SimpleNamespace(out_dir=str(tmp_path / "out")))
    assert jax.config.jax_compilation_cache_dir is None
    assert not (tmp_path / "out" / "jax-cache").exists()


def test_the_cache_goes_into_the_output_folder_by_default(cache_switch, tmp_path):
    init.configure_runtime(SimpleNamespace(compile_cache=True, out_dir=str(tmp_path / "out")))
    assert jax.config.jax_enable_compilation_cache is True
    assert jax.config.jax_compilation_cache_dir == str(tmp_path / "out" / "jax-cache")
    assert (tmp_path / "out" / "jax-cache").is_dir()


def test_an_unwritable_cache_folder_leaves_the_cache_alone(cache_switch, tmp_path, capsys):
    blocker = tmp_path / "blocker"
    blocker.write_text("", encoding="utf-8")            # 目录名被一个文件占了，建不出来
    init.configure_runtime(SimpleNamespace(compile_cache=True, compile_cache_dir=str(blocker)))
    assert jax.config.jax_compilation_cache_dir is None
    assert "compile cache is off" in capsys.readouterr().out


def test_a_later_config_does_not_switch_the_cache(cache_switch, tmp_path, capsys):
    """进程级设置：第一次定下来以后，换目录只打诊断，不切换（sol 第 34 轮）。"""
    first = tmp_path / "first"
    init.configure_runtime(SimpleNamespace(compile_cache=True, compile_cache_dir=str(first)))
    capsys.readouterr()
    init.configure_runtime(
        SimpleNamespace(compile_cache=True, compile_cache_dir=str(tmp_path / "second")))
    assert "stays at" in capsys.readouterr().out
    assert jax.config.jax_compilation_cache_dir == str(first)
    assert not (tmp_path / "second").exists()


def test_an_explicit_false_never_turns_the_callers_cache_off(cache_switch, tmp_path, capsys):
    first = tmp_path / "first"
    init.configure_runtime(SimpleNamespace(compile_cache=True, compile_cache_dir=str(first)))
    capsys.readouterr()
    init.configure_runtime(SimpleNamespace(compile_cache=False, out_dir=str(tmp_path / "out")))
    assert jax.config.jax_compilation_cache_dir == str(first)
    assert "stays at" in capsys.readouterr().out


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
    path.write_text(json.dumps({"numerics": {"compile_cache_dir": "bad\x00name"}}),
                    encoding="utf-8")
    with pytest.raises(runtime_config.ConfigError, match="NUL"):
        runtime_config.load_config(str(path))


_CACHE_PROBE = """
import sys
from types import SimpleNamespace
import jax, jax.numpy as jnp
from opencfd_jax.src import init

mode, out_dir, other_dir = sys.argv[1], sys.argv[2], sys.argv[3]
first = jax.jit(lambda x: jnp.sin(x) @ jnp.cos(x).T + x)
second = jax.jit(lambda x: jnp.tanh(x) @ jnp.cos(x).T - x)
if mode == "late":            # 先关着缓存编译一次，再按 JSON 开：之后新编的照样写进去
    jax.block_until_ready(first(jnp.ones((600, 600))))
    init.configure_runtime(SimpleNamespace(compile_cache=True, out_dir=out_dir))
    jax.block_until_ready(second(jnp.ones((600, 600))))
elif mode == "switch":        # 缓存对象已经在目录 A 建好，再要换到 B：切不过去，只打诊断
    init.configure_runtime(SimpleNamespace(compile_cache=True, out_dir=out_dir))
    jax.block_until_ready(first(jnp.ones((600, 600))))
    init.configure_runtime(SimpleNamespace(compile_cache=True, compile_cache_dir=other_dir))
    jax.block_until_ready(second(jnp.ones((600, 600))))
elif mode == "caller-off":    # 调用者用 JAX 的接口显式关过缓存并编译过：保留他的关闭
    jax.config.update("jax_enable_compilation_cache", False)
    jax.block_until_ready(first(jnp.ones((600, 600))))
    init.configure_runtime(SimpleNamespace(compile_cache=True, out_dir=out_dir))
    jax.block_until_ready(second(jnp.ones((600, 600))))
else:                         # on / off：环境变量已经设好，看 JSON 会不会抢
    init.configure_runtime(SimpleNamespace(compile_cache=mode == "on", out_dir=out_dir))
    jax.block_until_ready(first(jnp.ones((600, 600))))
print("dir:", jax.config.jax_compilation_cache_dir)
"""


def _probe(tmp_path, mode, env_dir=None):
    """独立的进程：缓存门槛放开（好让小算例也写缓存），环境变量在 import jax 以前设好。

    ``env_dir`` 为 None 时把外层的缓存环境变量清掉——这些用例测的是"JSON 与环境变量谁说了算"，
    不能受跑测试时（``run_related.py`` 默认开持久化缓存）带进来的环境变量影响。
    """
    env = dict(os.environ, JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
               JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="-1",
               JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    if env_dir is not None:
        env.update(JAX_ENABLE_COMPILATION_CACHE="true",
                   JAX_COMPILATION_CACHE_DIR=str(env_dir))
    else:
        env.pop("JAX_ENABLE_COMPILATION_CACHE", None)
        env.pop("JAX_COMPILATION_CACHE_DIR", None)
    done = subprocess.run(
        [sys.executable, "-c", _CACHE_PROBE, mode, str(tmp_path / "out"),
         str(tmp_path / "other")],
        cwd=str(PROJECT), env=env, capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stdout + done.stderr
    return done.stdout


@pytest.mark.parametrize("mode", ["on", "off"])
def test_environment_variables_set_before_the_start_win(tmp_path, mode):
    """环境变量是进程启动值：JSON 不管写开还是关，条目都落在环境变量给的目录里。"""
    env_dir = tmp_path / "from-env"
    out = _probe(tmp_path, mode, env_dir)
    assert f"dir: {env_dir}" in out
    assert list(env_dir.rglob("*")), "the cache directory stayed empty"
    assert not (tmp_path / "out" / "jax-cache").exists()


def test_enabling_after_a_first_compile_still_catches_new_compilations(tmp_path):
    """先关着缓存编译过一次，再开缓存：之后新编出来的照样写进去。"""
    out = _probe(tmp_path, "late")
    assert "compile-cache:" in out
    assert list((tmp_path / "out" / "jax-cache").rglob("*"))


def test_a_live_cache_is_not_switched_to_another_folder(tmp_path):
    """缓存对象已经在目录 A 建好，再要换到 B：只打诊断，B 里什么都没有。"""
    out = _probe(tmp_path, "switch")
    assert "stays at" in out
    assert list((tmp_path / "out" / "jax-cache").rglob("*"))
    assert not (tmp_path / "other").exists()


def test_a_cache_turned_off_by_the_caller_is_kept_off(tmp_path):
    """调用者用 JAX 的接口显式关过缓存并编译过：JSON 再要开也不覆盖，只打诊断（sol 第 35 轮）。"""
    out = _probe(tmp_path, "caller-off")
    assert "stays off" in out
    assert not (tmp_path / "out" / "jax-cache").exists()
