"""启动信息和诊断行的样子（jisen 2026-12-04 定）：启动信息一项或一组一行，第一行是计算设备的型号；预热那一步
花的时间是编译耗时；诊断行里的单步时间 ``istep_time`` 以毫秒计，是两条显示行之间平均每步的时间，不再显示
累计的 wall（结束那一行的总 wall 留着）。
"""

import re
import sys
from pathlib import Path

from opencfd_jax.src import config

config.enable_x64()

from opencfd_jax.src import main  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "experiment"):
    sys.path.insert(0, str(path))


def test_the_startup_compile_and_diagnostic_lines(tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    main.run(main.build_parser().parse_args(
        ["--case", "sod", "--scheme", "WENO7", "--vis-order", "CD8", "--dt", "1e-4",
         "--ni", "16", "--nj", "8", "--nk", "4", "--out-dir", str(out), "--end-time", "2e-4",
         "--kstep-show", "1", "--kstep-save", "2"]))
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("=")[0] for line in lines[:7]] == [       # 一项或一组一行
        "device", "case", "scheme", "Re", "metrics", "dt-mode", "config"]
    assert lines[1] == "case=sod grid=16x8x4 (ni/nj/nk)"
    assert lines[2] == "scheme=WENO7 viscous=False vis-order=CD8 precision=float64"
    assert lines[5] == "dt-mode=fixed(0.0001) out-prefix=sod" and lines[6] == "config=cli"
    [compiled] = [line for line in lines if line.startswith("compile-time=")]
    assert re.fullmatch(r"compile-time=\d+\.\d\ds", compiled)
    shown = [line for line in lines if "of ( step" in line]
    assert [re.search(r"of \( step (\d+) \)", line)[1] for line in shown] == ["1", "2"]
    assert all(re.search(r"\), istep_time \d+\.\dms, avg\(rho\*E\) = ", line) for line in shown)
    assert not any("wall " in line for line in shown)
    assert lines[-1].startswith("done: t=0.0002, steps=2, wall=")
