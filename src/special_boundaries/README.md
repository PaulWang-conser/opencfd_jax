# special_boundaries/ —— specificboundary 脚本目录

`input.json` 顶层键 `"specificboundary"`（或 CLI `--specificboundary`）的值
只填本目录下的**纯 .py 文件名**。脚本由 `init.attach_specificboundary`（内置网格）或
`multiblock.attach_script_boundaries`（CGNS 网格，一块或多块）在 JIT 之前加载，两者是同一段挂载代码；
和 `plate`/`channel` 特殊边界互斥。

## 信任边界（必读）

文件名校验**不提供执行隔离**：脚本经 `exec_module` 以求解器进程权限执行
（顶层代码在入口检查之前就会运行）。本目录中的脚本必须由运行者亲自审查、
部署；目录本身不可由不受信任方写入。symlink 指向目录外会被拒绝。

## 脚本契约（2026-12-03 起，V1.0 计划 Step 3.5；单块和多块是同一份）

```python
from types import SimpleNamespace


def build_special_boundary(case):
    """case 是 {"blocks": {"iblk0": 网格信息, "iblk1": 网格信息, …}, "params": 物性}。

    块按顺序编号；网格信息和库的边界函数拿到的 info 是同一种。
    """
    def bc_apply(q, info):
        """边界回调：q 是本块带鬼胞的守恒量，info 是本块的网格信息。

        返回同形状的守恒量：形状不同报错；dtype 不同时程序转成 q 的 dtype。
        必须可被 JAX 追踪（纯 jnp 操作，无 Python 分支依赖数值）。
        在每个 RK 子步的常规处理之后、右端项之前调用；整步结束后再调用一次。
        """
        return q.at[0, :, :, :4].set(2.0)      # 示例：i- 侧四层鬼胞写密度 2

    return SimpleNamespace(name="demo", bc_apply=bc_apply)   # name 可给可不给
```

- `q` 的形状是 `(5, nk+8, nj+8, ni+8)`，三根空间轴依次是 k、j、i。`info` 有 `ni/nj/nk`、
  `coords`（内置网格没有坐标，是 `None`）、`faces`、`position`（本块在整块里的窗口）、
  `inner`、`ghosts(面)`、`edge(面)`。
- `bc_apply` 必须能以两个位置参数调用：`bc_apply(q, info)`。每个块、每个子步各调用一次。
  旧的单参写法 `bc_apply(q)` 拒绝——拿不到 `info` 就分不清块。
- 返回对象带 `bc_apply`；`name` 可给可不给。`faces` 已经退出契约（面类型、执行器和差分带由
  网格和算例决定），还声明非空的 `faces` 报迁移错。
- 返回形状不对报错，消息里带块名。没有物理面的块不调回调。
- 权限和库的边界函数相同：只保留本块物理面（含块内周期面）的边界点一层和外侧鬼胞里的改动，
  窗口外的改动丢弃。单块和多块一样。

## 校验时机与顺序

- 文件名 / `.py` 后缀 / 目录归属 / 缺入口：`init.load_script`；工厂里的异常、缺 `bc_apply`：
  `init.call_script`；单参的 `bc_apply`、非空的 `faces`：`multiblock.attach_script_boundaries`。
  都在 JIT 之前；和 `plate`/`channel` 的互斥在挂载以前查。
- 时点随网格：内置算例走命令行，在建算例时（`init.prepare`）查；CGNS 网格在启动装配时查——库里是
  `oj.run` 或 `oj.steps` 第一次取步（`oj.load` 只读网格、做校验，不装配），命令行是 `main.run`
  （V1.0 计划 Step 3.5 起）。
- 回调本身在每个 RK 子步执行（`BoundaryExecution.prepare` 的"写边界点 → 填鬼层 → 回调"顺序，
  整步结束后再 `prepare` 一次）。
