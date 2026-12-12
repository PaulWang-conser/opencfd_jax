"""曲线坐标度量：从节点/中心坐标场预计算雅可比度量，缓存为 npz。

与 OCFD 同款路线（OCFD_Comput_Jacobian3d.cu）：正式计算前算好度量写入
文件，计算时直接读取。公式照搬 comput_Jac3d_kernal（245-292 行）：

    J = xi*yj*zk + yi*zj*xk + zi*xj*yk - zi*yj*xk - yi*xj*zk - xi*zj*yk
    Ajac = 1/J
    Akx = yj*zk - zj*yk,  Aky = zj*xk - xj*zk,  Akz = xj*yk - yj*xk
    Aix = yk*zi - zk*yi,  Aiy = zk*xi - xk*zi,  Aiz = xk*yi - yk*xi
    Asx = yi*zj - zi*yj,  Asy = zi*xj - xi*zj,  Asz = xi*yj - yi*xj

其中 xi = d(x)/dξ，xj = d(x)/dη，xk = d(x)/dζ；计算方向
(i,j,k) 对应 (ξ,η,ζ)，物理坐标是 (x,y,z)。直角单位度量时
Akx=Aiy=Asz=1。偏导用 CD6/CD8
（复用 viscous.cd_along_axis），鬼胞复制最近内点（等价原码 kernel 的
边界复制，此处用 OUTFLOW 填充实现）。

度量键沿用原码：Akx/Aky/Akz 对应计算 i（ξ）方向，Aix/Aiy/Aiz 对应
计算 j（η）方向，Asx/Asy/Asz 对应计算 k（ζ）方向；末尾 x/y/z 是
物理坐标分量。这些键中的 k/i/s 是原码名称，不是这里的 i/j/k 索引。
"""

import numpy as np

import jax.numpy as jnp

from .axes import resolve_dimensions
from .fields import LAP
from .viscous import cd_along_axis

METRIC_KEYS = ("Akx", "Aky", "Akz", "Aix", "Aiy", "Aiz",
               "Asx", "Asy", "Asz", "Ajac")
COORD_KEYS = ("Axx", "Ayy", "Azz")     # 坐标场的三个键，形状 (nk, nj, ni)


# 原码 comput_Jac3d_kernal 会把内区边界值复制进鬼胞；JAX 版不需要——
# 度量场由 cd_along_axis 输出（与坐标场同形、鬼胞随坐标场鬼胞的解析
# 延拓决定），鬼胞度量值不参与内区结果。


class DegenerateMeshError(ValueError):
    """网格退化或折叠：内区的坐标或 J 不是有限数、J 为 0、1/J 在度量的精度下不是有限数、J 在这一块里
    变号，或内区相邻的点重合、单元零体积、单元局部翻转。"""


def _mean_edges(a, axis):
    """每个内区单元沿 ``axis`` 方向的平均棱向量：四个平行棱的差的平均（等于单元两个面心之差）。
    单元的八个顶点都是内区的点（起点 ``LAP..-LAP-2``，终点 ``LAP+1..-LAP-1``），不碰鬼胞。"""
    others = [other for other in range(3) if other != axis]
    total = 0.0
    for first in (0, 1):
        for second in (0, 1):
            low, high = [None, None, None], [None, None, None]
            low[axis], high[axis] = slice(LAP, -LAP - 1), slice(LAP + 1, -LAP)
            for other, offset in zip(others, (first, second)):
                low[other] = high[other] = slice(LAP + offset, -LAP - 1 + offset)
            total = total + (a[tuple(high)] - a[tuple(low)])
    return 0.25 * total


def _local_geometry(whole, reference):
    """单元局部几何的检查（2026-12-12 收紧）：内区相邻的两个点不能重合；每个单元中心处三个方向的
    平均棱向量的混合积不能是 0（零体积），也不能和这一块的方向（``reference``：节点 J 的符号）相反
    （局部翻转）。高阶的节点差分会平滑掉局部的坐标异常，这两样查得出。

    返回 (坏点的掩码或 None, 取原因的函数或 None)。掩码按内区下标 (k, j, i) 标出单元的起点（或重合
    两点里靠前的那个点）。只用"是不是有限数、是不是 0、符号"判断，没有绝对阈值。"""
    x, y, z = whole
    for axis in range(3):
        low, high = [slice(LAP, -LAP)] * 3, [slice(LAP, -LAP)] * 3
        low[axis], high[axis] = slice(LAP, -LAP - 1), slice(LAP + 1, -LAP)
        low, high = tuple(low), tuple(high)
        same = (x[high] == x[low]) & (y[high] == y[low]) & (z[high] == z[low])
        if same.any():
            return same, lambda k, j, i: "two adjacent interior grid points coincide"
    xi, eta, zeta = (tuple(_mean_edges(a, axis) for axis in (2, 1, 0)) for a in whole)
    jac = (xi[0] * (eta[1] * zeta[2] - eta[2] * zeta[1])
           - eta[0] * (xi[1] * zeta[2] - xi[2] * zeta[1])
           + zeta[0] * (xi[1] * eta[2] - xi[2] * eta[1]))
    broken = ~np.isfinite(jac)
    zero = ~broken & (jac == 0)
    flipped = ~broken & (jac != 0) & ((jac > 0) != reference)
    if not (broken | zero | flipped).any():
        return None, None

    def reason(k, j, i):
        if broken[k, j, i]:
            return "the geometry of a cell is not finite"
        if zero[k, j, i]:
            return "a cell has zero volume"
        return "a cell is flipped (its local orientation is opposite to the block's)"

    return broken | zero | flipped, reason


def _check_jacobian(coords, shape, J, where):
    """启动时的网格检查（2026-12-12 起）：内区的坐标和 J 必须是有限数、J 不能为 0、1/J 在度量的精度下
    要有限，一块里 J 不能变号（折叠）。只用"是不是有限数、是不是 0、符号"判断，没有绝对阈值，薄而
    有效的拉伸网格照样通过。节点差分的 J 查不出局部的重合和翻转，再查单元局部几何（:func:`_local_geometry`）。
    有问题时报出第一个坏点。坐标用主机上的输入场（按 ``shape`` 广播），J 取回主机算，不占显卡。"""
    inner = (slice(LAP, -LAP),) * 3
    whole = [np.broadcast_to(np.asarray(coords[key], dtype=np.float64), shape) for key in COORD_KEYS]
    x, y, z = (field[inner] for field in whole)
    jac = np.asarray(J)[inner]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        reciprocal = np.isfinite(1.0 / jac)          # Ajac = 1/J 就是这样存下来的
    finite = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
              & np.isfinite(jac) & (jac != 0) & reciprocal)
    positive = jac > 0
    if finite.all() and (positive.all() or (~positive).all()):
        bad, reason_of = _local_geometry(whole, bool(positive.flat[0]))
        if bad is None:
            return
        k, j, i = (int(value) for value in np.argwhere(bad)[0])
        reason = reason_of(k, j, i)
    else:
        reference = positive.flat[int(np.argmax(finite.flat))] if finite.any() else True
        bad = ~finite | (positive != reference)
        k, j, i = (int(value) for value in np.argwhere(bad)[0])
        if (not (np.isfinite(x[k, j, i]) and np.isfinite(y[k, j, i]) and np.isfinite(z[k, j, i]))
                or not np.isfinite(jac[k, j, i]) or jac[k, j, i] == 0):
            reason = "the coordinates or J are not finite, or J is zero"
        elif not reciprocal[k, j, i]:
            reason = "1/J is not finite in the precision of the metrics"
        else:
            reason = "J changes sign inside the block (folded mesh)"
    raise DegenerateMeshError(
        f"degenerate or folded mesh{(' in ' + where) if where else ''}: the first bad interior "
        f"point is at (k, j, i) = ({k}, {j}, {i}): {reason}; x = {float(x[k, j, i])!r}, "
        f"y = {float(y[k, j, i])!r}, z = {float(z[k, j, i])!r}, J = {float(jac[k, j, i])!r}")


def compute_metrics_from_coords(coords: dict, dxs, order=6,
                                jac_bound=(1, 1, 1),
                                periodic=(True, False, True),
                                side_flags=None, where="", check=True):
    """由坐标场（含鬼胞）计算度量。coords: {"Axx","Ayy","Azz"}，计算轴序 (k,j,i)。

    dxs: 三轴参考步长 (hx, hy, hz)——注意是计算空间步长（均匀网格索引间距），
    不是物理 x 方向步长。返回 METRIC_KEYS 的度量场 dict（含鬼胞）。

    jac_bound: 原码 `JAC_BOUND`（计算 i/j/k 三标志）。为 1 的轴，每侧 LAP 层
    坐标导数覆盖成单侧公式（`OCFD_Dx0_bound/Dy0_bound/Dz0_bound`，
    OCFD_bound_Scheme.cu:232-269 / viscous.band_one_sided）。
    原码缺省 `JAC_BOUND=1 1 1`，槽道 in 文件也是 `1 1 1`；只有全 0 时才
    与旧的"全场中心 CD6"逐位相同。

    periodic: 原码 `IPERIODIC`（计算 i/j/k），按数组轴 (k,j,i) 使用。周期轴的
    坐标鬼胞按**环绕**填（原码 MPI Sendrecv 自收自发），非周期轴边缘复制。
    注意：jac_bound 为 1 时边界带本来就被单侧覆盖，鬼胞填法只影响
    jac_bound=0 的轴，但为了与原码一致仍按 IPERIODIC 填。

    side_flags: 每个计算轴一对 (低侧, 高侧) 的 0/1 标志，给出时优先于
    jac_bound，逐侧决定边界带用不用单侧公式。多块路径用它：切口一侧是 0
    （两侧都是内点，走中心模板），物理面和块内周期面一侧是 1。不给出时行为不变。
    where: 报错时点明是哪一块（块名）；check=False 时不做退化/折叠检查（只给故意造坏场的测试用）。
    """
    # 坐标场可能只在一个轴上有变化（如 y=y(j) 给成 (1,ny+2L,1)），先广播成同形
    shape = np.broadcast_shapes(*(np.shape(v) for v in coords.values()))
    Axx, Ayy, Azz = (jnp.broadcast_to(jnp.asarray(coords[k]), shape)
                     for k in ("Axx", "Ayy", "Azz"))
    # 标量数组轴 (k,j,i)=(0,1,2)；计算方向 (i,j,k) 对应 dxs[0..2]
    # 每项 (array_axis, dxs_index, jac_bound_index)
    combos = ((2, 0, 0), (1, 1, 1), (0, 2, 2))

    def deriv(f, axis, hidx, jbidx):
        """计算一个坐标导数，并按对应方向两侧的标志切换边界带公式。"""
        if side_flags is not None:
            bound = (int(side_flags[jbidx][0]), int(side_flags[jbidx][1]))
        else:
            b = int(jac_bound[jbidx]) if jac_bound else 0
            bound = (b, b)
        return cd_along_axis(f, axis, dxs[hidx], order, bound=bound)

    xi, xj, xk = (deriv(Axx, *c) for c in combos)
    yi, yj, yk = (deriv(Ayy, *c) for c in combos)
    zi, zj, zk = (deriv(Azz, *c) for c in combos)
    del Axx, Ayy, Azz               # 广播出的坐标场只有导数这一个读者，放掉

    # 算一个、取回一个、放掉一个（Step 8 第二阶段 C）：九个导数互相都要用，先都算出来；
    # 十个度量照现在的式子逐个算，算完立刻 _edge_ghosts、np.array 取回主机、放掉显卡上的
    # 引用，再算下一个——显卡上任何时刻只有一份度量的中间量活着，装配的瞬时峰值不再随
    # 十个度量和它们的中间量一起涨。运算和顺序都不动：每个度量用的还是同一批导数、同一
    # 个式子（各是一次乘、一次减），取回主机是精确拷贝，逐位不变。J 要九个导数都在，放
    # 最后算；Ajac 跟着。
    cofactors = (
        ("Akx", lambda: yj * zk - zj * yk),
        ("Aky", lambda: zj * xk - xj * zk),
        ("Akz", lambda: xj * yk - yj * xk),
        ("Aix", lambda: yk * zi - zk * yi),
        ("Aiy", lambda: zk * xi - xk * zi),
        ("Aiz", lambda: xk * yi - yk * xi),
        ("Asx", lambda: yi * zj - zi * yj),
        ("Asy", lambda: zi * xj - xi * zj),
        ("Asz", lambda: xi * yj - yi * xj),
    )
    host = {key: np.array(_edge_ghosts(formula())) for key, formula in cofactors}
    J = (xi * yj * zk + yi * zj * xk + zi * xj * yk
         - zi * yj * xk - yi * xj * zk - xi * zj * yk)
    if check:
        _check_jacobian(coords, shape, J, where)
    host["Ajac"] = np.array(_edge_ghosts(1.0 / J))
    return {key: host[key] for key in ("Ajac", "Akx", "Aky", "Akz",
                                       "Aix", "Aiy", "Aiz", "Asx", "Asy", "Asz")}


def _edge_ghosts(a, lap=None):
    """把含鬼胞的度量场在鬼胞区复制最近内点。

    原码的度量只在**内区**算（`calcul_Jac3d` 的 job 覆盖内区），鬼胞度量
    从不被读（`put_du_p_kernel`/`YF_Pe_XF` 的 job 也只覆盖内区）。JAX 这边
    整个数组一起乘 `Ajac`，若鬼胞留 `inf`/`nan`，`0*inf` 会把鬼胞 du 污染成
    nan，再借 BC/填充渗回内区。因此这里的鬼胞复制是**纯粹的安全措施**，
    不改变任何内区数值。
    """
    lap = LAP if lap is None else lap
    for ax in range(3):
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        n = a.shape[ax]
        lo[ax] = slice(0, lap)
        hi[ax] = slice(n - lap, n)
        src_lo = jnp.expand_dims(jnp.take(a, lap, axis=ax), ax)
        src_hi = jnp.expand_dims(jnp.take(a, n - lap - 1, axis=ax), ax)
        a = a.at[tuple(lo)].set(src_lo)
        a = a.at[tuple(hi)].set(src_hi)
    return a


def pad_coords(arr, periodic=(True, False, True), lengths=None):
    """按 IPERIODIC 给坐标场补 LAP 层鬼胞（与 `pad_to_lap` 的边缘复制不同）。

    periodic 按计算方向 (i, j, k) 给出，数组轴是 (k, j, i)；周期轴取**对侧内区**
    （原码 `exchange_boundary_x/y/z_packed_dev` 单块自收自发等价于环绕），
    非周期轴做**奇镜像外推**（OCFD 准例补丁 P1 同式）：从壁向外第 r 层
    ghost = 2·p0 − p_r（p0 为首个物理点，r=1..LAP）。

    2026-11-23 修正：非周期轴曾用边缘复制——鬼胞坐标恒定使近壁 ∂y/∂j=0、
    度量在壁面带崩坏（黄金标准 sin(y) 检验：内区精确 1.0000、近壁带比值
    偏至 15.7；handoff 第五轮已记录"Ajac(wall) 差 2 倍"）。线性外推与
    OCFD 准例补丁 P1 的 fill_ghost_edge_coord 同式，对线性/缓变坐标精确。

    lengths: 每个计算轴 (i, j, k) 给一个轴长，非周期轴按它选规则：不短于
    2·LAP 用奇镜像，否则边缘复制。缺省用数组自己的轴长。多块路径把等价单块
    的轴长传进来，物理面旁的坐标鬼层就与单块相同。
    """
    out = arr
    for index, (axis, per) in enumerate(zip((2, 1, 0), periodic)):
        n = out.shape[axis]
        if per and LAP >= n:
            raise ValueError(f"periodic axis {axis} has length {n} < LAP={LAP}, cannot wrap around "
                             f"to fill ghost cells")
        if per:
            lo = np.take(out, np.arange(n - LAP, n), axis=axis)
            hi = np.take(out, np.arange(0, LAP), axis=axis)
        elif (n if lengths is None else lengths[index]) < 2 * LAP:
            # 短轴（退化坐标维度）：无足够内点做外推，回退边缘复制
            lo = np.take(out, np.zeros(LAP, dtype=int), axis=axis)
            hi = np.take(out, np.full(LAP, n - 1), axis=axis)
        else:
            # 奇镜像外推（OCFD 准例补丁 P1 同式）：ghost[i] = 2·p0 − p_in[i+1]
            # （i=0 最外→用第 LAP 个内点；i=LAP−1 最内→用次内点）。
            # 均匀网格给出真·等差延拓 [p0−LAP·h … p0−h]。
            head = np.take(out, np.arange(0, LAP + 1), axis=axis)
            tail = np.take(out, np.arange(n - LAP - 1, n), axis=axis)
            lo = 2.0 * np.take(head, [0], axis=axis) - np.flip(
                np.take(head, np.arange(1, LAP + 1), axis=axis), axis=axis)
            hi = 2.0 * np.take(tail, [LAP], axis=axis) - np.flip(
                np.take(tail, np.arange(0, LAP), axis=axis), axis=axis)
        out = np.concatenate([lo, out, hi], axis=axis)
    return out


def make_metrics_cartesian(grid, dxs=(1.0, 1.0, 1.0)):
    """均匀笛卡尔度量：Ajac=1、Akx=Aiy=Asz=1、其余 0（与原码初始化一致）。"""
    shape = (grid.nk + 2 * LAP, grid.nj + 2 * LAP, grid.ni + 2 * LAP)
    one = np.ones(shape)
    zero = np.zeros(shape)
    return {
        "Akx": one.copy(), "Aky": zero.copy(), "Akz": zero.copy(),
        "Aix": zero.copy(), "Aiy": one.copy(), "Aiz": zero.copy(),
        "Asx": zero.copy(), "Asy": zero.copy(), "Asz": one.copy(),
        "Ajac": one.copy(),
    }


def read_ocfd_mesh(path, ni, nj, nk):
    """读原码的 `OCFD3d-Mesh.dat`（X/Y/Z 三个坐标场，内区 (nk, nj, ni)）。

    尺寸参数只接受规范 ``ni/nj/nk``。格式（由 channel_case_iiA/gen_case.py 写、
    原码 OCFD_Comput_Jacobian3d.cu:126-130 + read_3d1 读，两边一致）：
      - 无文件头；三个场依次是 X、Y、Z；
      - 每个场按 k 面一条记录：`int32 长度标记 + ni*nj 个 float64 + int32 长度标记`
        （长度标记 = ni*nj*8 字节），数组内 i 最快、j 次之（C 序）；
      - 长度标记只用作完整性校验（原码的 offset 步长
        `(2*sizeof(int) + NX*NY*sizeof(REAL)) * NZ` 就来自它）。

    尺寸由 in 文件的 GRID_3D 给出（原码也是从 in 文件读，网格文件里没有维数）。
    返回 {"Axx": x, "Ayy": y, "Azz": z}，均为 (nk, nj, ni)，**不含鬼胞**。
    """
    ni, nj, nk = resolve_dimensions(ni, nj, nk)
    n = ni * nj
    payload = 8 * n
    rec = 8 + payload
    nbytes = 3 * nk * rec
    import os
    size = os.path.getsize(path)
    if size != nbytes:
        raise ValueError(
            f"{path} size {size} does not match ni,nj,nk=({ni},{nj},{nk}), which imply {nbytes} "
            f"bytes"
            f" ({rec} bytes per face = 2 x int32 + {n} x float64) - GRID_3D in the .in file and "
            f"the mesh file are not from the same set, or Mesh.dat in this directory is an empty "
            f"file (0 bytes)")
    buf = np.fromfile(path, dtype=np.uint8)
    out = {}
    for f, key in enumerate(("Axx", "Ayy", "Azz")):
        blk = buf[f * nk * rec:(f + 1) * nk * rec].reshape(nk, rec)
        head = blk[:, :4].copy().view("<i4").ravel()
        tail = blk[:, 4 + payload:].copy().view("<i4").ravel()
        if not np.all(head == payload) or not np.all(tail == payload):
            raise ValueError(f"{path} record marker is not {payload}, not the original code mesh "
                             f"format")
        arr = blk[:, 4:4 + payload].copy().view("<f8").reshape(nk, nj, ni)
        out[key] = arr
    return out


def pad_to_lap(arr):
    """把内区 (nk, nj, ni) 场按 LAP 鬼胞扩展，鬼胞复制最近内点（原码做法）。"""
    return np.pad(arr, ((LAP, LAP), (LAP, LAP), (LAP, LAP)), mode="edge")


def read_ocfd_field(path, ni, nj, nk, nvars=5):
    """读原码的场文件（`opencfd.dat` / `OCFD00056000.dat`），返回内区数组列表。

    尺寸参数只接受规范 ``ni/nj/nk``。格式（OCFD_IO.c read_file + gen_case.py write）：
      - 文件头 20 字节：`int32(12) + int32(Istep) + float64(tt) + int32(12)`；
      - 之后 nvars 个场依次排列，每个场按 k 面一条记录
        `int32 长度标记 + ni*nj float64 + int32 长度标记`；
      - 场顺序 **rho, U, V, W, T**（原始变量）。
    """
    import os
    ni, nj, nk = resolve_dimensions(ni, nj, nk)
    payload = 8 * ni * nj
    rec = 8 + payload
    size = os.path.getsize(path)
    nbytes = 20 + nvars * nk * rec
    if size != nbytes:
        raise ValueError(
            f"{path} size {size} does not match ni,nj,nk=({ni},{nj},{nk}) with {nvars} fields,"
            f" which imply {nbytes} bytes ({rec} bytes per face + 20-byte file header)")
    buf = np.fromfile(path, dtype=np.uint8)
    head = buf[:20].copy().view("<i4")
    if head[0] != 12 or head[-1] != 12:
        raise ValueError(f"{path} file header marker is not 12/12 (not an original code field "
                         f"file)")
    out = []
    for f in range(nvars):
        blk = buf[20 + f * nk * rec:20 + (f + 1) * nk * rec].reshape(nk, rec)
        marks = blk[:, :4].copy().view("<i4").ravel()
        if not np.all(marks == payload):
            raise ValueError(f"{path} record marker of field {f} is not {payload}")
        out.append(blk[:, 4:4 + payload].copy().view("<f8").reshape(nk, nj, ni))
    return out




def make_or_load_metrics(cache_path, grid, coords_fn=None, dxs=(1.0, 1.0, 1.0),
                         order=6, cartesian=True, jac_bound=(1, 1, 1),
                         periodic=(True, False, True)):
    """度量获取入口：有缓存读缓存，没有则计算并存。

    cartesian=True（默认）直接返回常数度量，不落盘；曲线网格传
    coords_fn() 返回 {"Axx","Ayy","Azz"} 坐标场（含鬼胞）。
    缓存元信息带 jac_bound/periodic，与当前请求不符视为缓存失效。
    """
    if cache_path is not None:
        try:
            from . import io
            fields, meta = io.load_npz(cache_path)
            # 校验缓存与当前 grid 匹配（shape/LAP 不符视为缓存缺失，重算覆写）
            if meta is not None and (meta.get("shape") != list(grid.shape)
                                     or meta.get("LAP") != LAP
                                     or meta.get("jac_bound") != list(jac_bound)):
                fields = None
            if fields is not None:
                return fields
        except (FileNotFoundError, EOFError, ValueError):
            pass   # npz 损坏类异常视为缓存缺失；其余异常让它抛
    if cartesian:
        metrics = make_metrics_cartesian(grid)
    else:
        assert coords_fn is not None, "curvilinear mesh requires coords_fn"
        metrics = compute_metrics_from_coords(coords_fn(), dxs, order,
                                              jac_bound=jac_bound,
                                              periodic=periodic)
    if cache_path is not None:
        from . import io
        io.save_npz(cache_path, metrics,
                    meta={"shape": list(grid.shape), "LAP": LAP,
                          "dxs": list(dxs), "order": order,
                          "jac_bound": list(jac_bound)})
    return metrics
