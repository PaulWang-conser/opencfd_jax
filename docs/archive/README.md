# 归档

这里是不再维护、但留着有记录价值的文档。读的时候记住两点：内容是写的时候的状态，文中说的"现在"
不是现在；文里的相对路径多半按原来的位置写（仓库根、`experiment/` 或 `docs/plans/`）。

在用的文档不在这里：路线图 `11-16 我建议先对齐的.md`（仓库根），开发文档 `src/README.md`，用户手册
`docs/程序架构与使用.html`，还在进行的四份计划在 `docs/plans/`，下一阶段（先验证、再优化）的计划是
`docs/plans/2026-12-01-001-verify-then-optimize-plan.md`，边界带的核对笔记
`docs/boundary_scheme_notes.md`。归档的算例在 `examples/ETDNS/`。

## 仓库根的早期文档（2026-12-01 归档）

2026 年 11 月中旬的决策稿、排期表和诊断记录。内容已经被路线图和后来各步的计划取代。

| 文件 | 写的是什么 | 被什么取代 |
|---|---|---|
| `OpenCFD2Jax方案分析.md` | 11-14：为什么选 JAX、混合方案、FP32/64、四层验证、环境搭建 | 路线图；环境搭建见 `src/README.md` 1.2 |
| `下一步计划_2026-11-16.md` | 11-16：阶段 0–11 的排期、"当前基线"、八个坑 | 路线图第六节 |
| `多块网格GPU.md` | 11-16：多块和多 GPU 的分析稿 | `docs/plans/2026-11-23-001-feat-step6-multiblock-serial-plan.md`；多 GPU 不做了 |
| `平板同状态对拍定位_2026-11-15.md` | 11-15：平板同状态对拍的差异定位 | 第 4.9 步 11-22 收口 |
| `边界与体积力核对_caseAii_2026-11-16.md` | 11-16：channel 算例的边界、体积力做功、通流时间核对 | channel 不再是命令行算例 |

## plans/：已经验收的步骤（2026-12-01 归档）

每份是一次性方案：需求、验收口径、实施记录。步骤验收完就不再维护，后面被推翻的要求以路线图和
`docs/plans/` 里还在进行的计划为准。

| 文件 | 步 |
|---|---|
| `2026-11-17-step1-mesh-boundary-requirements.md` | 第 1 步 单块网格与边界描述 |
| `2026-11-17-step2-boundary-requirements.md` | 第 2 步 边界迁移 |
| `2026-11-17-step3-input-requirements.md` | 第 3 步 input.json |
| `2026-11-17-step3-5-index-requirements.md` | 第 3.5 步 i/j/k 命名 |
| `2026-11-17-001-refactor-run-entry-init-plan.md` | 第 3.6 步 入口整理 |
| `2026-11-18-001-feat-cgns-single-block-read-plan.md` | 第 4 步 CGNS 单块读取 |
| `2026-11-18-002-feat-step4n-boundary-execution-plan.md` | 第 4.n 步 边界执行扩展 |
| `2026-11-19-001-step49-cgns-plate-plan.md` | 第 4.9 步 CGNS 平板与原码对拍 |
| `2026-11-25-001-feat-step7-multiblock-viscous-plan.md` | 第 7 步 多块粘性 |
| `2026-11-25-002-feat-step8-checkpoint-restart-plan.md` | 第 8 步 检查点与续算 |

这些文档里提到的 `test_step49_frozen.py`、`step7_inviscid_samples.npz`、`step49_eps_scaled_20261122/`
下的冻结文件已于 2026-12-01 删除（它们是改前 JAX 自己的快照，WENO7 负通量改用 M 宏后对不上是
预期的，见 `docs/boundary_scheme_notes.md` 末尾）。

## experiment/：实验目录里的历史记录（2026-12-01 归档）

| 文件 | 写的是什么 |
|---|---|
| `第1步前_回归护栏交接.md` | 第 1 步之前的任务书，已完成 |
| `step49_progress_2026-11-19.md` | 第 4.9 步对拍进度，含 11-22、11-23 两篇追记，是 4.9 的收口记录 |
| `step49_待闭合事项_2026-11-19.md` | 第 4.9 步源码核查与交接，顶部"现状"表逐节给了去向，另记了中间数据挪到哪里 |

文中的相对路径按 `experiment/` 写。第 4.9 步没人再读的中间数据挪到了工作区的
`archive/opencfd_jax_experiment_step49_2026-12-01/`（仓库外）。
## 路线图的过程记录（2026-12-01 归档）

`11-16路线图的过程记录.md`：从路线图 `11-16 我建议先对齐的.md` 原样挪出来的四段过程记录，路线图里各留了一段结论和指针。
一是第 4.9 步 2026-11-18、11-19 的进度和 4.9.1～4.9.13；二是 2026-11-23 的 Step 5 落地记录、无反射出口的调查和实验、
延期项的归档决定；三是补尾巴 2026-11-26～27 的清点和进度；四是 2026-11-16 写的模块迁移关系和第一阶段范围，
已被后面的决定覆盖。

