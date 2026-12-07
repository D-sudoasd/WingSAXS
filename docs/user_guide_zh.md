# 操作、输入输出、UI 与批处理指南

本指南对应 WingSAXS 0.7.0，面向当前 checkout 的 CLI、项目 TOML 和 Qt UI。先准备已知实验几何和 mask，再开始精修；PONI、mask、q 单位和输出目录都应随结果保存。科学量、符号、`full2d` 边界和不确定度解释见[科学量、符号、单位与可解释性边界](scientific_basis_zh.md)，模块关系见[软件架构与数据流](architecture_zh.md)。

## 1. 安装与启动

在项目根目录执行：

```powershell
py -3.13 -m venv .venv-project
.\.venv-project\Scripts\python.exe -m pip install -c constraints\validation-py311-313.txt -e ".[all]"
```

项目环境固定使用仓库根目录的 `.venv-project`，与 `启动_WingSAXS.cmd` 的首选环境及下方 CLI 示例一致。安装后的 `bsaxs` 与 `python -m butterfly_saxs` 是同一 CLI；Windows 下可直接使用 `.\.venv-project\Scripts\bsaxs.exe`，或由启动器打开 GUI。

无子命令时 `bsaxs` 打印 JSON 命令清单（与 `bsaxs describe` 相同）：命令、退出码 `0/1/2`、推荐工作流与不可违反的科学边界。`bsaxs doctor --json` 与 `bsaxs-doctor --json` 等价。失败时 stdout 仍是 JSON 错误信封（`lamellarsaxs2d.cli_error.v1`），stderr 保留人类可读的 `错误：` 行。Agent 操作说明见仓库根目录 [AGENTS.md](../AGENTS.md)。

### 常用单帧命令

PONI 是物理 q 坐标的校准输入，CBF、EDF、TIF/TIFF 的最小示例：

```powershell
.\.venv-project\Scripts\python.exe -m butterfly_saxs inspect data\frame_0001.cbf --poni geometry\detector.poni
.\.venv-project\Scripts\python.exe -m butterfly_saxs analyze data\frame_0001.cbf --poni geometry\detector.poni -o results\frame_0001

.\.venv-project\Scripts\python.exe -m butterfly_saxs analyze data\frame_0001.edf --poni geometry\detector.poni -o results\edf_0001
.\.venv-project\Scripts\python.exe -m butterfly_saxs analyze data\frame_0001.tif --poni geometry\detector.poni -o results\tif_0001
```

`inspect` 只检查输入、q 范围和基础观测量；`analyze` 执行观测量、脊线和镜像双椭圆拟合。需要像素级经验模型时加 `--full2d`：

```powershell
.\.venv-project\Scripts\python.exe -m butterfly_saxs analyze data\frame_0001.cbf --poni geometry\detector.poni --full2d -o results\frame_0001
```

不想写文件时可以省略 `-o`，结果 JSON 摘要打印到终端。`-o` 指向目录时写 `<输入stem>.json` 和 `<输入stem>.npz`；也可直接指定 `.json`、`.npz` 或 `.csv`。已有输出不会自动覆盖，确认覆盖时显式加 `--force`。

### 真实数据包预检

在任何 ridge、ellipse 或 `full2d` 拟合前，先只读运行：

```powershell
.\.venv-project\Scripts\bsaxs.exe preflight data_local\real_validation\sample_package `
  --manifest manifest.csv `
  --poni geometry\detector.poni `
  --mask masks\detector_mask.npy `
  -o results\validation\preflight
```

输入是数据包、可选 context、manifest、PONI 和 mask；输出目录包含 `preflight.json`、`arrays.npz` 和 `run_report.md`。其中 `arrays.npz` 保存单位限定的 q-map，以及 finite、detector、external mask、q-window、ROI、weight、fit 和 sampled 共 8 类 analysis-domain 掩膜。成功标准是没有未解释的 `red` 检查项；`yellow` 表示只读预检完成，但必须阅读原因，例如 provisional 时间、`partial` 不确定度或未烧入强度的 solid-angle/polarization。该命令不运行拟合，也不改写图像或 mask。已有输出默认拒绝覆盖，只有确认后才用 `--force`。

退出码约定：`0` 为全部检查绿色通过；`1` 为预检完成但存在 `yellow/WARN`、质量失败或部分失败且证据已保留；`2` 为输入、配置、selector、单位、mask、PONI 或覆盖错误。

### 无 PONI 的边界

没有 PONI 时 pipeline 可以生成以图像中心为基准的确定性像素坐标，q 单位为 `pixel-q` 并带 `uncalibrated_pixel_q`。这适合算法烟测或同条件相对比较，不是物理 `nm^-1`。只有在用户掌握可靠标定并显式配置 `q_scale`/`q_unit` 时，才可把该坐标声明为物理 q；不要因为字段名叫 `q` 就自动换算纳米周期。`pixel-q` 与 `nm^-1`、论文 Table 3 的 pixel 半轴的区别见科学文档。

对于 `ridge_method = "azimuthal_peak"`，ridge 点表示每个 q annulus 内的观测方位最大值，`q_star` 是该 annulus 的代表 q，不是沿某个方位的径向峰位置。因此该模式的 `Ln/L_N/L_z` 不会由 annulus q 伪造；椭圆结果会明确标记直接支持范围、分支覆盖、bound、condition、`short_arc` 和 `major_axis_extrapolated`。四个 lobe 的独立窄方位径向 profile 与 `lobe_radial_profiles`/`lobe_radial_peaks` 仍可提供真正的 radial `q_star`、radial FWHM、面积和 SNR；只有这些径向观测量满足 q 单位和原点假设时，才会派生周期字段。

### 蝴蝶翼的 very-flat 先验与象限配对

当翼部只覆盖一段很短的弧线时，建议从 `very_flat_ellipse` 开始。它默认把 `b/a` 限制在 `0.005–0.35`，这些数值是可编辑先验，不是软件替用户测得的精度；项目、CLI 或 UI 中已经明确给出的 `a/b`、ratio、center、angle 边界会原样保留。`flat_ellipse` 是兼容名称，适合仍希望使用普通扁椭圆入口的项目。

双椭圆的分支在拟合中心和 reference axis 定义的 `(q-center)` 坐标中配对：QI 与 QIII 属于同一对，QII 与 QIV 属于另一对；同一对共享 `a`、`b` 和 center，两个镜像倾角为 `reference ± theta`。软件只使用实际观测到的 ridge 点，绝不会用镜像点补齐缺失象限。对侧缺失、单分支、短弧、边界命中和 major-axis extrapolation 会分别进入 ridge/ellipse 的 `valid`、`reason`、`coverage`、`flags` 和 quality 诊断；GUI 中观测 ridge 与模型双椭圆也使用独立颜色，不能把模型线当作新增观测。

这一经验配对逻辑与 Wang、Murthy、Grubb 对聚合物蝴蝶图样的 double-elliptical 讨论一致（[Polymer 48 (2007) 3393–3399](https://doi.org/10.1016/j.polymer.2007.04.026)）；它支持 q 空间表观测量的组织，不单独证明三维层片结构或变形机制。

## 2. 输入格式与选择器

核心 I/O 支持：

| 格式 | 读取器/注意事项 |
|---|---|
| `.cbf`, `.edf` | 通过 FabIO 读取；多帧时使用零基 `--frame`。 |
| `.tif`, `.tiff` | 通过 tifffile 读取。单序列文件默认选择该序列；多序列文件须用 `--dataset series:<零基序列号>` 选择。`--frame` 选择所选序列内的零基帧。多序列文件省略 `--dataset` 时，错误信息会列出可选序列及其形状、轴标记。 |
| `.npy` | 数组必须能选出严格二维图像；多帧数组显式给 `--frame`。 |
| `.npz` | 使用 `--dataset KEY` 选择键；文件含多个候选二维数组时必须明确选择。含 `data` 及 `qx/qy/q` 的 fixture 也可由 pipeline 读取其 qmap。 |
| `.h5`, `.hdf5`, `.hdf` | 通过 h5py 读取；多个数据集或路径不明确时显式给 `--dataset`。 |
| `.csv`, `.txt` | 读取二维数值表（UTF-8，含 BOM）；不适合作为带实验元数据的通用容器。 |

所有选中的图像必须严格二维且与 qmap/mask 形状一致。读取阶段不做隐式归一化；若需暗场、曝光或监视器校正，应在项目外明确完成并记录。

命令行选择器：

```powershell
.\.venv-project\Scripts\python.exe -m butterfly_saxs analyze data\scan.h5 --dataset "/entry/data" --frame 3 --poni geometry\detector.poni -o results\scan3
.\.venv-project\Scripts\python.exe -m butterfly_saxs inspect data\stack.tif --frame 0 --poni geometry\detector.poni
.\.venv-project\Scripts\python.exe -m butterfly_saxs inspect data\multi_series.tif --dataset series:1 --poni geometry\detector.poni
# 当 series:1 是多帧序列时，选取其中零基索引为 2 的帧。
.\.venv-project\Scripts\python.exe -m butterfly_saxs analyze data\multi_series_stack.tif --dataset series:1 --frame 2 --poni geometry\detector.poni -o results\series1_frame2
```

TIFF `series:<index>` 中的 `<index>` 从 0 开始；例如 `series:1` 选第二个图像序列。`--frame` 随后在该序列内部选择帧。如果文件只有一个序列，可省略 `--dataset`；多序列文件会在选择器错误中提供 `series:0`、`series:1` 等可用选项。

掩膜参数的极性不同：`--valid-mask` 中 `True` 是有效像素；`--mask` 中 `True` 是无效像素。两者都是布尔数组或路径，必须与所选二维图像同形状。

图像的 `--frame/--dataset` 与掩膜的 `--mask-frame/--mask-dataset` 完全独立。NPY mask 不会继承 HDF5 图像的 dataset；多帧或多 dataset mask 必须显式给出自身 selector，否则快速失败。

## 3. 项目 TOML

项目配置把输入、PONI、分析开关和输出目录集中保存。相对路径按 TOML 文件所在目录解析。下面是一个可改写的最小骨架；其中 `rois` 是排除区，坐标是像素，`q_sector` 需要已生成 qmap：

```toml
[project]
q_unit = "1/nm"
full2d = false

[inputs]
files = ["data/frame_*.cbf"]
poni = "geometry/detector.poni"

[output]
directory = "results"

[analysis]
q_window = [0.02, 0.20]
ridge_method = "butterfly_curvature"
ridge_snr_threshold = 2.0
ridge_min_peak_fraction = 0.0
ridge_min_coverage = 0.0
n_angles = 72
n_angular_bins = 360
n_radial_bins = 256
mask = "masks/detector_mask.npy"
batch_mode = "warm_start"
manifest = "sequence.csv"
checkpoint = "results/checkpoint.json"
resume = false
# 默认省略 max_pixels，使用全部有效像素。仅在交互试算或超大图像需要限时响应时，
# 才显式设置 max_pixels；此时 sampled_n/sample_rmse 会与全图 ndata/rmse 分开报告。
# max_pixels = 50000
robust_loss = "soft_l1"
# 自动生成初值时，软件只估计幅度/背景的起始数值尺度，不改变输入强度；
# 显式参数和 warm start 默认保持原值。需要强制重估时再设置为 true。
# auto_scale_initial = true

# 蝴蝶翼常只在部分方位有直接支持时，建议显式使用受约束的测量椭圆。
# 这些约束实际传入 ridge 椭圆拟合，与 full2d 强度参数表分开。
# [analysis.ellipse]
# preset = "flat_ellipse"
# axis_ratio_min = 0.005
# axis_ratio_max = 0.35
# a_min = 0.2
# a_max = 4.0
# fixed_a = false
# fixed_axis_ratio = false
# fixed_center = true
# center_qx = 0.0
# center_qy = 0.0
# theta_min_deg = 0.0
# theta_max_deg = 90.0
# residual = "geometric"
# multistart = 7

[[analysis.rois]]
type = "rectangle"
x0 = 0
x1 = 80
y0 = 0
y1 = 80

[[analysis.rois]]
type = "ellipse"
cx = 512
cy = 512
rx = 35
ry = 35
angle_deg = 0

# 有校准 qmap 时才使用 q-sector；它仍是排除区（True=无效）。
[[analysis.rois]]
type = "q_sector"
q_min = 0.02
q_max = 0.06
chi_min_deg = 170
chi_max_deg = -170
```

以 TOML 运行单帧/项目：

```powershell
.\.venv-project\Scripts\python.exe -m butterfly_saxs inspect -c project.toml
.\.venv-project\Scripts\python.exe -m butterfly_saxs project project.toml
.\.venv-project\Scripts\python.exe -m butterfly_saxs project project.toml --force
```

`project` 会按 manifest（若配置）或 `inputs.files` 的自然顺序逐帧分析，并将单帧 JSON/NPZ 写入 `output.directory`。单帧读取、拟合或质量门失败不会中止其余帧；stdout 会报告 `n_success`/`n_failed`，任一帧失败时进程退出码为 `1`，项目配置或命令错误为 `2`。`--force` 只应在确认目标输出可覆盖时使用。若要获取批处理的统一 CSV/JSONL/NPZ 汇总，使用下一节的 `batch` 命令。

## 4. beamstop、streak 与 overlap mask

建议先做一张可复用外部 mask，再将实验性排除区写入 TOML：

- beamstop：中心圆/椭圆区域；
- equatorial streak：沿 streak 的狭长矩形或旋转椭圆；
- branch overlap/中心散射：只排除受污染的 q/chi 扇区，不要以镜像点填回；
- 热像素、饱和像素和 detector gap：外部 `mask`；
- 仅在有物理 qmap 时使用 `q_sector`，否则 q-sector 的数值没有物理依据。

当前公共 mask/ROI 约定是 `True=排除`，多个排除区 OR 合并；输入 `valid_mask` 在 I/O 边界转换为 `True=保留`。UI 的 ROI 编辑器只提供像素 `Rectangle` 和 `Ellipse`；q-sector 使用 TOML 的 `analysis.rois` 或 Python API。每次分析应在 JSON/provenance 中保留 mask 路径、ROI 参数和 q 单位。

## 5. Qt UI：载入、预览与精修

启动：

```powershell
.\.venv-project\Scripts\python.exe -m butterfly_saxs gui
.\.venv-project\Scripts\python.exe -m butterfly_saxs gui data\frame_0001.cbf --poni geometry\detector.poni
```

首次启动默认显示中文。顶栏 `语言 / Language` 菜单可选择 `中文` 或 `English`，切换后窗口、按钮、页签、提示、状态栏、表头、测量图标签和 Fit session 会立即更新，无需重启。选择通过应用级 `QSettings` 的 `ui/language` 键全局记忆，不进入 schema 2 项目 JSON。参数键、q 单位、flags、`manual_status=unreviewed/accepted/rejected`、文件路径和 evidence provenance 始终保持机器可读原值，仅显示文字变化。

中文界面的操作、说明和页签使用中文；参数键、模型名称、单位及原始 `method`、`flags` 和结果字段保持原值。悬停提示解释专业量的实际含义和操作结果。语言切换只改变显示，不改变数据或参数。

工作区顶栏始终显示当前输入、图像尺寸和 q 单位。`Ctrl+O` 打开图像，`Ctrl+Shift+O` 打开项目，`Ctrl+S` 保存项目。小窗口会自动收起蝴蝶页的帧与测量点列表，点击“帧与测量点”可随时展开。测量页的四瓣、轨迹、椭圆和径向峰表分别放在页签中，每张表可使用完整宽度。批处理和演化页隐藏与其无关的强度参数栏；批处理设置可滚动，帧表始终保留可见空间。

局部测量、方位角峰分析和低 q 区域分析共用当前输入与有效像素。后两页点击分析后在后台计算，运行期间显示进度，修改输入或设置会使正在返回的旧结果失效。设置区和反馈区可滚动，小窗口也能查看完整图表。尚无数据、尚未拟合和拟合失败各自显示对应说明，不用空白图像表示结果。

界面中的参数、分析设置、ROI、审核、批处理、演化选项、按钮、菜单和工具栏动作均提供中英文悬停说明。把鼠标停在输入框、表单标签、参数表表头或单元格上，可查看其作用、单位或特殊取值；下拉菜单中的每个选项也有独立说明。内置经验模型参数会同时提示科学解释边界，例如 `theta_deg` 是表观 q 空间椭圆轴倾角，不能直接作为唯一结构角或材料机理证明；`Stderr` 是可用时的局部拟合标准误，不等于完整实验不确定度。外部引擎注入的未知参数只会明确显示“由当前模型定义”和已声明单位，不会按名称猜测材料学含义。切换语言只重绘这些说明，不改变参数、选中项、任务状态或项目 JSON。

UI 文件选择器直接列出 CBF、EDF、TIF、TIFF；核心 I/O 还支持 NPY/NPZ/HDF5/CSV/TXT，后者可通过 CLI/API 或注入服务使用。典型顺序：

1. `Project → Open image…` 载入图像；多帧/数据集在项目或服务参数中指定 `frame`/`dataset`。
2. `Project → Select PONI…` 载入几何；`Project → Select external mask…` 载入外部无效像素 mask。
3. 在右侧参数表编辑 `Value`、`Min`、`Max`、`Vary`、`Expr`、`Unit`。角度的公共 UI 字段使用 degree 标注；内部求解器可用弧度，但不要把 degree 与 radian 混填。
4. 在 `Exclusion ROI (pixel)` 选择 `Rectangle` 或 `Ellipse`，填写边界/中心与半径，点击 `Apply`；`Clear` 清除 UI 排除区。
5. `Preview` 根据当前参数显示 observed/model/residual/overlay；Overlay 中青色虚线双椭圆来自右侧当前模型参数，橙色实线椭圆来自观测 ridge 的独立拟合，两者不得混作同一证据。`Optimize` 在后台精修可变参数；`Auto Preview` 控制参数改变后的自动预览。状态栏显示 RMSE、ndata、flags、coverage。
   右侧 `Measured ellipse constraints` 中的 `Flat ellipse` / `Very flat ellipse` preset 会把 axis-ratio、a/b、angle、center、residual 和 multistart 约束真正传给观测 ridge 椭圆拟合；其中 Very flat 默认 ratio 为 `0.005–0.35`，但不会覆盖已有显式边界。它不修改 full2d 强度参数表，也不把先验边界当成测量精度。`Remeasure geometry` 只重测 ridge/lobe/椭圆，`Refine geometry` 重跑受约束 geometry 并刷新质量诊断。很扁且只覆盖部分弧段时，应同时检查 `direct_major_extent_fraction`、`short_arc`、`condition`、`bound` 和 `major_axis_extrapolated`。
   `Azimuthal peak` 在 q annulus 内找方位最大值，适合蝴蝶翼；`Radial peak` 沿每个方位找径向峰，两者的 q 量不能混用。`Fit q window` 可把倒易空间 Overlay 放大到当前 q 范围，`Full detector` 恢复整幅视图；这只改变显示范围。
6. 在 `Fit session` 中填写 `Snapshot note` 后点击 `Save snapshot`，可保存多个带顺序和备注的完整参数表；`Restore snapshot` 精确恢复所选参数。每次 Optimize 前软件还会自动保存一次完整状态，`Restore before optimize` 可撤销本次自动精修。取消任务或忽略延迟返回的结果后，旧 worker 不会覆盖当前参数。
7. 最新一次 Preview 或 Optimize 成功后，填写 `Reviewer`，再点 `Accept current` 或 `Reject current`。修改参数、分析范围、输入、PONI、mask 或 ROI 后，状态会立即回到 `unreviewed`，必须重新 Preview 才能审核或导出。`accepted` 只表示该审核者接受当前人工拟合会话，不表示软件或 P3 科学门给出 PASS。
8. `Project → Export evidence…`（中文界面为“项目 → 导出拟合证据…”）选择输出目录，固定生成 `observed.png`、`model.png`、`residual.png`、`overlay.png`、`parameters.csv`、`fit_session.json` 和 `provenance.json`。输入是当前屏幕对应的最新 Preview/Optimize、参数表和审核状态；输出默认不覆盖已有同名文件。UI 在载入 source/PONI/mask 时记录其 SHA-256，并把该快照绑定到本次 Preview/Optimize；导出前会重新计算当前文件哈希，任一文件被替换、删除或缺少拟合时哈希都会拒绝导出。成功标准是状态栏显示已将 7 个证据文件导出到目标路径，七个文件均非空，`parameters.csv` 与当前参数表一致，两个 JSON 中 q 单位、输入路径/hash、`input_binding_verified=true` 和 `manual_status` 可复核。未审核结果也可以导出，但必须保持 `unreviewed`。
9. `Project → Save project…` 保存 schema 2 JSON 项目。它保存当前输入、PONI、mask、ROI、参数规格、人工审核状态、Optimize 前后摘要、参数快照、batch 帧列表和 batch 设置；不会把探测器尺寸的 observed/model/residual/qmap 数组塞进项目 JSON。重新打开后会恢复可复现输入与会话状态，再点击 Preview 重建四视图。相对路径按该 JSON 所在目录解析；CLI 的 TOML 仍是另一种项目格式，不要把二者当作同一 schema。

参数 `Vary=false` 是当前帧的固定参数；`Expr` 是受限、可审计的表达式绑定，绑定量不进入自由优化向量。固定参数的 stderr 不是零，见科学文档。

载入物理 PONI 后，`a`、`b`、径向宽度和背景宽度等 q 参数的 Unit 会刷新为当前 q 单位。`q min/q max` 只接受有限数值或自动范围标记；中英文界面都显示 `Auto`，解析时仍兼容既有的 `自动` 文本。非法文本以及 `q min >= q max` 会在任务启动前报错。Preview/Optimize 若失败或没有返回新 model/residual，界面会清空旧图并显示失败状态，避免把上一轮结果误认为本轮结果。

## 6. 批处理、warm start 与恢复

### CLI

PowerShell 中若使用通配符，建议加引号让 CLI 自己展开；CLI 也接受目录：

```powershell
.\.venv-project\Scripts\python.exe -m butterfly_saxs batch "data\frame_*.cbf" --poni geometry\detector.poni -o results\batch --mode independent
.\.venv-project\Scripts\python.exe -m butterfly_saxs batch "data\frame_*.cbf" --poni geometry\detector.poni -o results\batch --mode warm_start --manifest sequence.csv --checkpoint results\checkpoint.json
.\.venv-project\Scripts\python.exe -m butterfly_saxs batch "data\frame_*.cbf" -c project.toml --resume --force

# 只处理 manifest 中显式标记的序列，并按有序位置取一个含首尾范围。
.\.venv-project\Scripts\python.exe -m butterfly_saxs batch -c project.toml `
  --series hold_375C --range 60:120:2 --stream
```

### 从批次结果生成报告和完整图表包

新批次可在逐帧拟合与原生 CSV/JSON/NPZ 导出后，继续生成统计报告并打包：

```powershell
.\.venv-project\Scripts\python.exe -m butterfly_saxs batch "data\sample\*.edf" `
  --poni geometry\detector.poni --mask masks\detector.npy `
  --manifest data\sample\sequence.csv --mode warm_start --stream `
  --checkpoint results\sample\checkpoint.json -o results\sample `
  --report --report-radial-bins 128 --report-angular-bins 72 `
  --report-formats png svg pdf --report-dpi 180 --package
```

`--report` 使用已导出的图像、q map、有效域和拟合记录生成逐帧统计、序列图、长表及浏览页，不重新拟合；`--package` 随后将原生数据和 `figures/` 下报告纳入可浏览 ZIP。已有批次可单独运行 `bsaxs report results\sample`，不必再跑拟合。有关报告文件、各统计量定义和单位边界，见[批次分析报告与数据、图表包](analysis_report_zh.md)。

无人值守分析使用同一 `batch` 入口，加 `--unattended PACKAGE` 串联逐帧预检、逐环花瓣脊线识别、双椭圆候选评估、流式批次导出和检查点。`PACKAGE` 是原始数据包根目录，应包含所选图像、PONI 与 mask；输出必须在数据包外。首次运行指定新的输出目录，恢复时原命令加 `--resume`：

```powershell
.\.venv-project\Scripts\python.exe -m butterfly_saxs batch "data\package\images\*.edf" `
  --unattended data\package --poni data\package\geometry\detector.poni `
  --mask data\package\masks\detector.npy --manifest data\package\sequence.csv `
  -o results\unattended_001 --mode independent

# 中断或失败后：仅在输入、PONI、mask 与科学配置未改变时恢复；失败帧会重试。
.\.venv-project\Scripts\python.exe -m butterfly_saxs batch "data\package\images\*.edf" `
  --unattended data\package --poni data\package\geometry\detector.poni `
  --mask data\package\masks\detector.npy --manifest data\package\sequence.csv `
  -o results\unattended_001 --mode independent --resume
```

该模式缺省选择 `butterfly_curvature` 工作流、`annular_peak` 逐环提峰、`evaluate` 阶段与 0 次重采样；TOML 或显式 CLI 科学参数仍可覆盖具体追踪设置，但不能把无人值守工作流切换为非蝴蝶方法或仅 trace。`--full2d` 仍须显式指定，表示另做整幅像素强度拟合。可用 `-c project.toml` 固定 q 窗口等分析参数，`--preflight-context` 提供数据包背景。运行时预检只读取原始数据，将证据写入 `preflight/`；红灯阻止拟合并返回 2，黄灯继续保留批次证据但最终返回 1。`checkpoint.json`、CSV/JSONL、`results.npz` 与 `evolution.png` 写到输出目录；stdout 只列逐帧状态与证据路径，完整数值读导出文件。返回 0 只表示预检无警告且所有帧通过工程质量门，**不表示科学接受或发表许可**。

`manifest` 可用 CSV/JSON 提供 `path`、`frame_id`、`time`、`order`、`dataset`、零基 `frame`（或 `frame_index`）等元数据。manifest 文件中的相对 `path` 按 manifest 所在目录解析。它可以让同一个 HDF5/NPZ/TIFF 容器中的不同 dataset/frame 成为独立批处理记录；这些选择器会传给实际读取器并进入 checkpoint 身份。没有 manifest 时使用自然文件名排序。`checkpoint` 记录输入内容 hash、配置 hash、模式和每帧控制状态；`--resume` 只有 hash/mode 相符时才恢复。
配置 hash 还绑定 PONI、mask、valid-mask、sigma、weights 和 uncertainty 文件的当前 SHA-256 内容；文件被替换即使路径不变也会拒绝恢复。输入/校准/mask 源保持只读。

`--series` 按 manifest 的 `series`/`series_id`/`group`/`sample` 或 FrameRef 的 `source` 精确筛选；`--start`、`--stop` 和 `--stride` 在筛选后的自然/manifest 顺序上工作，`stop` 包含在内。也可以用 `--range START:STOP[:STEP]` 一次声明范围，不能和三项分开参数混用。序列位置选择与容器内的 `--frame` 选择是两套独立语义。

`--stream` 逐帧把 CSV、JSONL 和 NPZ 数组写入临时证据包，并释放已处理帧的 detector 数组；适合 1679×1475 或更大探测器的长序列。流式 checkpoint 仍只保存数组摘要。resume 会先验证上一轮 manifest、NPZ 元数据和声明的数组成员，再保留已恢复帧的原始数组，只替换实际重跑的帧；如果上一轮 bundle 没有可验证的 manifest/数组，会拒绝恢复。参数、ridge、lobe、椭圆和 flags 仍逐帧保留。取消请求会在当前帧结束后停止，并把 `cancelled`、`processed_count`、`elapsed_s` 与最后 checkpoint 写出。

轴长、轴比和倾角的有限估计保留在批次参数表的 `value` 中，同时导出 `identifiability_status`、可靠性及原因。`estimate` 表示观测支持的估计，`candidate` 表示受局部支持、边界等条件限制的候选；未执行重采样不会清空这些值。由受限椭圆推得的 `L_N`、`L_z` 和长轴周期继续放在明确标识的 `candidate_value` 中，界面可查看，不能与独立径向反射环周期混用。缺失帧保留原序号，趋势线在缺口处断开。

批次帧状态 `ok` 表示完成且未记录质量警告，`warning` 表示完成并保留候选或观测值，但存在质量或拟合问题，`failed` 表示异常或没有可用结果。JSON 的 `n_completed` 包括 `ok` 与 `warning`；`n_success` 仅统计 `ok`，`n_warning` 单独计数。警告会使命令返回 1，但结果文件仍可用于复核与后续分析。

恢复会重新检查 checkpoint 中 `ok` 与 `warning` 帧保存的结果；含可用观测或估计的警告帧可直接恢复，异常或无可用结果的帧重新读取和拟合。是否可作为下一帧初值另按数值及观测支持判断。若所有选中帧都能从已验证 checkpoint 恢复，stream exporter 会走 no-op fast path，保留原 NPZ 成员而不重新压缩；恢复保留原有质量诊断。

Qt/service 批处理还支持 `stage = "geometry"`（或 `full2d = false`）只提取 observed ridge/lobe/椭圆；省略这两个字段时保持旧的 full2d 优化行为。geometry 阶段的 `parameters` 是实际测得的椭圆参数，full2d 强度参数保存在独立的 `intensity_parameters` 字段，不会覆盖用户的强度初值。流式导出额外写出 `lobe_measurements.csv`，其中每个观测 lobe 的角度、radial `q_star`、FWHM、SNR、面积、coverage、valid/reason 和 q 单位都是标量列；这张表不把 azimuthal annulus q 冒充 radial 峰。

批处理即使有失败帧也会先写出其余帧和失败记录，便于原位序列排查；只要存在失败帧，CLI 进程返回码为 `1`，全帧成功返回 `0`。因此自动化脚本既可读取 `frame_summary.csv` 做逐帧处理，也不会把部分失败误判为整批成功。

### 两种已实现模式

- `independent`：每帧独立调用分析器，不使用上一帧结果作为初值。
- `warm_start`：上一帧具有有效数值和观测支持的几何结果可作为下一帧初值，不要求先完成重采样或置信区间校准。每帧仍使用自己的强度数据拟合，并保留当前参数边界；无效、退化或不可用的初值不传递。checkpoint 恢复的可用结果也可延续初值链，来源帧写入 `warm_start_from`。

当前批处理**没有**跨全序列的 global/shared 联合优化：没有一个自由参数向量同时用所有帧求解。`fixed`/`Expr` 只定义每一帧精修的参数状态；如果希望参数在序列中保持同一固定值，请在配置中明确固定并把该配置随 provenance 保存，但不要把它称为 joint/shared refinement。真正的跨帧 shared free 参数拟合属于后续扩展。

UI 的 `Batch` 页提供 `Add frames…`、`Run batch`、`Independent/Warm start`、manifest、checkpoint、resume 和 output；`Evolution` 页可选择数值字段查看帧/时间演化。没有采集时间时，图表使用 frame/index，不把文件修改时间冒充实验时间。失败帧会保留 status/error，不静默插值。

## 7. 结果文件与字段

### 单帧

`analyze -o <目录>` 创建：

- `<stem>.json`：严格 JSON 摘要，包含 `metadata`、`flags`、`observables`、`ridges`、`ellipse_fit`、顶层 `parameters`、可选 `full2d`、`qmap`、`analysis_domain`、`valid_mask` 和 `output_paths`；大数组在 JSON 中以摘要形式保存，非有限值转为 `null`。
- `<stem>.npz`：压缩数组 sidecar，保存图像、`fit_valid_mask`、`sampled_valid_mask`、q/qx/qy、脊点数组，以及存在时的 `full2d_model`/`full2d_residual`；还保存 `observables_json`。

`-o` 指向 `.json`、`.npz` 或 `.csv` 时只写相应格式。JSON 是机器可读摘要，不应当作完整像素证据；需要复核像素、qmap、model/residual 时读取 NPZ。

### 批处理

`batch` 的统一导出目录包含以下逻辑文件（实际路径由 CLI JSON 的 `outputs` 返回）：

- `frame_summary.csv`：每帧 status、error、时间、warm-start lineage、标量摘要和 flags；
- `parameters_long.csv`：`parameter/value/stderr/uncertainty/fixed/unit/flags/bound_flags` 等长表；非有限数值留空，不写成 0；
- `ridge_points.csv`：逐帧逐点的 q、角度、强度、coverage、valid/reason 等；
- `ellipse_fit.json` 与 `ellipse_fit.jsonl`：逐帧椭圆拟合 JSON；
- `frame_details.jsonl`：逐帧完整标量蝴蝶拟合、候选解、观测支持、不确定度诊断和已保存 profile 数组的引用；
- `manifest.json`、`provenance.json`：输入/config hash、模式、版本、时间和用户 provenance；
- `results.npz`：批次的数组/结果 sidecar；其 `__metadata__` 明确给出 `complete` 与缺失帧列表。失败帧或只从不含数组的 checkpoint 恢复的帧会令 `complete=false`，不能把此文件误称为全帧像素证据；
- `evolution.png`：可用标量参数按单位分组的演化图。

需要按 q、角度、有效域重新整理像素统计并生成逐帧和序列图时，可在已有目录上运行 `bsaxs report results/batch`；它把报告写入 `figures/analysis_report/`，不会改变原生拟合结果。详细图表与 CSV 清单见[批次分析报告与数据、图表包](analysis_report_zh.md)。

不要只看 `status=ok` 或 `success=True`：同时检查 `scientific_flags`、`coverage`、`condition`、`bound_flags`、`stderr/uncertainty`、`q_unit` 和 mask 记录。`reduced_chi_square` 只是当前残差诊断，不是默认统计检验。

## 8. 最小排查路径

遇到结果异常时按以下顺序留证：

1. 先用 `preflight` 确认 manifest、hash、图像 shape、PONI、mask 极性、校正/不确定度状态和 `q_unit`；
2. 确认 PONI 与图像 shape 相符，mask 极性和 shape 正确；
3. 先不用 `full2d` 检查 ridge/ellipse 的 `coverage`、`condition`、中心与 flags；
4. 对 beamstop/streak/overlap 增加排除区，比较 mask 前后的 ridge 支持，不用对称复制填洞；
5. 最后再运行 `full2d`，检查 `weighting`、`ndata`、`sampled_n`、`covariance_local_linear_approximation` 和整幅 residual；
6. 保存命令、TOML/JSON 项目、PONI、mask、输入 hash 和输出 provenance，确保后续结果可复核。

## 9. P3 基准、盲标包与证据门

P3 的用途是把“同模型实现正确”“对独立 FFT 图样有泛化能力”和“真实图像人工重复性”分开，不用软件自己的经验模型证明全部科学有效性。以下命令只生成测试证据或读取现有文件，不运行 R0 真实数据拟合。

生成 T1 同模型矩阵和 T2 独立实空间层片 + FFT 基准：

```powershell
.\.venv-project\Scripts\bsaxs.exe benchmark --suite t1 --seed 20260828 -o results\validation\synthetic_same_model\p3_run
.\.venv-project\Scripts\bsaxs.exe benchmark --suite t2 --shape 256x256 --seed 20260828 -o results\validation\synthetic_independent\p3_run
```

- T1 包含 15 个 case，覆盖噪声、参数变化、中心/q 范围/shape、探测器缺陷、低 SNR、重叠和非椭圆负例。它复用经验强度模型，只能验证实现、真值恢复和拒绝逻辑。
- T2 从实空间有限层片堆叠做二维 FFT，不导入 `intensity.py` 或旧 synthetic 模块。`projection_truth` 是只由层间距和取向分布计算的解析 Bragg 轨迹，不读取或吸附到生成的 FFT 像素；`structure_truth` 只描述生成器结构，不是经验参数的反演真值。`non_elliptical` 的轨迹仅用于负类识别，不作为定量反演真值。T2 仍是简化外部测试源，不是完整 3D 物理正演。
- 目标目录默认不得已有同名证据；`--force` 只覆盖本命令列出的目标文件，不删除无关文件。

从 R0 清单创建固定 8 帧盲标包：

```powershell
$projectRoot = (Get-Location).Path
.\.venv-project\Scripts\bsaxs.exe annotation-pack data_local\real_validation\2#_no50s_375_2_iso `
  --rt-manifest project_rt_reference_manifest.csv `
  --hold-manifest project_hold_375C_manifest.csv `
  --preflight "$projectRoot\results\validation\preflight\r0_hold\preflight.json" `
  --poni config\geometry\BL19B2_SAXS_Califile.poni `
  --mask masks\bl19b2_mask.npy `
  -o results\validation\annotations\r0_pilot
```

输出中的 `blind_payload/` 只包含 8 张不带拟合覆盖层的 `blind_*.png`、标注协议和两份待填写标注表，是唯一应分发给标注者的目录。上级目录另存选择审计表、待填写 consensus 表和 `annotation_status.json`，其中含帧角色/选择理由，只供协调者保管，consensus 前不得分发。有 preflight 时先用其中的原始强度摘要排序，只读取最终 8 帧图像；输入文件读取前后 SHA-256 必须一致。软件不会代替人填写标注。

评估 P3 门禁：

```powershell
.\.venv-project\Scripts\bsaxs.exe p3-status `
  --t1-manifest results\validation\synthetic_same_model\p3_run\truth_manifest.json `
  --t2-manifest results\validation\synthetic_independent\p3_run\truth_manifest.json `
  --annotation-status results\validation\annotations\r0_pilot\annotation_status.json `
  --thresholds configs\acceptance_thresholds_draft_v1.json `
  -o results\validation\p3_gate\p3_gate_report.json
```

返回码 `0` 表示四项证据检查均通过；团队可据报告决定是否进入 P4，工具本身不运行拟合，也不强制阻止后续阶段。返回码 `1` 表示科学证据 No-Go，`2` 表示路径、JSON 或参数错误。门禁会实际打开 NPZ 核对数组、mask、shape、q 恒等式、T2 FFT 重建和生成器 hash，并核对两份标注 CSV、consensus CSV、审计 manifest 都有 8 个相同盲号。只有完成 8 帧人工 consensus，并用人工重复性、仪器分辨率和 pilot 证据冻结 `acceptance_thresholds_v1.json` 后才可能返回 Go；draft 阈值不能用于最终 PASS/FAIL。正式阈值中的人工/仪器证据记录必须带 `status=complete`、存在的来源文件及其 SHA-256、有限数值和单位，pilot 记录必须明确 8 帧，且要记录 `frozen_by/frozen_at`；仅填写任意非空字符串不会通过门禁。

### 9.1 盲标模板的实际完成条件

生成器预填的 `blind_id`、`coordinate_system` 和 `image_version` 是固定身份字段，不要改写。完成盲标时，`annotator_a.csv`、`annotator_b.csv` 和 `consensus_review.csv` 必须各有且仅有 `blind_001`–`blind_008` 八行；前两份的 `valid_area`、`beamstop`、`streak`、`overlap`、`lobe_center_x`、`lobe_center_y`、`ridge_points`、`software`、`software_version`、`coordinate_system`、`image_version`、`annotation_time`、`annotator` 必须逐行非空，consensus 表的 `consensus_status`、上述标注字段、`reviewer` 和 `review_time` 也必须逐行非空。`valid_area` 必须由至少 3 个不同的有限 `[x,y]` 点构成，鞋带公式面积必须大于 0，不能写 `[]`、`unknown` 或共线/重复点；明确不存在的 beamstop/streak/overlap/ridge 可写 `[]`，其他确实无法判断的字段可写 `unknown`，但整行占位内容不会通过。`notes` 可留空。时间必须是可解析的带时区时间戳，坐标系必须保持 `image_pixel_x_right_y_up_origin_lower_left`，`image_version` 必须等于对应 PNG 的 SHA-256。

同时，`annotation_status.json` 必须从生成时的 `status=awaiting_human_annotations`、`human_consensus=false` 更新为门禁允许的完整状态：`schema_version=lamellarsaxs2d.annotation_pack.v2`、`human_consensus=true`、`candidate_count=8`、`consensus_records_count=8`，并在 `human_evidence` 中记录盲化方式。可接受的方式是两名不同标注者（`mode=two_independent_annotators`、`annotator_count>=2`），或同一专家间隔至少 7 天复标（`mode=one_expert_repeat`、`session_count>=2`、`interval_days>=7`、`lower_evidence=true`）。`files` 指向的 CSV、八个 PNG 和不可变输出哈希都必须能读回并与实际文件一致；每条 `input_hashes` 都必须有 64 位小写 SHA-256，且 `sha256_before == sha256_after`、`unchanged=true`。

### 9.2 `evidence_templates` 三种 JSON 契约

以下模板当前只是待补证据的骨架，不能把 `awaiting_*` 或 `null` 当作完成：

| 文件 | 完成时必须满足的字段 |
|---|---|
| `configs/evidence_templates/human_repeatability_template.json` | `schema_version=lamellarsaxs2d.human_repeatability.v1`；`status=complete`、`blinded=true`、`mode` 为 `two_independent_annotators` 或 `one_expert_repeat`、`frame_count=8`；`annotation_status_sha256` 等于完成后的状态文件哈希；`per_frame_error_px` 恰好记录 8 个盲号的有限非负误差；`metric.value` 必须等于声明的 `mean/median/p95/max/min` 聚合，单位为 `px`；`reviewed_by` 非空、`reviewed_at` 可解析。 |
| `configs/evidence_templates/instrument_resolution_template.json` | `schema_version=lamellarsaxs2d.instrument_resolution.v1`；`status=complete`；`measurements_nm_inv` 为非空有限正数序列；`metric.value` 等于声明的聚合、单位为 `nm^-1`；`calibration_record.source` 存在且 SHA-256 匹配；`method`、`reviewed_by` 非空且 `reviewed_at` 可解析。记录的是实测或 beamline 批准的 q 分辨率，不把 detector sampling 单独当成完整仪器分辨率。 |
| `configs/evidence_templates/pilot_evidence_template.json` | `schema_version=lamellarsaxs2d.pilot_evidence.v1`；`status=complete`、`frame_count=8`；`blind_ids` 恰好为 `blind_001`–`blind_008`；`annotation_status_sha256` 和 `consensus_sha256` 匹配当前文件；`frame_results` 的 8 个状态逐帧等于 consensus CSV；`reviewed_by` 非空、`reviewed_at` 可解析。 |

在冻结阈值 JSON 的 `evidence_sources` 中，每条记录都必须包含 `status=complete`、`source` 和 `sha256`，且记录的哈希与文件当前内容一致；人工重复性和仪器分辨率 wrapper 还必须有与 source 的数值、单位和聚合方式逐项匹配的 `metric`，pilot wrapper 必须有 `frame_count=8`。source 内容必须满足上表的逐帧、原始校准记录或 consensus 绑定合同。最终阈值本身需为 `schema_version=lamellarsaxs2d.acceptance_thresholds.v1`、`thresholds_version=v1`、`status=frozen`、`frozen=true`、`usable_for_final_pass_fail=true`，且保存 `frozen_by` 与可解析的 `frozen_at`。因此仓库现有 `acceptance_thresholds_draft_v1.json` 和三个 `awaiting_*` 模板只能用于占位/检查路径，不能产生最终 Go。

### 9.3 `p3-status` 的输入哈希与 provenance

`p3-status` 是只读证据汇总。报告的 `inputs` 对 `t1_manifest`、`t2_manifest`、`annotation_status` 和 `thresholds` 逐项保存绝对路径及当前 SHA-256；`provenance.gate_code_sha256` 记录门禁代码，`provenance.evidence_fingerprint_sha256` 是按输入名称排序后对四个输入哈希映射计算的 SHA-256，并同时记录 Python、NumPy 版本及 T1/T2 generator version/hash。请把 `p3_gate_report.json` 与这些输入放在同一证据目录中保存；若重新生成任何输入，应生成新的报告并重新核对哈希。它只读取和报告证据，不修改输入、不冻结阈值、不运行真实数据拟合。

生成只读总览图：

```powershell
.\.venv-project\Scripts\python.exe scripts\render_p3_overviews.py `
  --t1-manifest <T1 truth_manifest.json> `
  --t2-manifest <T2 truth_manifest.json> `
  --annotation-status <annotation_status.json> `
  -o <新的总览输出目录>
```

## 10. P4 ridge/lobe/双椭圆工程验证

`p4-evaluate` 运行固定 T1/T2 套件，并可选读取固定 8 帧 R0 包。它用于检查软件是否能定位 ridge/lobe、拟合或拒绝双椭圆以及保留输入哈希，不会自动填写人工标注，也不会把工程结果写成科学接受。

```powershell
.\.venv-project\Scripts\bsaxs.exe p4-evaluate `
  --t1-manifest results\validation\synthetic_same_model\p3_run\truth_manifest.json `
  --t2-manifest results\validation\synthetic_independent\p3_run\truth_manifest.json `
  --thresholds configs\acceptance_thresholds_draft_v1.json `
  --skip-sensitivity `
  -o results\validation\p4_engineering\p4_run
```

需要同时运行 R0 固定 8 帧时，再提供 `--r0-package`、`--r0-manifest`、`--poni` 和 `--mask`。输出目录必须是新目录，主要文件为 `p4_engineering_report.json` 和 `p4_summary.csv`；`0` 表示当前工程合同为 GO，`1` 表示工程 No-Go，`2` 表示输入、路径或参数错误。T1 的 detector-pixel 误差按合成线性 q 网格的 `(dq_y, dq_x)` 分轴换算；该口径不能直接冒充一般 PONI 曲线 q-map 的完整仪器分辨率。`results/validation/` 是本地证据目录，不应上传 GitHub。

即使 P4 工程主链可以执行，缺少真实人工 consensus、人工重复性、仪器 q 分辨率和冻结阈值时，P3 科学门禁仍为 No-Go。工程继续实施与正式科学验收是两件事。

## 11. 智能预检建议、扩展 2D 物理量、多样品活动与期刊出版图

在核心单帧与批处理之外，当前版本提供面向大探测器（如 Pilatus 2M HDF5）与多样品原位实验的一组可选 CLI 能力，均保持原始图像、PONI 与 mask 文件只读，并遵循严格 JSON stdout 与退出码 `0/1/2` 约定。

### 11.1 `bsaxs advise`、`inspect --recommend` 与内存叠加 `--beamstop-radius-px`

在批量拟合前，可用只读诊断评估光束阻挡器阴影半径、有效外层 `q` 截断、推荐 `q_window`、Friedel 对称性及推荐工作流预设（不运行拟合，也不代表科学验收）：

```powershell
.\.venv-project\Scripts\bsaxs.exe advise --image data\frame_0001.h5 `
  --poni geometry\detector.poni --mask masks\detector.npy `
  --image-dataset /entry/data/I_abs_2d --nominal-draw-axis-deg 90 `
  --bright-axis-convention reference -o results\advice.json

# 也可在 inspect 上直接附加建议并试用内存 beamstop 掩膜：
.\.venv-project\Scripts\bsaxs.exe inspect data\frame_0001.h5 `
  --poni geometry\detector.poni --mask masks\detector.npy `
  --recommend --beamstop-radius-px auto
```

- `--bright-axis-convention` 支持 `draw`（默认，主亮桥沿名义拉伸轴）或 `reference`（垂直于拉伸轴的赤道翼）。
- `--beamstop-radius-px <float|auto>` 可用于 `inspect`、`analyze`、`batch` 与 `campaign`，在内存中通过一维广播将圆形光束阻挡器排除区与外部 `mask` 合并，绝不改写磁盘上的原始 `mask.npy`，并在结果 provenance 与 batch 配置指纹中记录所用半径。

### 11.2 工作流预设、HDF5 伴随不确定度与 `--include-physics`

`analyze` 与 `batch` 支持可选工作流预设 `--preset {annular,curvature,sector,butterfly_pub}`（省略时完全保留原有默认行为，显式参数可覆盖预设）。在单帧 `analyze` 中，还可启用伴随不确定度加载与扩展 2D SAXS 物理观测量汇总：

```powershell
.\.venv-project\Scripts\bsaxs.exe analyze data\frame_0001.h5 `
  --poni geometry\detector.poni --mask masks\detector.npy `
  --dataset /entry/data/I_abs_2d --uncertainty-dataset auto `
  --preset annular --beamstop-radius-px 18 `
  --include-physics --intensity-mode calibrated -o results\frame_0001
```

- `--uncertainty-dataset <path|auto>`：读取 HDF5 伴随统计不确定度数组（`auto` 自动探测 `/entry/data/uncertainty/statistical` 等标准路径），并支持遵循 AbsSAXS 2D EDF 头部的 `UncertaintyHDF5` 相对伴随路径；用于传播逐箱径向统计标准误与 `q_win_stat_stderr`。对符合 NeXus `NXdata/@signal` 约定的标定 HDF5（如 AbsSAXS 输出的 `/entry/data/I_abs_2d`），省略 `--dataset` 时也会自动唯一解析信号数据集并记录强度单位及未烧录校正 provenance。
- `--include-physics`：在结果中附加 `saxs_physics` 汇总块（方位角谐波 `A_2`/`A_4`/`P_2`、`C2-bridge + 4-lobe` 拟合、分列的直接 `I(q)` 峰与 Kratky `q^2 I(q)` 峰、窗口受限不变量 `Q_win` 及垂直条纹 Grubb/Williamson-Hall 表观横向宽度 `W`）。
- `--intensity-mode {calibrated,raw}`：显式声明强度标定状态。仅在 `calibrated` 下报告 `Q_win`；选择 `raw` 时 `Q_win` 强制返回 `null`，避免原始计数被误当作绝对散射不变量。
- `--bright-axis-convention {draw,reference}`：`analyze`、`batch` 与 `advise` 均支持该选项，用于指定主亮桥沿拉伸轴（`draw`）或参考轴（`reference`）。
- 1D 径向互操作导出：`butterfly_saxs.export_radial_1d_csv` 与 `export_frame_radial_1d_csv` 可导出带 `#` 元数据头（`q_unit`、`intensity_mode`、`intensity_unit`、`uncertainty_kind`）与显式单位列名（`q_A_inv` / `q_nm_inv` / `q_pixel`、`I`、可选 `sigma`）的标准 1D CSV（支持已标定 `nm^-1` 与 `A^-1` 间显式转换，绝不捏造缺失 `sigma` 或把 `pixel-q` 转成物理单位），可直接供 `SasCurve_Analyzer`、`AI-sasview` 与 `AI-SASfit` 读取。

### 11.3 `bsaxs init-manifest`、精确像素去重、并行 worker 与序列诊断

从目录或 HDF5 帧栈生成自然排序的 `manifest.csv`（缺失时间戳留空不捏造）：

```powershell
.\.venv-project\Scripts\bsaxs.exe init-manifest --input data\series `
  --output data\manifest.csv --pattern "*.h5" --dataset /entry/data/I_abs_2d --sha256
```

在 `batch` 与 `campaign` 中可开启精确去重与多进程并行，配合 `SAXSGeometryCache` 消除重复全图坐标计算：

```powershell
.\.venv-project\Scripts\bsaxs.exe batch --manifest data\manifest.csv `
  --poni geometry\detector.poni --mask masks\detector.npy `
  --preset annular --beamstop-radius-px 18 --mode independent `
  --deduplicate-frames --workers 4 --stream -o results\batch
```

- `--deduplicate-frames`：按解码像素数组 SHA-256 精确识别完全相同的重复/冻结帧，复用首次计算结果并记录 `is_duplicate_frame`、`duplicate_of_frame_id` 与 `pixel_sha256`；每帧原始位置与身份全部保留，绝不对不同帧插值或用前一帧替代失败帧。
- `--workers <N|auto>`（别名 `--max-workers`，映射到 `max_workers`）：`batch` 与 `campaign` CLI 默认使用 `auto` 自动匹配物理 CPU 核心数（并在子进程内强制单线程 BLAS 护栏 `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1` 避免线程过度竞争）；`batch` 在 `mode=independent` 下并行处理独立帧，`warm_start` 保持严格顺序拟合的同时开启 CPU I/O 预取与 GPU 计算重叠；Python API 显式传入 `max_workers=1` 时仍严格为单进程。
- Python API `butterfly_saxs.sequence_diagnostics.diagnose_sequence` 可对整条序列进行只读异常审计（重复帧、时间步长突变、轴比塌缩、q 边界命中、正交翻转与覆盖率跌落）。

### 11.4 多样品活动 `bsaxs campaign`、期刊复合图与跨样品对比

用一份活动 TOML 统一编排多样品分析（默认隔离单样品失败，加 `--fail-fast` 在首个失败样品后停止），并可选自动生成期刊风格汇总报告：

```powershell
.\.venv-project\Scripts\bsaxs.exe campaign --config campaign.toml `
  -o results\campaign --workers auto --deduplicate-frames `
  --beamstop-radius-px auto --report --journal-style nature
```

对已有单样品或多样品父目录，可直接不重跑拟合生成期刊风格报告与对比表：

```powershell
.\.venv-project\Scripts\bsaxs.exe report results\campaign --journal-style nature
```

- `--journal-style` 支持 `default`、`nature`、`nature_comm`、`science`、`macromolecules`。
- 绘图与对比层（`journal_style`、`composite_figures`、`comparison_report`）严格无 Qt 且不依赖 `matplotlib.pyplot`，自动处理防重叠 `asinh`/`log` 色条刻度与跨 `0°/360°` 环绕射线角，支持 6 面板 183 mm Nature 单样品物理总览图（导出 PDF/SVG/600 dpi PNG + Source Data CSV + SHA-256 清单），以及按匹配时间锚点（`target_time_h`）进行的跨温度/跨重复动力学与 Arrhenius 汇总（标定强度与原始计数严格隔离，direct 与 Kratky 渠道分列）。

### 11.5 GPU 与多核 CPU 加速（统一环境变量与诊断）

WingSAXS 在不改变任何科学语义与导出契约的前提下，默认自动启用独立 GPU 加速（`density2d`、`azimuthal_analysis`、`annular_trace` 极坐标二维分箱、`sector_peaks` 多扇区并行分箱与 `pyFAI` OpenCL 积分）及多核 CPU 批处理：

- 统一环境变量：
  - `SAXS_COMPUTE_BACKEND=auto|gpu|cuda|opencl|cpu`（默认 `auto`；CLI 可用 `--compute` 覆盖）
  - `SAXS_GPU_DEVICE=auto|<platform>:<device>|<cuda_idx>|<name_substr>`（默认 `auto`；CLI 可用 `--gpu-device` 覆盖）
  - `SAXS_WORKERS=auto|<int>`（默认 `auto`；CLI 可用 `--workers` / `--max-workers` 覆盖）
- 独立显卡优先与 Blackwell（RTX 5060 Ti `sm_120`）前向兼容：自动探测按 `cupy` → `torch.cuda`（带实时核函数冒烟检验）→ `pyopencl`（NVIDIA 驱动 JIT，开箱支持 GTX 1070 与 RTX 5060 Ti `sm_120`）→ `numpy` CPU 顺序回退，且严格将独立 NVIDIA 显卡排在核显（如 AMD `gfx1036` 1-CU、Intel UHD/Iris）之上，`auto` 模式绝不会误选核显。
- 诊断与实时测速：

```powershell
bsaxs-doctor --benchmark
bsaxs doctor --json --benchmark --repeats 5
```

- 实机基准参考（AMD Ryzen 9 9950X3D + NVIDIA GeForce RTX 5060 Ti 16 GB `sm_120`，Driver 621.47，`1024×1024` float64，`--repeats 5` 取最短耗时，`cp.bincount` float64 原子归约与 OpenCL/CPU 误差 `<= 3.5e-13`）：
  - `density2d_sector_binning`：CPU `65.71 ms` → CuPy `5.18 ms`（**12.68×**）/ OpenCL `5.91 ms`（**9.54×**）
  - `polar_2d_annular_binning`：CPU `53.08 ms` → CuPy `4.07 ms`（**13.04×**）/ OpenCL `7.98 ms`（**7.59×**）
  - `multi_sector_72x120_binning`：CPU `889.12 ms` → CuPy `17.33 ms`（**51.32×**）/ OpenCL `16.91 ms`（**57.18×**）
  - `curvature_ridge_smooth_2d`：CPU `58.09 ms` → CuPy `15.04 ms`（**3.86×**）/ OpenCL `16.66 ms`（**3.57×**）
  - `ellipse_azimuthal_profile`（含稀疏环采样）：CPU `50.59 ms` → CuPy `5.56 ms`（**9.10×**）/ OpenCL `12.04 ms`（**4.20×**）；独立稀疏环 `half_band_q=2.0` 实测 CuPy `5.10 ms`（**9.44×**）/ OpenCL `9.65 ms`（**4.99×**，`max_abs_diff = 0.0`）
  - `pyfai_integrate2d`：Cython CPU `13.82 ms` → pyFAI OpenCL `1.34 ms`（**10.30×**，`max_abs_diff = 3.05e-5`）
  - 端到端 4 帧 `1024×1024` 批处理（`annular_peak` + `--include-physics`，`--workers auto` = 4 进程）：`cpu_1w` `80.54 s` → `cpu_auto` `25.81 s`（**3.12×**）/ `cupy_auto` `25.80 s`（**3.12×**）/ `opencl_auto` `25.72 s`（**3.13×**），端到端瓶颈主要在多进程几何初始化与 CPU 非线性椭圆优化。
