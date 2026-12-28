# P0-C 概率基线复现说明

本说明对应五种子、三类模型的热点外联合概率比较。优先使用已保存的逐案例表核验论文数值；只有需要重建数据、训练或重新积分时，才运行实验脚本。此包不代表整篇论文所有历史实验已打包，也不替代原 PI-MDFML 检查点的训练记录。

正式运行目录为 `F:\PI-MDFML_research_workstream_B\P0C_公平概率基线_20261029_数据对齐修正\`。早期 `P0C_公平概率基线_20261028` 运行使用了错误的历史生成案例数，不能保证新基线训练输入与 PI 参照输入相同，其训练权重、预测参数和评价结果均作废，不得复制进本包或用于正式论文表格。

## 1. 建议目录与最小源码

以下路径均相对于复现包根目录；打包时应保留原有相对位置。

```text
P0C_概率基线复现包/
  README.md
  scripts/
    run_p0c_fair_probabilistic_baselines.py
    summarize_p0c_results.py
    p0c_delivery_tables.py
  project/
    data/
      __init__.py
      generate_synthetic.py
    experiments/
      __init__.py
      d4_data.py
    models/
      __init__.py
      pi_mdfml.py
      pi_mdfml_d4.py
      pi_mdfml_mdn.py
      pi_mdfml_mdn_d4.py
    results/p3_d4c1_ckpt/B8/
      pi_mdfml_seed42.pt
      pi_mdfml_seed123.pt
      pi_mdfml_seed2024.pt
      pi_mdfml_seed2025.pt
      pi_mdfml_seed3407.pt
  saved_run/
    metrics/                 # 15份逐案例CSV
    predictions/             # 15份混合分布参数NPZ
    data/                    # 5份冻结训练/验证/测试数据NPZ
    checkpoints/mlp_gmm/      # 5份新基线权重
    checkpoints/mlp_student_t/# 5份新基线权重
    protocol_runtime.json
    training_manifest.json
    evaluation_manifest.json
    summary_p0c.json
```

根据当前源码的实际导入链，实验运行只需原项目的六个非空 Python 文件和三个空包标记：

| 源码 | 在 P0-C 中的用途 |
|---|---|
| `data/generate_synthetic.py` | 介质、边界、双源及径向浓度/水头生成；直接导入 NumPy 与 tqdm |
| `experiments/d4_data.py` | 按历史2,000训练+400验证+400测试的生成规模恢复输入和训练段标准化统计 |
| `models/pi_mdfml.py` | PI-MDFML 编码、融合和辅助分支主体 |
| `models/pi_mdfml_mdn.py` | 四维完整协方差高斯混合头及模型父类 |
| `models/pi_mdfml_d4.py` | 与观测时刻数无关的共享时间条件重构头 |
| `models/pi_mdfml_mdn_d4.py` | 构造与保存的 D4-C1 B8 参照权重相符的模型 |
| `data/__init__.py`、`experiments/__init__.py`、`models/__init__.py` | 保持原包结构；当前原文件均为空 |

运行脚本没有导入 `experiments/d4c1_training.py` 或 `experiments/run_c1_mdn.py`。如需归档历史 PI 训练目标的来源，可另保存这两份审计证据，但它们不是本包 P0-C 推理的运行依赖。本次基线脚本只训练 MLP-GMM 与 MLP-Student-t，**不会重新训练或替代五份历史 PI-MDFML 权重**。缺少这些参照权重时，三模型完整比较不能从该脚本独立重建。

此处没有新增或推定软件许可证；公开发布前需由权利人确认代码、权重及依赖的发布许可。

## 2. 环境

- 原运行环境：Windows 64位、Python 3.12.10、PyTorch 2.4.1+cpu、NumPy 2.5.4。
- `data/generate_synthetic.py` 还导入 tqdm；完整训练/评价需要该包。tqdm 的确切版本应随环境记录提供，不在本说明中猜测。
- 主脚本使用 CPU，并调用 `torch.set_num_threads(1)`；这是 PyTorch 计算线程设置，不代表主机所有库或进程的线程数都为1。
- `summarize_p0c_results.py` 与 `p0c_delivery_tables.py` 只使用 Python 标准库；从 CSV 汇总不需要安装 PyTorch、NumPy、tqdm 或 MODFLOW。
- P0-C 使用径向合成生成器，不调用 GWF+GWT 数值求解器。不能将其解释为 MODFLOW 物理基准校准。

已有 F 盘环境的原始可执行路径为 `F:\PI-MDFML_research_workstream_B\runtime\python312\python.exe`。迁移到其他电脑时，需自行准备上述版本环境，并将下文 `python` 替换为对应解释器路径。不要复制原机的 `python312._pth` 并期待其中 E 盘依赖路径在其他电脑可用。

## 3. 不重新训练：用15份 CSV 核验正式结果

先在复现包根目录打开 PowerShell，运行：

```powershell
python .\scripts\summarize_p0c_results.py --root .\saved_run
python .\scripts\p0c_delivery_tables.py --summary .\saved_run\summary_p0c.json --output-dir .\tables_recomputed
```

第一条命令读取15份 CSV 并重新写入派生的 `summary_p0c.json`，不改逐案例 CSV、预测参数或模型权重。第二条命令从完整汇总生成三份 CSV 与补充表 S19–S21 的 LaTeX 源码。不要添加 `--allow-partial`，也不要把只有 seed42 的试运行汇总作为正式输入。

完整结果的验收应同时满足：

1. 模型为 `mlp_gmm`、`mlp_student_t`、`pi_mdfml_b8_symmetric`；种子严格为42、123、2024、2025、3407，无缺失或额外种子。
2. 每个模型—种子 CSV 有6,400行：800个案例 × 完整/缺失水头 × 50/80/90/95%四档名义水平。
3. 总计15份 CSV、96,000条水平记录、120个模型—种子—水头—名义水平汇总组。物理案例数是每种子800例，两种水头输入与四个名义水平不是新的独立案例。
4. 汇总显示 `status=completed`；每个模型—水头—水平包含全部5个种子。制表脚本会核对这些身份、采样预算、有限数值以及种子均值/SD/配对差的一致性。
5. 对照交付哈希清单核查15份原始 CSV 和冻结数据、权重的 SHA-256。重新生成的汇总或表格因格式变化而哈希不同，不代表原始科学数值发生变化；应比较对应数值和原始输入哈希。

生成表格中，S19为30行逐种子定位/NLL结果，S20为24行四档覆盖/体积汇总，S21为20行指定指标的配对差；三份 CSV 另保留完整四水平数据。

## 4. 从头重建新增基线与共同测试评价

此操作会重新生成五份数据、训练10个新基线，并计算三类模型全部概率指标。必须先准备 `project/results/p3_d4c1_ckpt/B8/` 中的五份历史 PI-MDFML 检查点。

请修改下面第一行的复现包实际位置；输出目录取一个**尚不存在的新目录**，避免覆盖正式结果：

```powershell
$reproductionRoot = 'F:\你的复现包实际目录\P0C_概率基线复现包'
$projectRoot = Join-Path $reproductionRoot 'project'
$outputRoot = Join-Path $reproductionRoot 'reproduced_run_01'
python (Join-Path $reproductionRoot 'scripts\run_p0c_fair_probabilistic_baselines.py') --project-root $projectRoot --output-root $outputRoot --stage all
python (Join-Path $reproductionRoot 'scripts\summarize_p0c_results.py') --root $outputRoot
python (Join-Path $reproductionRoot 'scripts\p0c_delivery_tables.py') --summary (Join-Path $outputRoot 'summary_p0c.json') --output-dir (Join-Path $outputRoot 'tables')
```

数据生成必须分为两步，不能只根据最终保存的案例数修改生成器参数：

1. 先以 `n_train=2000`、`n_validation=400`、`n_test=400` 调用历史 D4-C1 数据接口，保持2,800例总生成规模及其随机数消耗顺序，再提取2,000个训练例、400个验证例及训练段标准化统计。该步产生的历史400个测试例不进入 P0-C 正式测试。
2. 再用独立种子 `910000 + training_seed` 单独生成800个全新热点外测试例，以第一步的训练统计进行标准化。最终保存的数据为2,000训练、400验证、800新测试；这不表示第一步可以改用 `n_test=800`。

**第一步的 `n_test=400` 不能改为1或800。** `kl_expand` 和 `generate_boundary_heads` 的随机数消耗受总生成规模影响，改变这一参数可能改变训练输入，使新基线与历史 PI 权重不再共享训练数据。复现应同时核对生成配置与冻结训练输入身份，不能仅按数组形状判定数据一致。

每个新基线200轮、批量256、1,600次优化更新。验证集不用于搜索配置。每个模型—案例—水头条件使用65,536个阈值样本及独立4,096个重要性积分样本。脚本使用完整对称联合密度；四维全空间区域保留两种源排列。

若只想先完成新增基线训练，可以把 `--stage all` 改成 `--stage train`；随后在**同一路径、同一环境、同一冻结配置**下运行 `--stage evaluate`。后者要求五份冻结数据、十份基线权重和五份 PI 参照权重已经存在，不会自动补训练。

### 已有配置中的绝对路径冲突

`protocol_runtime.json` 保存原运行的绝对项目路径、输出路径、Python版本文本和依赖版本。主脚本会逐项比较当前配置；迁移后直接把原 `saved_run` 当作 `--output-root`，通常会因路径或环境不同而停止。这是版本保护，不是训练失败。

建议保留 `saved_run` 原样，用全新的 `reproduced_run_01` 运行，让脚本自动生成本机配置。仅重新汇总 CSV 时不会比较这些绝对路径，因此不需要更改协议文件。不要为绕过保护而把已查看的正式结果、旧配置和新实验混写到同一目录。

## 5. 续跑与常见停止原因

- 同机、同目录和同环境下重复执行 `--stage all`，会复用已有完整数据、完整检查点和完整模型—种子评价组；不会重新训练已保存的完整基线。
- 如果一个评价组只存在 CSV 或只存在预测 NPZ，脚本会停止，要求先核查写入中断，避免静默覆盖。请保留现场并查明原因，不要直接把缺失的一半当作完成。
- 非有限损失/梯度/概率参数、错误张量形状、协方差下三角对角非正、检查点身份不符或缺少参照权重会明确停止。
- 可见的 Transformer 嵌套张量提示是性能提示；应以进程退出状态和完整产物验收判断运行是否成功，不能只看提示文字。
- 训练秒数与65,536样本的概率区域评价成本不同。评价较慢是冻结积分预算的结果；不得为了赶进度减少样本数后仍使用原协议名称。

## 6. 解释边界

定位采用最高权重分量均值，先匹配两种完整源排列，再按“案例 × 源”的二维距离平方均值开方；不与历史 Fréchet 点估计的绝对 RMSE 直接排名。NLL是全空间归一化对称密度的自然对数评分，按米制坐标报告；体积是全带编号四维空间的最高密度区域体积，不与历史有限盒体积直接作比。

新基线只优化源位置联合 NLL，而历史 PI-MDFML 还包含辅助监督和物理启发项。因此，同数据与相同更新数的比较评价的是完整方法配置，不能把差异单独归因于某一编码器模块。五个种子共同改变数据和训练，精确双侧符号翻转检验最小可达 `p=0.0625`；不显著不能说明等效。全部 P0-C 覆盖未经校准，也不构成真实场地定位或跨场地验证。
