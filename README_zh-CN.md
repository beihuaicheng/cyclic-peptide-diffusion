# 环肽渗透性条件扩散模型

本仓库整理论文《面向环肽渗透性预测与局部结构优选的条件扩散模型》的核心实现。

[English README](README.md) 提供完整英文命令说明。

## 模型功能

1. 单分子绝对预测：分子图作为条件，预测 log PAMPA 的标量分布。
2. 配对差值预测：预测 Δy = y(B) − y(A)，共享去噪网络通过反对称构造满足端点交换后的分布反射。
3. 辅助 Local-Edit 分支：增加编辑侧链、Cα 锚点及两跳上下文。

论文候选优选使用绝对模型分别评分后作差。扩散采样对象是性质数值，不是分子结构；几何优化由独立的 QM 流程完成。

## 安装环境

论文最终推理参考环境：Linux、Python 3.9.12、PyTorch 2.8.0+cu129、NumPy 1.26.4、pandas 2.2.2、RDKit 2022.09.5；计算平台配有 NVIDIA GeForce RTX 5090 OC。严格配对最终回放使用 CPU。下面的新环境使用兼容的 Python 3.10；不宣称与历史环境逐字节一致。

```bash
conda env create -f environment.yml
conda activate cyclic-diffusion
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
```

如使用 RTX 5090 / CUDA 12.9，将最后一条替换为：

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
```

核心模型不依赖 PyTorch Geometric、ORCA、OpenMM 或图像/文本预训练编码器。请保持 RDKit 和 pandas 版本，避免图特征、映射或 CSV 哈希发生变化。

## 无需真实数据的快速验证

在仓库根目录运行：

```bash
python scripts/verify_release.py
python scripts/run_smoke.py
```

合成测试覆盖 CRPS、速度参数化反演、端点反对称、DDIM 反射、图表示、训练、测试集锁定、检查点重载及整模型迁移。`checks/` 中生成 JSON 报告。合成结果不构成真实 PAMPA 性能。

## 数据与权重

将随附 `reproduction_assets.zip` 的内容解压到仓库根目录，保留内部路径：

```bash
python scripts/verify_release.py --assets
```

代码包与复现资源分开：资源包包含冻结处理表和四个严格配对权重；Git 默认忽略真实数据、模型和输出。公共绝对模型权重未混入这四个配对权重。公共任务提供完整训练流程，严格配对任务另提供原权重回放。

上游数据来自 CycPeptMPDB 和 MultiCycPermea，原始权利归上游所有。资源包供取得相应权限后的复现使用，不能据此推定可重新许可或公开上传全部原始数据。

## 严格配对结果回放

```bash
python scripts/replay_strict.py --out outputs/strict_replay --device cpu
```

四种子为 7、42、123、2026；143 个测试对；每模型每对 256 次采样；采样 seed 为 1729；50 个时间网格点，即 49 次 DDIM 更新。

参考 MAE 为 0.511942±0.104110，CRPS 为 0.368266±0.072175。标准差按四个训练种子计算，不是四模型混合分布，也不是 572 个独立样本。回放脚本检查权重哈希及每种子指标误差，超过 3×10⁻⁶ 时保留结果并报错，不自动替换参考值。

## 从头训练配对模型

```bash
for SEED in 7 42 123 2026; do
  python paired_global/run.py train --prepared data/paired_strict \
    --run outputs/strict_seed${SEED} --config paired_global/configs/v1.json \
    --seed ${SEED} --device cpu --allow-unverified
done
```

`--allow-unverified` 表示共享文献来源尚不能认证实验协议完全一致；不会绕过哈希与划分检查。验证 CRPS 选模，训练过程中不评估测试标签。可将设备改成 CUDA，但新训练权重和数值不保证与冻结模型相同。

冻结设置后测试：

```bash
python paired_global/run.py evaluate --prepared data/paired_strict \
  --checkpoint outputs/strict_seed7/best.pt --out outputs/strict_seed7_test \
  --subset test --unlock-test --allow-unverified --samples 256 --seed 1729 --device cpu
```

规则可重叠设置换用 `data/paired_overlap`。辅助 Local-Edit 严格设置：

```bash
python paired_local/run.py train --prepared data/paired_local_strict \
  --run outputs/local_seed7 --config paired_local/configs/v2_local_edit.json \
  --seed 7 --device cpu --allow-unverified
```

## 公共绝对渗透性任务

ID：

```bash
cd absolute/id
python run_task_pretrain.py --out experiments/full --device cuda
python run_continue.py --previous-root experiments/full --out experiments/continued --device cuda
python run_test.py --run-root experiments/continued --test-csv test_data/test.csv --out experiments/test --device cuda
cd ../..
```

OOD / cliff：

```bash
cd absolute/ood_cliff
python run_benchmarks.py --scenario both --out experiments/full --device cuda
python evaluate_test.py --scenario both --run-root experiments/full --out experiments/test --device cuda
cd ../..
```

默认四种子；预训练最多 100 轮、目标训练最多 200 轮、追加最多 50 轮（学习率 3×10⁻⁵，重建优化器）。这是完整训练任务，运行时间需根据实际机器测量。公共任务四模型混合分布参考 MAE 为 ID 0.250632、OOD 0.311526、cliff 0.239430；完整指标见 `metadata/paper_reference_metrics.csv`。

## 新分子对预测

```bash
python paired_global/run.py predict --checkpoint models/paired_strict/seed7/best.pt \
  --input examples/new_pairs.csv --out outputs/new_pair --samples 256 --seed 1729 --device cpu
```

示例仅演示字段格式。替换为有效的含立体信息 SMILES 后可输出均值、中位数、分位数和差值为正的采样比例。区间是未经事后校准的原始模型分位数。

## GitHub 与论文使用

详见 `docs/RELEASE.md`：代码包可导入新 GitHub 仓库；数据和权重建议放入独立归档资源。未执行线上上传。仍需作者填写真实作者名、仓库 URL、发布后 DOI，并决定代码许可；没有虚构这些元数据。

代码原件校验、独立验证范围、数据列与预处理、复现边界分别见 `metadata/source_manifest.json`、`docs/VALIDATION.md`、`docs/DATA.md` 和 `docs/REPRODUCIBILITY.md`。
