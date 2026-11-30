# PBMC 数字细胞：状态空间与扰动响应预测

本项目为生物信息学课程结课汇报而设计。它以 10x Genomics PBMC 3k 单细胞 RNA-seq 数据构建免疫细胞的低维状态空间，并以公开的 IFN-β 刺激 PBMC 数据训练条件变分自编码器（CVAE），预测扰动后的虚拟细胞状态。

## 项目问题

1. 如何从单细胞表达谱识别 PBMC 中的主要细胞类型？
2. 如何在低维状态空间中描述同一细胞类型内的连续状态？
3. 如何学习对照与 IFN-β 刺激之间的状态位移，并预测未观测细胞的扰动响应？

## 数据集

| 模块 | 数据集 | 用途 |
| --- | --- | --- |
| 状态空间 | 10x Genomics PBMC 3k | 质控、聚类、注释、状态空间 |
| 扰动响应 | Kang et al., 2018 PBMC IFN-β | 对照/刺激的条件状态位移与预测 |

PBMC 3k 来自 10x Genomics 的公开原始计数矩阵：<https://s3-us-west-2.amazonaws.com/10x.files/samples/cell/pbmc3k/pbmc3k_filtered_gene_bc_matrices.tar.gz>。Kang 数据在脚本中预留了本地输入接口，避免将不明来源的下载文件纳入分析。

## 目录

- `data/raw/`：原始数据，不纳入版本控制
- `data/processed/`：预处理后的 AnnData 对象
- `src/`：可运行分析脚本
- `results/figures/`：结果图
- `results/tables/`：结果表
- `outputs/`：最终交付文件，包括 PPT

## 快速运行

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/01_pbmc_state_space.py
.venv/bin/python src/02_ifnb_perturbation_prediction.py
.venv/bin/python src/03_train_cvae_ifnb.py
```

## 实验设计与 Benchmark

完整的问题定义、数据划分、深度模型、基线及生物学解释计划见 `EXPERIMENT_PLAN.md`。CVAE 训练时完全排除 `patient_1015`，以该供体的对照细胞生成 IFN-β 预测表达；基线为训练供体内同一细胞类型的平均状态位移。结果输出到 `results/tables/cvae_benchmark.csv`。

## 数字细胞原型系统

新增 `src/05_digital_cell_inference.py` 将 `.h5ad` 格式的单细胞表达矩阵转换为一张逐细胞结果表。它完成以下原型输出：

- 预测细胞类型：和 PBMC 参考细胞类型中心比较后得到最近类型；
- 状态读数：IFN 响应、细胞毒性和抗原呈递基因程序分数，以及 PCA 状态坐标；
- 潜在状态转移方向：按 IFN 响应分数给出“朝向更高或更低 IFN-β 响应状态”的方向提示。

运行示例：

```bash
.venv/bin/python src/05_digital_cell_inference.py --input data/raw/kang_2018.h5ad --output results/tables/digital_cell_inference_kang.csv
```

该脚本已在 Kang PBMC 输入文件上运行。输出文件每一行对应一个细胞，包含输入细胞编号、预测类型、状态分数、状态坐标和 IFN 响应方向。当前原型只覆盖 IFN-β 响应方向；基因敲除预测需要另行使用 Perturb-seq 数据训练和验证。

## 重要说明

本项目的扰动数据是 **IFN-β 细胞因子刺激**，并非 CRISPR 基因敲除。它用于验证数字细胞的“条件状态预测”能力。对基因敲除的预测会在汇报中作为可扩展方向说明，不能把刺激实验结果表述为基因敲除验证。
