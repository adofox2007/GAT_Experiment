# GAT 工程实践实验

## 1. 项目简介

本项目基于 PyTorch 基础张量运算手动实现单头及多头图注意力网络（GAT），并使用 DGL GATConv 作为参考实现，验证注意力计算、邻域 Softmax、消息聚合及梯度传播的正确性。

在 Cora 数据集上构建两层 GAT 节点分类模型，完成去注意力机制及不同注意力头数的消融实验。

## 2. 实验环境

- Windows
- Python 3.10.20
- PyTorch 2.5.1+cpu
- DGL 1.1.2
- NumPy 2.0.1
- SciPy 1.15.3
- Pandas 2.3.3
- Matplotlib 3.10.9
- CPU 单线程

完整环境见 `results/environment.txt`。

## 3. 项目结构

- `src/`：单头、多头 GAT 及节点分类模型。
- `experiments/`：参考基线、正确性验证、数据加载、训练、消融及可视化脚本。
- `tests/`：自动化测试。
- `data/`：数据来源及获取说明。
- `results/`：实验日志、训练记录、统计表格及可视化图片。
- `report/`：实验报告。
- `requirements.txt`：主要依赖版本。
- `run_all.py`：一键实验运行入口。

## 4. 环境安装

使用 Python 3.10 创建并激活虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 5. 数据集

使用 Planetoid 格式的 Cora 数据集，包含2708个节点、1433维输入特征和7个类别。

采用标准公开划分：

- 训练节点：140。
- 验证节点：500。
- 测试节点：1000。

数据来源：https://github.com/kimiyoung/planetoid/tree/master/data

数据获取方式见 `data/README.md`，实际数据统计和文件 SHA256 校验值见 `results/tables/cora_dataset_info.json`。

## 6. 实验运行

参考基线：

```powershell
python -m experiments.run_baseline
```

手动单头 GAT：

```powershell
python -m experiments.run_manual
```

手动多头 GAT：

```powershell
python -m experiments.run_multihead
```

自动化测试：

```powershell
python -m pytest tests/ -v -s
```

数据准备：

```powershell
python -m experiments.prepare_cora
```

单次节点分类训练：

```powershell
python -m experiments.train_cora --heads 8 --seed 42
```

全部消融实验：

```powershell
python -m experiments.run_ablation
```

生成可视化：

```powershell
python -m experiments.visualize
```

一键运行：

```powershell
python run_all.py
```

消融脚本会复用配置匹配的已完成训练记录。若需要从头复现全部训练，可在独立项目副本中移除该副本的 `results/training/` 后执行。

## 7. 实验结果

28项自动化测试全部通过，覆盖随机图、孤立节点、自环、重复边、空图、数值稳定性、多头聚合、非法输入和梯度一致性等情况。

人工构造样例中，手动实现与 DGL 参考实现的最大输出误差和注意力误差均为0。

梯度一致性测试中的最大绝对误差约为9.31e-9。

Cora 数据集消融实验采用三个随机种子：42、123、2026，共完成15次正式训练。

| 模型 | 平均测试准确率 | 标准差（百分点） |
|---|---:|---:|
| GAT-1 | 79.00% | 0.75 |
| GAT-2 | 81.60% | 1.37 |
| GAT-4 | 80.47% | 1.53 |
| GAT-8 | 80.67% | 1.80 |
| Uniform-8 | 80.73% | 0.80 |

本次实验中，双头 GAT 取得最高平均测试准确率。完整八头 GAT 与均匀邻域聚合模型表现接近，可学习注意力未带来稳定的准确率提升。

详细实验数据见 `results/tables/`。

## 8. 实验报告

实验实现与验证报告通过实验平台提交。
详细实验结果、训练记录、测试日志及可视化图片见 results/ 目录。

## 9. 参考资料

- Veličković et al. Graph Attention Networks. ICLR, 2018.
- Yang et al. Revisiting Semi-Supervised Learning with Graph Embeddings. ICML, 2016.
- DGL 官方文档：https://www.dgl.ai/
- Planetoid 数据仓库：https://github.com/kimiyoung/planetoid

## 10. 工具使用说明

本实验使用 ChatGPT 辅助理解算法、提供实现代码、排查错误和整理实验报告。实验环境配置、代码文件创建、程序运行及实验验证均在本地 PyCharm 环境中手动完成，实验数据来源于实际运行。