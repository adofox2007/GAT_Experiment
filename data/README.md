# Cora 数据集说明

本实验使用 Planetoid 作者公开提供的预处理 Cora 数据集。

来源：https://github.com/kimiyoung/planetoid/tree/master/data

## 数据获取

在项目根目录使用 PowerShell 执行：

```powershell
New-Item -ItemType Directory -Force data/planetoid

$base = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data"

foreach ($name in @("x","tx","allx","y","ty","ally","graph","test.index")) {
    $file = "ind.cora.$name"
    curl.exe -L --fail --retry 2 "$base/$file" -o "data/planetoid/$file"
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed: $file"
    }
}
```

## 数据预处理

- 恢复测试节点索引顺序。
- 对节点特征进行行归一化。
- 构建双向边并去除重复边。
- 为每个节点保留一个自环。
- 使用标准公开训练、验证和测试划分。

## 数据版本

使用 Planetoid 仓库提供的 Cora 数据文件。各文件的实际 SHA256 校验值保存在 `results/tables/cora_dataset_info.json` 中。

## 数据许可

原始数据由上游仓库公开提供，目前尚未确认独立的数据再分发许可。本项目仅用于课程实验与学术学习，不重新分发原始数据文件。

## 引用

Yang, Z., Cohen, W. W., and Salakhutdinov, R. Revisiting Semi-Supervised Learning with Graph Embeddings. ICML, 2016.