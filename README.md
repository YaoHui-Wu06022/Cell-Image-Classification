# 细胞图片分类项目说明

这个项目用于细胞图片四分类训练与评估，当前包含三条模型线：

- 机器学习基线：`svm`、`logreg`、`random_forest`
- `ResNet50 pretrained fine-tune`
- `ViT-B/16 pretrained fine-tune`

当前整体约定如下：

- 训练主指标使用 `macro F1`
- 深度学习损失默认使用 `weighted cross-entropy`
- 图像按灰度读入，再复制成三通道输入模型
- 训练类别数只从 `dataset_train` 读取
- 独立测试集 `dataset_test` 的类别必须是训练集类别的子集
- 训练集内部先做 `8:2` 切分，`test_result` 对应这 `20%` 的结果
- 真正独立测试时，结果输出到 `independent_test_result`

## 项目结构

- `dataset_train/`
  训练集目录
- `dataset_test/`
  独立测试集目录
- `dataset_process/`
  数据审计、清洗、切分、打包、解包、压缩脚本
- `cell_pipeline/`
  训练与评估模块
- `output/jupyter-notebook/cell-image-classification-colab.ipynb`
  Colab 训练 Notebook
- `output/`
  训练与评估输出目录

## 推荐使用流程

### 1. 本地准备数据

先在本地运行 `dataset_process` 里的脚本完成数据打包：

- [pack_dataset_to_npz.py](E:/Pythonproject/细胞图片分类/dataset_process/pack_dataset_to_npz.py)
  打包 `dataset_train`，如存在 `dataset_test` 也会一起打包
- [unpack_npz_to_dataset.py](E:/Pythonproject/细胞图片分类/dataset_process/unpack_npz_to_dataset.py)
  把 `npz` 还原回数据集目录
- [audit_and_clean.py](E:/Pythonproject/细胞图片分类/dataset_process/audit_and_clean.py)
  审计并做硬清洗
- [split_preprocess.py](E:/Pythonproject/细胞图片分类/dataset_process/split_preprocess.py)
  生成训练集内部 `8:2` 切分清单
- [archive_output_folder.py](E:/Pythonproject/细胞图片分类/dataset_process/archive_output_folder.py)
  压缩输出目录，方便从 Colab 下载

### 2. 上传到 Colab

建议上传：

- `dataset_process/output/dataset_train_raw.npz`
- `dataset_process/output/dataset_test_raw.npz`
  如果当前不做独立测试，可以先不上传
- [cell-image-classification-colab.ipynb](E:/Pythonproject/细胞图片分类/output/jupyter-notebook/cell-image-classification-colab.ipynb)

### 3. 先跑训练集内部 8:2

在 Notebook 里：

- 先解包训练集
- 可选做审计和清洗
- 生成或复用 `train_val_manifest.csv`
- 训练 `ML / ResNet50 / ViT-B16`
- 查看各自 `test_result`

这里的 `test_result` 指的是训练集内部 `8:2` 切分里那 `20%` 的结果。

### 4. 再跑独立测试集

如果后面要评估 `dataset_test`：

- 启用 Notebook 里的独立测试开关
- 直接加载刚训练好的模型
- 输出到 `independent_test_result`

## dataset_process 说明

这个模块负责数据侧处理，默认面向：

- `dataset_train`
- `dataset_test`

主要功能：

- 审计坏图、重复图、低质量候选图
- 删除坏图与同类别 MD5 精确重复图
- 训练集内部 `8:2` 切分
- 原始图片打包为 `npz`
- 从 `npz` 无损还原回目录
- 压缩输出目录

主要输出文件包括：

- `audit_summary.json`
- `clean_actions.csv`
- `exact_duplicates.csv`
- `corrupted_images.csv`
- `low_quality_candidates.csv`
- `train_val_manifest.csv`
- `dataset_train_raw.npz`
- `dataset_test_raw.npz`

可直接导入的函数示例：

```python
from dataset_process import (
    audit_and_clean_dataset,
    audit_default_datasets,
    split_and_preprocess_dataset,
    pack_dataset_to_npz,
    pack_default_datasets,
    unpack_npz_to_dataset,
    unpack_default_datasets,
    archive_output_folder,
)
```

## cell_pipeline 说明

这个模块负责训练、评估和结果导出。

当前支持：

- 机器学习基线
- `ResNet50 pretrained fine-tune`
- `ViT-B/16 pretrained fine-tune`

默认特性：

- 统一导出混淆矩阵和分类报告
- 深度学习训练显示 `tqdm` 进度条
- ML 特征会自动缓存，重复运行可直接复用
- 训练和独立测试分开执行

最小调用示例：

```python
from pathlib import Path
from cell_pipeline import (
    ExperimentPaths,
    MLBaselineConfig,
    ResNetConfig,
    ViTConfig,
    run_ml_baselines,
    run_resnet_experiment,
    run_vit_experiment,
)

train_paths = ExperimentPaths(
    train_root=Path("/content/dataset_train"),
    manifest_csv=Path("/content/dataset_process/output/split_preprocess_train_colab/train_val_manifest.csv"),
    test_root=None,
    test_manifest_csv=None,
    output_dir=Path("/content/output"),
)
```

### 机器学习基线

```python
ml_result = run_ml_baselines(
    MLBaselineConfig(
        paths=train_paths,
        output_dir=Path("/content/output/ml_baseline"),
        image_size=128,
        model_name="svm",
    )
)
```

可选 `model_name`：

- `"svm"`
- `"logreg"`
- `"random_forest"`

### ResNet50

```python
resnet_result = run_resnet_experiment(
    ResNetConfig(
        paths=train_paths,
        output_dir=Path("/content/output/resnet50"),
        model_name="resnet50",
        image_size=224,
        in_chans=3,
        pretrained=True,
        batch_size=32,
        epochs=20,
    )
)
```

### ViT-B/16

```python
vit_result = run_vit_experiment(
    ViTConfig(
        paths=train_paths,
        output_dir=Path("/content/output/vit_b16"),
        model_name="vit_base_patch16_224",
        image_size=224,
        in_chans=3,
        pretrained=True,
        batch_size=32,
        epochs=20,
    )
)
```

### 已训练模型直接跑独立测试集

```python
from cell_pipeline import evaluate_saved_ml_model

summary = evaluate_saved_ml_model(
    paths=test_paths,
    model_path=Path("/content/output/ml_baseline/svm/model.pkl"),
    output_dir=Path("/content/output/ml_baseline/svm/independent_test_result"),
    image_size=128,
)
```

## 输出目录说明

深度学习模型目录通常是：

- `output/run_时间戳/resnet50/...`
- `output/run_时间戳/vit_b16/...`

机器学习基线目录通常是：

```text
output/run_时间戳/ml_baseline/
├─ _feature_cache/
│  ├─ train_<hash>.npz
│  ├─ val_<hash>.npz
│  └─ independent_test_<hash>.npz
├─ svm/
│  ├─ model.pkl
│  ├─ run_summary.json
│  ├─ test_result/
│  └─ independent_test_result/
└─ logreg/
   ├─ model.pkl
   ├─ run_summary.json
   ├─ test_result/
   └─ independent_test_result/
```

每个结果目录下都会输出：

- `confusion_matrix.png`
- `classification_report.txt`
- `confusion_matrix_raw.csv`
- `test_eval_results.csv`
- `metrics_summary.json`

额外文件：

- ML 会输出 `model.pkl`
- ResNet 和 ViT 会输出 `best_model.pt`
- ResNet 和 ViT 会输出 `training_history.csv`

## Colab 依赖

依赖清单在：

- [requirements_colab.txt](E:/Pythonproject/细胞图片分类/cell_pipeline/requirements_colab.txt)

如果你在 Colab 中手动安装，至少需要：

```python
!pip install numpy pandas scikit-learn scikit-image matplotlib seaborn pillow torch torchvision timm tqdm
```
