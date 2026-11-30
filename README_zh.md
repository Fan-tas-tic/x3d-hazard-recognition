# 基于X3D-S的泥石流与山洪视频识别

[English](README.md) | [简体中文](README_zh.md)

本目录提供论文 **Recognition of debris flows and flash floods in multi-source videos for rapid hazard monitoring** 对应的代码和训练后模型权重。

内容包括X3D-S训练、片段级评价和连续视频推理代码，两份训练后权重，训练与推理参数，以及视频案例的来源链接。不包含原研究视频文件、完整数据集来源清单或划分清单。运行训练和评价命令时，需要自行准备视频及相应CSV清单。

## 目录内容

- `scripts/train_x3d_s.py`：模型训练与现场微调。
- `scripts/check_dataloader.py`：视频读取、抽帧及数据加载检查。
- `scripts/model.py`：基于MMAction2的X3D-S模型定义及权重加载。
- `scripts/common.py`：分类评价指标与通用函数。
- `scripts/evaluate.py`：根据用户提供的清单开展片段级评价。
- `scripts/infer.py`：连续视频推理、因果EWMA平滑和危险流门控分类，结果输出为CSV。
- `configs/`：训练参数及连续推理的参考参数。
- `weights/`：主模型、蒋家沟现场微调模型、权重校验信息及权重许可证。
- `data/templates/video_list_template.csv`：仅含字段表头的视频清单模板，供填写自己的数据。
- `data/video_cases/video_case_metadata.csv`：6个前锋接近案例、4个复杂案例和2个正常溪流对照的元数据，包含相对于本地源文件的时间范围及来源页面状态。

脚本输出数值结果；本目录不包含图件生成代码。

## 运行环境

本地兼容性检查使用的环境为：Python 3.8.20、PyTorch 1.13.1+cu117、torchvision 0.14.1+cu117、MMCV 2.1.0、MMEngine 0.10.7、MMAction2 1.2.0、Decord 0.6.0及NumPy 1.24.4。`requirements.txt`记录依赖版本，不会自动选择CUDA安装包或MMCV二进制版本。请先安装相互匹配的PyTorch/CUDA和MMCV，再安装MMAction2相关依赖，具体参见[MMAction2官方安装说明](https://mmaction2.readthedocs.io/en/latest/get_started/installation.html)。

提供的权重对应MMAction2实现的X3D-S。

## 连续视频推理

在项目根目录运行：

```bash
python scripts/infer.py --video /path/to/clip.mp4 --checkpoint weights/x3d_s_main.pth --output outputs/response.csv --window-sec 2 --stride-sec 1 --num-frames 16 --image-size 224 --alpha 0.4 --threshold 0.5
```

分析蒋家沟现场微调后的响应时，将权重改为`weights/x3d_s_jiangjia_ravine.pth`。支持通过`--device cpu`使用CPU；默认在CUDA可用时使用CUDA。仅运行推理不需要重新训练，也不需要数据集划分CSV。

类别顺序为`debris_flow`（0，泥石流）、`flood`（1，山洪）和`normal`（2，正常溪流）。每个完整窗口长2 s，均匀抽取16帧，窗口每次向前移动1 s。输入采用RGB格式，通过双线性插值缩放至224 × 224像素。RGB归一化参数按0–255尺度表示时，均值为114.75，标准差为57.38。

三类概率分别进行因果EWMA平滑，系数为0.4，以首个窗口的概率初始化。事件响应为平滑后的泥石流与山洪概率之和。该和低于0.5时，窗口标记为正常溪流；否则在泥石流与山洪中选择平滑概率较大的类别，两者相等时选择泥石流。输出CSV包含原始三类概率、原始危险流概率、平滑事件响应及门控后的窗口标签。这些步骤完成数值后处理，不绘制曲线或分类色带。

时间坐标取窗口结束时刻，首个完整窗口结束于2 s。达到参考阈值的时刻不进行插值。对照某段录像时，需要使用相同的视频版本、裁剪范围、播放速度和截取起点。不同文件分别独立处理；该单文件命令不处理录像片段拼接、钟表时间对齐或选帧。0.5是论文使用的参考水平，不是经过现场校准的业务报警阈值。

## 用户数据的CSV格式

参照`data/templates/video_list_template.csv`中的表头，填写自己的记录：

| 字段 | 含义 |
|---|---|
| video_id | 视频片段标识符 |
| parent_video_id | 来源标识符，随数据加载批次返回 |
| event_type | `debris_flow`（泥石流）、`flood`（山洪）或 `normal`（正常溪流） |
| clip_path | 视频绝对路径，或相对于视频根目录的路径 |

训练、验证和测试数据分别使用独立CSV文件。使用相对路径时，可通过 `--video-root` 指定视频根目录，也可设置环境变量 `X3D_VIDEO_ROOT`（PowerShell 示例为 `$env:X3D_VIDEO_ROOT = "D:/videos"`）。命令行参数优先。各CSV文件指定相应子集的成员。模板仅包含所需字段名称，不含原研究数据记录。

## 片段级评价

```bash
python scripts/evaluate.py --csv /path/to/your_test.csv --video-root /path/to/videos --checkpoint weights/x3d_s_main.pth --output outputs/metrics.json
```

片段级评价从每个片段中心取一个2 s窗口，按原始三类概率的最大值确定类别。连续视频的窗口标签采用前述平滑门控规则。

## 训练与现场微调

训练主模型时，请另行获取MMAction2的Kinetics-400初始化权重：`x3d_s_13x6x1_facebook-kinetics400-rgb_20201027-623825a0.pth`。训练脚本需要 CUDA。现场微调时通过 `--init-checkpoint` 传入完整主模型权重即可。

```bash
python scripts/train_x3d_s.py --train-csv /path/to/your_train.csv --val-csv /path/to/your_val.csv --test-csv /path/to/your_test.csv --video-root /path/to/videos --pretrained /path/to/kinetics400.pth --epochs 20 --batch-size 8 --num-workers 0
python scripts/train_x3d_s.py --train-csv /path/to/your_site_train.csv --val-csv /path/to/your_site_val.csv --test-csv /path/to/your_test.csv --video-root /path/to/videos --init-checkpoint weights/x3d_s_main.pth --epochs 8 --batch-size 8 --num-workers 0
```

两条命令的默认输出目录分别为 `outputs/main/` 和 `outputs/jiangjia_ravine/`。可通过 `--output-dir` 为其他运行指定目录，也可单独指定各输出文件的路径。

训练参数记录于`configs/training_main.json`和`configs/training_jiangjia_ravine.json`。这些 JSON 记录研究所用设置，脚本从命令行接收参数。为便于本地运行，示例使用 `--num-workers 0`，研究配置记录的是 8 个加载进程。默认设置保留原实现：按固定随机种子为每个片段选择训练窗口、类别均衡采样、无类别权重的交叉熵损失、AdamW优化器、分类头与骨干网络学习率分别为1e-4和1e-5，权重衰减为1e-4。提供的主模型权重选自第15轮，现场微调权重选自第7轮。数据加载检查同样需要用户提供CSV：

```bash
python scripts/check_dataloader.py --csv /path/to/your_train.csv --video-root /path/to/videos --split train --max-batches 1
```

## 视频案例

12个视频案例的来源信息及相对于本地源文件的截取范围，见[视频案例与来源说明](data/video_cases/VIDEO_CASES.md)和`data/video_cases/video_case_metadata.csv`，包括论文展示的6个前锋接近案例、4个复杂山洪案例和2个正常溪流对照。

## 依赖与致谢

本实现使用[MMAction2](https://github.com/open-mmlab/mmaction2)、[MMCV](https://github.com/open-mmlab/mmcv)、[MMEngine](https://github.com/open-mmlab/mmengine)、PyTorch及Decord。X3D-S使用MMAction2的Kinetics-400权重`x3d_s_13x6x1_facebook-kinetics400-rgb_20201027-623825a0.pth`初始化，该权重可通过[MMAction2的X3D模型文档](https://github.com/open-mmlab/mmaction2/tree/v1.2.0/configs/recognition/x3d)获取。本目录不包含该初始化预训练权重或框架源码。

第三方视频文件不随本仓库重新分发，其来源记录在视频案例资料中。上游组件仍受各自原有许可证约束。

## 引用

请按 [CITATION.cff](CITATION.cff) 中的作者名单和题名引用配套稿件。

## 许可

- **项目脚本**：`scripts/` 中的 Python 脚本采用 [PolyForm Noncommercial License 1.0.0](scripts/LICENSE)。
- **模型权重**：`weights/x3d_s_main.pth` 和 `weights/x3d_s_jiangjia_ravine.pth` 采用 [CC BY-NC 4.0](weights/LICENSE)。
- **外部依赖与素材**：[MMAction2](https://github.com/open-mmlab/mmaction2/blob/v1.2.0/LICENSE) 是采用 Apache-2.0 的外部依赖。其他依赖、上游预训练权重和第三方视频按各自条款使用。
