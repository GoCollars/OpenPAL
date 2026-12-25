# OpenPAL

**宠物与动物纵向数据开放标准** · [English](README.md) · [项目介绍](https://gocollars.github.io/openpal-zh.html) · [论文 (PDF)](docs/OpenPAL_v0.1.1_paper.pdf)

给定一段两秒的犬只运动数据，怎样查出它来自哪只狗、哪次采集？怎样确认这只狗没有同时出现在训练集和测试集？OpenPAL 把原始信号、标注、个体编号和文件来源保存在同一个数据包中。研究者可以先检查数据，再按任务定义生成训练样本。

## 安装

请使用 Python 3.11 或更高版本，在虚拟环境中安装 [OpenPAL](https://pypi.org/project/openpal/)。下面的命令包含 DogMove 示例所需的运动信号重采样工具。

```bash
python -m pip install "openpal[imu]==0.1.1"
openpal tasks
```

如果只处理音频或检查数据包，执行 `python -m pip install openpal` 即可。

## 先用合成数据跑通流程

已用 pip 安装的用户可以下载[示例脚本](examples/quickstart.py)，执行 `python quickstart.py`。也可以在仓库根目录使用 [uv](https://docs.astral.sh/uv/) 安装依赖并运行示例。

```bash
uv sync --locked --all-packages --all-extras
uv run --no-sync python examples/quickstart.py
uv run --no-sync openpal tasks
```

[示例程序](examples/quickstart.py) 在临时目录生成三段模拟音频，检查数据划分并读取第一条训练样本。看到 `Task check: PASS` 和形状为 `(1, 800)` 的数组，就说明这条流程已经跑通。最后一条命令会列出内置任务及对应的动物分组名单。

如需**从源码安装**，在新的虚拟环境中执行以下命令，一次安装四个本地包。

```bash
python -m pip install ./packages/openpal-core ./packages/openpal-etl ./packages/openpal-loader "./packages/openpal[imu]"
```

下文默认已激活虚拟环境。用 uv 时，在每条终端命令前加上 `uv run --no-sync` 即可。

## 用真实数据复现两个任务

请按数据集原有条款自行获取文件。每次转换都要指定一个尚不存在的输出目录。内置分组按动物个体划分，同一只动物只进入一个集合。

| 数据集 | 内置任务 | 训练 / 验证 / 测试 | 本次复现的训练样本 |
| --- | --- | --- | --- |
| [DogMove](https://doi.org/10.1016/j.dib.2022.107822) | `dog_behavior` · 七类犬只行为识别 | 27 / 9 / 9 只犬 | 16,461 个运动窗口 |
| [CatMeows](https://zenodo.org/records/4008297) | `cat_context` · 猫叫场景分类 | 13 / 4 / 4 只猫 | 218 段音频 |

### DogMove 犬只运动

把 `DogInfo.csv` 和 `DogMoveData_csv_format.zip` 放进 `raw/dogmove/`。上面的两种安装方式都包含重采样所需的 `imu` 依赖。

```bash
openpal build dogmove --raw raw/dogmove --out work/dogs --splits dogmove
openpal info work/dogs
openpal validate work/dogs --task dog_behavior --strict
```

验证通过后，在同一个 Python 环境里读取训练集。

```python
from openpal import load_dataset

train = load_dataset("work/dogs", "dog_behavior", "train")
window, label = train[0]
print(len(train), window.shape)  # 16461 (6, 96)
```

每条样本有六个通道，分别记录颈部的三轴加速度和三轴角速度。程序选取行为一致的两秒片段，重采样至 50 Hz，再截取中间 96 个采样点。归一化所需的均值和标准差只用训练集计算。

### CatMeows 猫叫音频

把原始 `dataset.zip` 放进 `raw/catmeows/`。本任务仅使用主数据集。

```bash
openpal build catmeows --raw raw/catmeows --out work/cats --splits catmeows
openpal validate work/cats --task cat_context --strict
```

```python
from openpal import load_dataset

train = load_dataset("work/cats", "cat_context", "train")
waveform, label = train[0]
print(len(train), waveform.shape)
```

音频保留原始时长。批量训练时，可以将同一批音频补齐到等长，也可以逐条读取。

## Gruen 猫活动记录

当前源码版只需要从 [Dryad](https://doi.org/10.5061/dryad.v1c16) 下载原版 `CatActivity.zip`，放在 `raw/gruen/`，保持压缩状态。已发布的 0.1.0 安装包仍需外部映射表。请在仓库根目录用新环境安装源码。

```bash
python -m pip install ./packages/openpal-core "./packages/openpal-etl[clinical]"
openpal build gruen --raw raw/gruen --out work/gruen
openpal validate work/gruen
```

适配器在内存中重建映射，不写出姓名、病历号和独立映射文件。输出含 95 个个体、96 次入组和 672 条日汇总。各组数量和关联依据见[转换说明](packages/openpal-etl/README.md#gruen)。

## 换用自己的数据和任务

- 运行 `openpal adapters` 查看支持的 18 种输入格式。[导入指南](packages/openpal-etl/README.md) 列出了所需文件和准备工作。目前提供完整训练样本读取示例的任务有上面两个。
- `--splits` 接受自定义 JSON 名单路径，`--task` 接受自定义 YAML 任务路径。可以从[内置定义](tasks/)开始修改。评估模型前请固定分组。
- 查看 `train.excluded_assets`，了解任务排除了哪些跨集合重复或标签冲突的记录。保存实验结果时，请同时记录数据版本标识和任务定义。
- 执行 `openpal merge work/dogs work/cats --out work/union.json`，再用 `openpal validate work/union.json` 一起检查两个数据包。合并清单只引用已有文件。这里的犬只运动与猫叫音频来自不同个体，不能配对训练。

## 组件与文档

| 安装包 | 用途 |
| --- | --- |
| [openpal](packages/openpal/) | 统一导入 `Package`、`build` 和 `load_dataset` |
| [openpal-core](packages/openpal-core/) | 检查数据包、列出任务、生成合并清单 |
| [openpal-etl](packages/openpal-etl/) | 转换源文件并记录来源 |
| [openpal-loader](packages/openpal-loader/) | 按任务生成带标签的 NumPy 数组 |

可选依赖 `imu`、`clinical` 和 `caprine` 分别用于运动信号重采样、临床数据导入和 MATLAB 时间表读取。`all` 包含全部可选 Python 依赖。

更多说明见[数据格式](docs/format.md)、[贡献指南](CONTRIBUTING.md)和[更新记录](CHANGELOG.md)。代码采用 [Apache-2.0](LICENSE) 许可。安装包不含原始数据。发表研究时请分别引用 [OpenPAL](CITATION.cff) 和使用的数据集。
