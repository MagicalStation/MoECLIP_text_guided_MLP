# MoECLIP · 频带专家注意力与文本引导路由

S1、S2 使用三频带注意力。见下方的 [S1 和 S2 运行方法](#s12)。

本仓库是研究代码 ba89f12 的可迁移版本。使用 VisA 训练，MVTec AD 测试。冻结 CLIP ViT-L/14@336px，实际输入为 518×518。在第 6、12、18、24 层分别融合高频和低频 LoRA 专家。T2、T3 和 T4 都根据当前位置与正常、异常文本原型的相似度生成文本条件，再由 MLP 决定两个专家的权重。

| 运行参数 | 训练目标 |
|---|---|
| T2 | 图像分类和像素分割。额外记录文本 BCE，但不把它加入总损失 |
| T3 | T2 主任务损失加 0.1 × 文本 BCE。用 14×14 区域的平均掩码监督异常文本概率，排除 CLS |
| T4 | 将正常、异常两个概率直接拼接到视觉特征，关闭额外语义监督 |
| T7-A | 使用八个人工属性的 Softmax 权重直接引导双专家，关闭类别先验和额外语义监督 |

四组的温度均为 0.07。推理需要产品类别，真实异常标签和掩码只用于评估。仓库含数据划分清单和分词器，不含图片、模型权重、训练结果或缓存。

<a id="s12"></a>
## S1 和 S2 运行方法

| 设置 | 每层专家，顺序与诊断输出一致 | 研究问题 |
|---|---|---|
| S1 | band1、band2、high | 将原四段中的两段高频在 FFT 域合并后，图像级表现如何变化？ |
| S2 | original、band1、band2、high | 加入原图主干专家能否改善图像级表现，同时保留像素级表现？ |

以 518×518 图像的方形频率半径 `max(abs(fx), abs(fy))` 划分。第一段小于 0.05，第二段从 0.05 到小于 0.10，第三段从 0.10 到 0.50，单位为 cycles/pixel。第二、三段的有符号逆变换结果加 0.5 后输入冻结 ViT。第三段由整段频谱一次逆变换得到，不能直接相加两个频带的 ViT 特征。518 点网格上没有恰好等于 0.10 的频点。

S2 的 original 在第 6、12、18、24 层直接读取当前 block 输出，包含 CLS 和 patch。深层特征包含之前 MoE 的影响。original 有独立可训练的 LoRA，与三个频带专家共享同一次 softmax，无需额外跑一遍 ViT。两组均以当前主干为 Q、专家输出为 K/V，单头 Q/K 为 64 维，V 为原始 1024 维。所有专家都参与，融合前将注意力输出范数对齐到主干，再按主干 0.9 和专家 0.1 加权。两组均关闭文本路由、balance、ETF 和额外语义监督。任务本身保留 CLIP 图文匹配。

默认在 VisA 上训练 20 轮，随后逐轮在 MVTec AD 测试。学习率 5e-5，seed 111，训练和测试 batch 分别为 2 和 8，LoRA rank 8、alpha 16，A 和 B 都可训练。可通过 `EPOCHS`、`SEED`、`TRAIN_BATCH_SIZE` 和 `TEST_BATCH_SIZE` 覆盖。S2 多一个专家，比较时应考虑增加的参数量。

### 已有双频带和四频带缓存的 XJTLU HPC

在仓库根目录执行以下命令，默认申请一张 gpua800，两个数组任务依次运行。脚本自动查找原 HPC 的数据、moeclip 环境和两套缓存。在没有显式配置且没有本地三频带缓存目录时，复用四频带的 band1、band2 和双频带的 high。

```bash
sbatch --array=1-2%1 slurm/s12.sbatch
```

也可单独提交，避免与数组任务重复提交。

```bash
sbatch --job-name=fft_S1 slurm/s12.sbatch S1
sbatch --job-name=fft_S2 slurm/s12.sbatch S2
```

### 新平台

完成下文第 1 至 3 步。在 GPU 节点执行以下命令即可，两组共用一份新缓存，缓存本身约 140 GiB。预留额外空间存放数据、权重和日志。只运行 S1/S2 时可以跳过后面的双频带缓存和 T 系列命令。

```bash
export MOE_SERVER_NAME=LabGPU  # 改为平台固定名称
export MOE_DATA=/path/to/datasets
export THREEBAND_CACHE="$PWD/cache/threeband_005_010"
bash run.sh check
bash run.sh cache3
python tests/check_s12.py --cache
bash run.sh S1
bash run.sh S2
```

在其他 Slurm 集群，先按实际集群修改脚本的分区、QoS、GPU 和时限。可用 `export MOECLIP_ENV="$CONDA_PREFIX"` 指定已激活的 Python 环境目录。保留上面的数据和缓存环境变量，使用以下命令替代直接运行缓存和训练的命令。

```bash
cache_job=$(sbatch --parsable slurm/s12.sbatch cache3)
sbatch --dependency=afterok:${cache_job%%;*} --array=1-2%1 slurm/s12.sbatch
```

已有两套缓存时，可以取消设置 `THREEBAND_CACHE`，分别指定 `FREQUENCY_CACHE` 为截止值 0.10 的双频带目录、`FOURBAND_CACHE` 为分界点 0.05、0.10、0.20 的四频带目录。每个目录应含 config.json 或唯一配置子目录。脚本校验缓存配置、样本路径和图像哈希。测试已有 checkpoint 时需使用训练时的缓存配置，原生三频带与组合缓存的配置 ID 不同。

### 检查与结果

- `python tests/check_s12.py` 在 CPU 用简化主干检查频带重建、四层专家输入、梯度、诊断和 checkpoint 兼容性。`--cache` 额外核对两个数据集的完整索引并各读取一个真实样本。
- 作业输出为 `fft_s12_<jobid>.out` 和 `.err`。训练目录为 `ckpt/S1_seed*/train_VisA_test_MVTec/` 或 `ckpt/S2_seed*/train_VisA_test_MVTec/`。每轮的图像和像素 AUROC、AP 写入对应服务器的结果表。
- `expert_diagnostics/` 保存注意力权重、熵、专家范数与余弦相似度。全专家模式下选择率固定为 100%，比较使用情况请看平均权重和 Top-1 占比。`route_discrimination/` 包含 [同类同位置路由区分度](ROUTE_AUDIT.md)，掩码仅用于测试后统计。

## 1. 准备环境

建议 Linux、单张 NVIDIA GPU、Python 3.10。建议预留 24 GiB 显存及至少 150 GiB 持久化空间，另为完整数据集下载和解压留空间。以下命令从仓库根目录执行。私有仓库需先获得访问权。

```bash
git clone https://github.com/MagicalStation/MoECLIP_text_guided_MLP.git
cd MoECLIP_text_guided_MLP
conda create -n moeclip python=3.10 -y
conda activate moeclip
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

在 GPU 计算节点上确认最后一项为 True。原环境使用 CUDA 12.1 版 PyTorch。平台调度器用户先申请 GPU，在作业脚本里激活环境并进入仓库根目录，再执行下文的缓存、训练或测试命令。

## 2. 下载预训练 checkpoint

使用 [OpenAI CLIP 官方权重清单](https://github.com/openai/CLIP/blob/main/clip/clip.py) 中的 ViT-L/14@336px。文件约 891 MiB。不要换成普通 ViT-L/14。

```bash
curl -fL --retry 3 -C - -o model/ViT-L-14-336px.pt https://openaipublic.azureedge.net/clip/models/3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt
sha256sum -c weight.sha256
```

无法联网时，在其他机器下载后按相同文件名放入 model/ 并校验。这个文件是冻结主干。各版本的训练权重由第 5 步生成，未发布独立下载地址。如果已收到项目方提供的 moe_epoch_20.pth，可在准备好匹配的缓存后直接执行第 6 步。

## 3. 下载和摆放数据集

- [VisA 官方说明](https://github.com/amazon-science/spot-diff) · [VisA 原始归档](https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar)。保留原始 Data/Images 和 Data/Masks 结构，无需执行官方重划分脚本。
- [MVTec AD 官方下载页](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)。按页面要求下载原版 MVTec AD 全部 15 类，保留 test 和 ground_truth 目录。请遵守数据提供方的使用条件。

```bash
mkdir -p data/VisA_20220922 data/mvtec_anomaly_detection
curl -fL --retry 3 -C - -o VisA_20220922.tar https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar
tar -xf VisA_20220922.tar -C data/VisA_20220922
# 按实际下载文件名替换下一行的归档路径
tar -xf /path/to/mvtec_anomaly_detection.tar.xz -C data/mvtec_anomaly_detection
```

以最终路径为准。如果归档多包了一层同名目录，调整层级或创建软链接。已有数据时可设置环境变量，指向包含两个数据集目录的父目录。

```text
data/
  VisA_20220922/candle/Data/Images/Normal/0790.JPG
  VisA_20220922/candle/Data/Masks/Anomaly/000.png
  mvtec_anomaly_detection/grid/test/glue/010.png
  mvtec_anomaly_detection/grid/ground_truth/glue/010_mask.png
```

```bash
# 数据位于其他磁盘时再启用
# export MOE_DATA=/mnt/datasets
bash run.sh check
```

检查覆盖权重 SHA-256、6,345 个数据文件和路由模块 CPU 测试。实际使用 2,162 张 VisA 训练图和 1,725 张 MVTec 测试图，依照 dataset/metadata 下的 full-shot.jsonl。缺失文件先检查大小写和目录层级，完整清单见 data-files.txt。

如果已通过其他途径收到配套的 moeclip-assets.tar，可在仓库根目录解压该文件替代以上两项下载，再运行检查。

## 4. 生成离线缓存（只做一次）

```bash
bash run.sh cache
```

调用 tools/cache_frequency_features.py。先缩放 RGB，再按固定 0.1 cycles/pixel 方形掩码分频，用冻结 ViT 提取四层特征。缓存约 94 GiB。等待 FREQUENCY_CACHE_COMPLETE，确认两个数据集均完成后再训练。中断后可重新执行。需要换盘时，在缓存、训练和测试前保持相同的 FREQUENCY_CACHE 环境变量，例如 export FREQUENCY_CACHE=/mnt/work/frequency_views。复用现有缓存时可直接指向含 config.json 的配置子目录。不要混用自适应或四频缓存。

## 5. 训练并自动测试

```bash
# 可选，先用一个完整 epoch 验证流程
EPOCHS=1 bash run.sh T2
# 正式实验，可分别提交到两个 GPU 作业
bash run.sh T2
bash run.sh T3
bash run.sh T4
bash run.sh T7-A
```

run.sh 按顺序运行 train.py 和 test.py，每次创建独立的 ckpt/ 实验目录。默认 20 轮、Seed 111、Adam 学习率 5e-5、训练 batch 2、测试 batch 8、LoRA rank 8，A/B 均可训练，Balance 和 ETF 系数为零。显存不足时可设置 TRAIN_BATCH_SIZE=1 TEST_BATCH_SIZE=2，比较结果时记录变更。

在 ckpt/对应实验/train_VisA_test_MVTec/ 下查看 moe_epoch_*.pth、loss_components.jsonl、test.log 和 expert_diagnostics/。脚本逐轮测试，主对比建议统一取第 20 轮。不同平台数值可能略有差异。

### T7-A 人工属性实验

[八个英文提示词](t7a/manual.py) 覆盖平滑、渐变、色差、形状、纹理、边缘、划痕和颗粒。冻结 CLIP 编码得到 8×768 的单位向量。在第 6、12、18、24 层，将每个 token 投影至 768 维并归一化，余弦相似度除以 0.07 后做 Softmax。把八个权重与 1024 维视觉特征拼接，交给 1032 → 256 → 2 的 MLP 学习高低频权重。没有固定的高低频属性分组，不需要 Qwen。

先按第 1 至 4 节准备环境、权重、数据与缓存。以下命令在仓库根目录、已激活的训练环境下执行。

```bash
bash t7a/run.sh check  # CPU 随机原型、梯度和独立副本入口检查
EPOCHS=1 bash run.sh T7-A  # 可选的真实 GPU 试跑
# 完整实验可直接运行 bash run.sh T7-A，或在西浦使用以下 Slurm 脚本
sbatch t7a/train.sbatch
```

其他集群需调整分区和 QoS。每次运行在 ckpt/T7-A_* 下保存 bank_8.json、embeddings_8.pt、source/ 独立训练副本和 train_VisA_test_MVTec/。使用独立副本是为了隔离八属性分支。请保存同一次实验的原型文件和 checkpoint。结果自动记录到根目录的分服务器 CSV。下节的两原型复测命令不适用于 T7-A。

## 6. 仅测试已有的动态文本 checkpoint

```bash
mkdir -p results/eval
python test.py --dynamic_text --routing_type text_mlp --router_hidden_dim 256 \
  --frequency_cache "${FREQUENCY_CACHE:-cache/frequency_views}" \
  --model_name ViT-L-14-336 --img_size 518 --moe_r 8 --moe_lora_alpha 16 \
  --moe_num_experts 2 --moe_top_k 2 --moe_layers 5,11,17,23 \
  --attention_mass_threshold 1.0 --image_adapt_weight 0.1 --seg_proj_sharing_strategy shared \
  --seed 111 --dataset MVTec --batch_size 8 --save_path results/eval \
  --checkpoint /path/to/moe_epoch_20.pth
```

替换最后一行的文件路径。模型会验证架构、频域缓存 ID 与文本原型策略。遇到不匹配时使用生成该权重的代码、权重和缓存配置，不要跳过校验。旧拼接版和 Attention 版不适用此命令。

## 跨服务器实验结果

### 西浦历史实验对比

[完整结果表](result_sheets/results_XJTLU-HPC.csv) 首次回填了 8 组实验，每组 20 轮，共 160 条记录。下表固定取第 20 轮，随机种子为 111，学习率为 0.00005。四项指标均为百分数，越高越好。请在相同训练和测试方向内比较。

| 训练 → 测试 | 方法 | Pixel AUROC | Pixel AP | Image AUROC | Image AP |
|---|---|---:|---:|---:|---:|
| VisA → MVTec | Original Top2 | 91.29 | 45.08 | 92.69 | 96.35 |
| VisA → MVTec | Single expert | 91.72 | 45.02 | 93.87 | 96.92 |
| VisA → MVTec | FFT attention | 91.75 | 45.93 | 92.64 | 96.40 |
| VisA → MVTec | T0 concat | 91.38 | 44.44 | 91.36 | 95.85 |
| VisA → MVTec | Visual MLP | 90.89 | 45.28 | 90.94 | 95.56 |
| VisA → MVTec | T2 dynamic | 91.55 | 45.37 | 91.28 | 95.31 |
| VisA → MVTec | T3 supervised dynamic | 91.31 | 44.41 | 90.88 | 95.18 |
| MVTec → VisA | Original Top2 | 94.67 | 23.77 | 82.36 | 85.02 |

这张摘要表只展示首次回填的实验。后续测试自动更新各服务器的 CSV，README 摘要保持不变。

### 设置服务器名称

每台服务器在仓库根目录设置一次固定名称。同一集群的所有计算节点共用该名称。西浦已使用 XJTLU-HPC，另一台可执行

```bash
echo LAB-B > .moe-server
```

该文件已被 Git 忽略。名称按 MOE_SERVER_NAME 环境变量、.moe-server、SLURM_CLUSTER_NAME、主机名依次选取。名称以英文字母或数字开头，可包含点、下划线、短横线。

西浦写入 `result_sheets/results_XJTLU-HPC.csv`。按上面的示例配置后，另一台服务器首次完成测试时会创建 `result_sheets/results_LAB-B.csv`。无需提前创建空表。

### 自动记录与去重

[记录代码](result_sheet.py) 使用文件锁协调同一服务器上的并发写入。`test.py` 每测完一个 checkpoint 就在 result_sheets/results_<服务器名>.csv 末尾追加一行，首次写入自动建表。只训练不会写入。四项指标为类别平均值，单位为百分数。筛选 epoch=20 可比较固定轮次。训练参数取自 checkpoint 同目录 train.log，空白表示未记录或不适用。每次训练使用独立输出目录，也可设置 MOE_RUN_ID 区分实验。完全相同的行不重复写入，指标有变化则保留新行。

### 手动同步到 GitHub

测试程序只写本地结果表。实验结束后在仓库根目录手动同步。每台机器只提交自己的 CSV，在干净的 main 分支执行以下命令。没有新结果时只需 git pull --ff-only。

```bash
sheet="result_sheets/results_$(python -c 'from result_sheet import server_name; print(server_name())').csv"
git add -- "$sheet"
git commit -m "Update $sheet" -- "$sheet"
git pull --rebase origin main
git push origin main
```

若另一台机器刚刚推送导致 push 被拒绝，再执行最后两条命令。请勿强制推送。历史记录覆盖多个模型版本，当前 run.sh 提供 T2、T3、T4 和 T7-A。
