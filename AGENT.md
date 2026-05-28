# AGENT.md

## Objective

在当前 MATLAB 官方 modulation classification example 同目录下，添加一套独立代码，用于完成 **C(4,2)=6 类双用户 NOMA-like 混合调制识别任务**。

不要破坏或重写原始 example 文件。优先复用已有 helper function，例如原始信号生成、frame 生成、信道处理、网络结构定义相关函数。新增代码应当能与原 example 并存。

训练由用户手动启动，Codex 不需要执行训练、不需要生成大型数据集、不需要运行长时间实验。

---

## Target Task

使用四种数字调制方式：

```matlab
baseModTypes = categorical(["BPSK", "QPSK", "8PSK", "16QAM"]);
```

构造不重复两两混合组合：

```matlab
mixedPairs = [
    "BPSK" "QPSK"
    "BPSK" "8PSK"
    "BPSK" "16QAM"
    "QPSK" "8PSK"
    "QPSK" "16QAM"
    "8PSK" "16QAM"
];
```

每个样本由两个不同调制方式的信号按功率域叠加得到：

```matlab
sig1 = sig1 / rms(sig1);
sig2 = sig2 / rms(sig2);

rxMix = sqrt(alpha) * sig1 + sqrt(1-alpha) * sig2;
rxMix = awgn(rxMix, SNR, "measured");
```

基础参数默认使用：

```matlab
frameLength = 1024;
samplesPerSymbol = 8;
alpha = 0.8;
SNR = 30;
numFramesPerClass = 3000;
trainRatio = 0.70;
validationRatio = 0.15;
testRatio = 0.15;
```

第一版固定顺序，不随机交换强弱用户。例如 `"BPSK"+"QPSK"` 始终表示 BPSK 为 `sqrt(alpha)` 分量，QPSK 为 `sqrt(1-alpha)` 分量。这样可以降低基础任务难度。

---

## Files to Add

新增以下文件，文件名可按实际工程风格微调，但功能要保持清晰。

```text
generateMixedModDataset.m
helperMixedModClassFrameGenerator.m
trainMixedModClassifier.m
README_MixedMod.md
```

不要覆盖原始 example 的主脚本或 helper function。

---

## Dataset Generation

`generateMixedModDataset.m` 应该负责生成混合调制数据集，并保存为 `.mat` 文件，例如：

```text
mixedModDataset_C4_2.mat
```

保存内容至少包括：

```matlab
XTrain
YTrain
XValidation
YValidation
XTest
YTest
mixedPairs
baseModTypes
alpha
SNR
frameLength
samplesPerSymbol
```

`X*` 的格式应与原官方 CNN 输入格式兼容。如果原 example 使用 `[real(rx), imag(rx)]` 或类似 I/Q frame 格式，应保持一致。

`Y*` 应为 categorical 标签，类别为：

```matlab
categorical([
    "BPSK+QPSK"
    "BPSK+8PSK"
    "BPSK+16QAM"
    "QPSK+8PSK"
    "QPSK+16QAM"
    "8PSK+16QAM"
])
```

`helperMixedModClassFrameGenerator.m` 应负责生成单个混合 frame。它可以调用或复用原有 `helperModClassFrameGenerator`，但要注意原函数通常只生成单调制信号。如果复用困难，可以在该 helper 内部调用原 example 中已有的调制器对象或信号生成逻辑。

该 helper 的推荐接口为：

```matlab
function rxInput = helperMixedModClassFrameGenerator(modType1, modType2, cfg)
```

其中 `cfg` 至少包含：

```matlab
cfg.FrameLength
cfg.SamplesPerSymbol
cfg.Alpha
cfg.SNR
```

内部流程为：

1. 生成 `modType1` 对应的单用户 frame。
2. 生成 `modType2` 对应的单用户 frame。
3. 对两个信号分别做 `rms` 功率归一化。
4. 按 `alpha` 做功率域叠加。
5. 加 AWGN。
6. 转换为与官方 CNN 兼容的 I/Q 输入格式。

---

## Network Training Code

`trainMixedModClassifier.m` 负责加载 `mixedModDataset_C4_2.mat`，构建或复用官方 CNN，然后训练 6 类混合调制分类器。

如果原 example 中已有 CNN layer 定义，应优先复制并最小修改，不要重新设计复杂网络。核心修改是把输出类别数改为 6：

```matlab
numClasses = 6;
```

最终分类层应对应 6 类 categorical label。

推荐训练参数：

```matlab
options = trainingOptions("adam", ...
    MaxEpochs = 15, ...
    MiniBatchSize = 128, ...
    InitialLearnRate = 1e-3, ...
    Shuffle = "every-epoch", ...
    ValidationData = {XValidation, YValidation}, ...
    ValidationFrequency = 50, ...
    Plots = "training-progress", ...
    Verbose = true, ...
    ExecutionEnvironment = "auto");
```

训练脚本中可以包含以下代码，但不要自动运行训练之外的长流程：

```matlab
trainedMixedNet = trainNetwork(XTrain, YTrain, layers, options);
```

训练完成后保存模型：

```matlab
save("trainedMixedModNet_C4_2.mat", "trainedMixedNet", "mixedPairs", "baseModTypes", "alpha", "SNR");
```

训练脚本可以提供测试代码，但不需要自动画图。允许输出数值准确率：

```matlab
YPred = classify(trainedMixedNet, XTest);
testAccuracy = mean(YPred == YTest);
disp(testAccuracy);
```

---

## README Requirements

`README_MixedMod.md` 应简要说明：

1. 本扩展任务是 C(4,2)=6 类混合调制识别。
2. 使用的调制方式是 BPSK、QPSK、8PSK、16QAM。
3. 混合方式是双用户 NOMA-like 功率域叠加。
4. 先运行 `generateMixedModDataset.m` 生成数据。
5. 再由用户手动运行 `trainMixedModClassifier.m` 训练网络。
6. 当前版本固定 `alpha=0.8`、`SNR=30 dB`、AWGN 信道。
7. 后续可扩展到更多调制方式、alpha 扫描和 SNR 扫描。

---

## Constraints

不要执行训练。
不要生成大型数据集。
不要删除或覆盖官方 example 文件。
不要引入 ResNet、LSTM、多标签 sigmoid、SIC 或多输入特征融合。
不要添加与基础 C(4,2) 混合调制识别无关的复杂功能。
不要默认加入 PAM4、GFSK、CPFSK、B-FM、DSB-AM、SSB-AM。
不要默认画图，除非用户后续明确要求。

优先保证代码结构清晰、参数集中、可复用原 helper function、能够由用户手动启动数据生成和训练。
