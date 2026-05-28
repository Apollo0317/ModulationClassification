# AGENT.md

## Objective

Add an independent extension to the current MATLAB official modulation classification example directory to implement and verify a baseline **C(4,2)=6 mixed modulation classification task**.

Do not overwrite or destructively modify the original MATLAB example files. Reuse the existing helper functions and coding style wherever possible. The implementation should remain aligned with the original MATLAB example pipeline, not with a pure symbol-sequence simulation.

Codex must write the code and documentation only. Do not start training, do not generate a large dataset, and do not run long experiments.

---

## Baseline Task

Use four digital modulation types:

```matlab
baseModTypes = categorical(["BPSK", "QPSK", "8PSK", "16QAM"]);
```

Construct six pairwise mixed classes:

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

The baseline dataset uses fixed power-role ordering. For example, `"BPSK+QPSK"` means:

```matlab
rxMix = sqrt(alpha) * BPSK + sqrt(1-alpha) * QPSK;
```

It is not a symmetric label containing both BPSK-strong/QPSK-weak and QPSK-strong/BPSK-weak. Do not randomly swap strong and weak users in the baseline implementation.

Use these baseline settings:

```matlab
alpha = 0.8;
SNR = 30;                  % dB
channelType = "AWGN";
numFramesPerClass = 3000;
trainRatio = 0.70;
validationRatio = 0.15;
testRatio = 0.15;
```

Use `sps`, `spf`, and `fs` from the original MATLAB example. The expected values are usually:

```matlab
sps = 8;
spf = 1024;
fs = 200e3;
```

The baseline is an ideal synchronized AWGN mixed-modulation classification task. It assumes both users have the same sampling rate, same samples per symbol, same frame length, synchronized symbol timing, no fading, no frequency offset, no sampling clock offset, and fixed power allocation. Do not describe it as a complete real-world NOMA receiver.

---

## Files to Add

Add the following files in the same directory as the original MATLAB example:

```text
generateMixedModDataset.m
helperMixedModClassFrameGenerator.m
trainMixedModClassifier.m
testMixedModClassifier.m
README_MixedMod.md
```

Do not overwrite original files such as `helperModClassFrameGenerator.m`, `helperModClassCNN.m`, `helperModClassTrainingOptions.m`, or the original example script.

---

## Dataset Generation

`generateMixedModDataset.m` must generate the baseline mixed-modulation dataset and save it as:

```text
mixedModDataset_C4_2.mat
```

The saved file must include at least:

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
sps
spf
fs
numFramesPerClass
trainRatio
validationRatio
testRatio
```

The dataset must be saved in the input format expected by the current official CNN. In the current example, the CNN input is:

```matlab
imageInputLayer([1 spf 2], ...)
```

and `helperModClassIQAsPages.m` converts complex frames into page-format I/Q images. Therefore, save X arrays as 4-D `single` arrays:

```matlab
XTrain       % [1, spf, 2, numTrainSamples]
XValidation  % [1, spf, 2, numValidationSamples]
XTest        % [1, spf, 2, numTestSamples]
```

Do not save X as `[spf, 2, N]`, `[N, spf, 2]`, or a cell array unless the training script explicitly converts it back to `[1, spf, 2, N]` before training.

Labels must be categorical arrays with the six categories:

```matlab
"BPSK+QPSK"
"BPSK+8PSK"
"BPSK+16QAM"
"QPSK+8PSK"
"QPSK+16QAM"
"8PSK+16QAM"
```

Preallocate the X arrays as `single` to avoid unnecessary memory and `.mat` file growth.

---

## Mixed Frame Generator

`helperMixedModClassFrameGenerator.m` may keep this name, but document its actual responsibility clearly: it generates one mixed-modulation sample from two modulation types. It is not a direct replacement for the original `helperModClassFrameGenerator.m`, which only extracts a frame from an existing waveform.

Recommended interface:

```matlab
function framePage = helperMixedModClassFrameGenerator(modType1, modType2, cfg)
```

`cfg` should contain at least:

```matlab
cfg.sps
cfg.spf
cfg.fs
cfg.alpha
cfg.SNR
```

The helper should use the original example's source and modulator logic where possible, such as:

```matlab
helperModClassGetSource
helperModClassGetModulator
helperModClassFrameGenerator
helperModClassIQAsPages
```

The intended internal flow is:

1. Generate a sufficiently long single-user waveform for `modType1`.
2. Generate a sufficiently long single-user waveform for `modType2`.
3. Ensure both waveforms have the same sample rate, `sps`, and length.
4. Normalize each waveform by RMS power.
5. Superpose them sample by sample:
   ```matlab
   rxMix = sqrt(cfg.alpha) * sig1 + sqrt(1-cfg.alpha) * sig2;
   ```
6. Add AWGN:
   ```matlab
   rxMix = awgn(rxMix, cfg.SNR, "measured");
   ```
7. Use or mimic the original frame extraction step:
   ```matlab
   frame = helperModClassFrameGenerator(rxMix, cfg.spf, cfg.spf, transDelay, cfg.sps);
   ```
8. Convert the resulting complex frame to the original CNN page format `[1, spf, 2]`, preferably using the same convention as `helperModClassIQAsPages.m`.

If the exact original transient delay variable is available in the example, reuse it. If not, define it consistently with the original example's logic and document the choice.

Do not add Rician/Rayleigh fading, clock offset, frequency offset, sampling time drift, random alpha, random SNR, or asynchronous users in the baseline generator.

---

## Network Training Script

`trainMixedModClassifier.m` must load `mixedModDataset_C4_2.mat`, build or reuse the original CNN, modify only the final classification output to six classes, and train the mixed-modulation classifier.

Prefer to reuse the original CNN definition. If the example exposes a helper such as `helperModClassCNN`, use it or copy it with minimal changes. The main required change is:

```matlab
numClasses = 6;
```

The final classification head must match the six categorical mixed labels.

Training should reuse the original example's training option helper whenever possible. If `helperModClassTrainingOptions.m` exists, call it or copy its settings with minimal modification. In the current local example, the expected SGDM settings are:

```matlab
InitialLearnRate = 2e-2
LearnRateDropPeriod = 9
LearnRateDropFactor = 0.1
```

Do not use `InitialLearnRate = 3e-1`.

If the original helper cannot be reused directly, define SGDM training options consistent with the local example. If GPU memory is insufficient, allow reducing `MiniBatchSize` to 256 or 128. Do not switch to Adam by default. Adam may be included only as a commented fallback or clearly marked alternative if SGDM fails.

The script may include:

```matlab
trainedMixedNet = trainNetwork(XTrain, YTrain, layers, options);
```

or the equivalent `trainnet` call if the original example uses the newer API. Match the API style used by the current example.

After training, save:

```matlab
save("trainedMixedModNet_C4_2.mat", ...
    "trainedMixedNet", "mixedPairs", "baseModTypes", ...
    "alpha", "SNR", "sps", "spf", "fs");
```

Training must be started manually by the user. Codex must not run this script.

---

## Test and Verification Script

`testMixedModClassifier.m` must verify the trained baseline model after the user has trained it. It must not train the network.

The script should:

1. Load `mixedModDataset_C4_2.mat`.
2. Load `trainedMixedModNet_C4_2.mat`.
3. Classify `XTest`.
4. Print overall test accuracy.
5. Print per-class recall or per-class accuracy.
6. Display a confusion chart.
7. Optionally display a small number of constellation scatter plots, but keep visualization concise.

Required core logic:

```matlab
load("mixedModDataset_C4_2.mat", "XTest", "YTest", "mixedPairs");
load("trainedMixedModNet_C4_2.mat", "trainedMixedNet");

YPred = classify(trainedMixedNet, XTest);
testAccuracy = mean(YPred == YTest);
disp("Test accuracy: " + string(testAccuracy));

figure;
confusionchart(YTest, YPred);
title("C(4,2) Mixed Modulation Classification Confusion Matrix");
```

If the original example uses `minibatchpredict`, `scores2label`, or another newer inference API, follow the original example's inference style instead of forcing `classify`.

---

## README Requirements

`README_MixedMod.md` must briefly explain:

1. This is a C(4,2)=6 mixed-modulation classification extension.
2. The four base modulation types are BPSK, QPSK, 8PSK, and 16QAM.
3. The baseline dataset uses ideal synchronized two-user AWGN superposition.
4. Fixed baseline settings are `alpha=0.8` and `SNR=30 dB`.
5. Labels are ordered by power role, not symmetric mixed labels.
6. The generated X arrays use the official CNN input format `[1, spf, 2, N]`.
7. Run `generateMixedModDataset.m` first.
8. Run `trainMixedModClassifier.m` manually to train.
9. Run `testMixedModClassifier.m` to evaluate accuracy and confusion matrix.
10. Required toolboxes include the toolboxes already required by the original example, especially Communications Toolbox and Deep Learning Toolbox.

The README may mention that the C(4,2)=6 design is inspired by mixed-signal AMC literature, but the implementation remains a waveform-level MATLAB version based on the official example rather than a pure baseband symbol-sequence dataset.

---

## Constraints

Do not execute training.
Do not generate a large dataset.
Do not delete or overwrite original example files.
Do not change the official helper functions unless explicitly necessary.
Do not default to PAM4, GFSK, CPFSK, B-FM, DSB-AM, or SSB-AM.
Do not implement SIC, multi-label sigmoid classification, ResNet, LSTM, CLDNN, multi-input fusion, or realistic asynchronous NOMA.
Do not add alpha sweep, SNR sweep, Rician/Rayleigh fading, frequency offset, clock offset, or random channel impairments in the baseline version.

Prioritize a clear, reproducible, minimal baseline implementation that can generate the C(4,2) mixed dataset, train a six-class CNN, and verify the result with accuracy and confusion matrix.
