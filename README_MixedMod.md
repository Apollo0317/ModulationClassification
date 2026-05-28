# Mixed Modulation Classification Extension

This extension adds a baseline C(4,2)=6 mixed-modulation classification task to the MATLAB modulation classification example directory. It does not replace the original example files.

## Task

The four base modulation types are BPSK, QPSK, 8PSK, and 16QAM. The six mixed classes are:

- BPSK+QPSK
- BPSK+8PSK
- BPSK+16QAM
- QPSK+8PSK
- QPSK+16QAM
- 8PSK+16QAM

Each sample is an ideal synchronized two-user AWGN superposition:

```matlab
rxMix = sqrt(alpha) * sig1 + sqrt(1-alpha) * sig2;
rxMix = awgn(rxMix, SNR, "measured");
```

The baseline settings are `alpha = 0.8`, `SNR = 30 dB`, `sps = 8`, `spf = 1024`, and `fs = 200e3`.

Labels are ordered by power role. For example, `BPSK+QPSK` means BPSK is the stronger `sqrt(alpha)` component and QPSK is the weaker `sqrt(1-alpha)` component. It is not a symmetric class containing both power-role orderings.

This is a baseline waveform-level MATLAB task based on the official example pipeline. It assumes equal sampling rate, equal samples per symbol, synchronized timing, no fading, no frequency offset, no sampling clock offset, and fixed power allocation. It should not be interpreted as a complete real-world NOMA receiver.

## Files

- `generateMixedModDataset.m` generates `mixedModDataset_C4_2.mat`.
- `helperMixedModClassFrameGenerator.m` generates one mixed-modulation CNN input sample.
- `trainMixedModClassifier.m` trains a six-class CNN using the original example network and SGDM settings.
- `testMixedModClassifier.m` evaluates the trained classifier on both the saved hold-out test split and a freshly generated independent random test set.

## Data Format

The generated X arrays use the original CNN page-format I/Q input:

```matlab
XTrain       % [1, spf, 2, numTrainSamples], single
XValidation  % [1, spf, 2, numValidationSamples], single
XTest        % [1, spf, 2, numTestSamples], single
```

Labels are categorical arrays with the six mixed classes.

## Usage

Run the scripts manually in this order:

```matlab
generateMixedModDataset
trainMixedModClassifier
testMixedModClassifier
```

`generateMixedModDataset.m` creates 3000 frames per mixed class by default. `trainMixedModClassifier.m` starts training and saves `trainedMixedModNet_C4_2.mat`. `testMixedModClassifier.m` loads the saved network, first evaluates the saved hold-out `XTest` split, then generates a fresh random test set with 200 frames per class by default. It prints overall accuracy and per-class recall and displays confusion charts.

## Requirements

Use the same MATLAB products required by the original modulation classification example, especially Communications Toolbox and Deep Learning Toolbox.

Possible future extensions include more modulation types, alpha sweeps, SNR sweeps, fading channels, frequency offset, clock offset, and asynchronous users. These are intentionally excluded from this baseline.
