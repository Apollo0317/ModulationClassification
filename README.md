# Mixed Modulation Classification Extension

This project keeps the original MATLAB modulation classification example files in the repository root and places the mixed-modulation extension in feature-specific folders.

## Layout

- `common/`: shared mixed-mod helpers and path setup.
- `baseline/`: fixed `alpha=0.8`, `SNR=30 dB`, AWGN-only baseline.
- `generalized/`: random strong/weak order, power ratio, and SNR under AWGN.
- `impaired/`: Rician multipath, clock-offset frequency offset, sampling drift, and AWGN.
- `usrp_tuned/`: close-range USRP-specific dataset/training aligned with the TX mode waveform.
- `usrp/`: two-computer USRP transmit/receive classification link.

Generated `.mat` datasets and trained models are still saved in the project root by default.

## Task

The task is six-class C(4,2) mixed-modulation classification using:

```matlab
["BPSK", "QPSK", "8PSK", "16QAM"]
```

The six labels are:

- `BPSK+QPSK`
- `BPSK+8PSK`
- `BPSK+16QAM`
- `QPSK+8PSK`
- `QPSK+16QAM`
- `8PSK+16QAM`

Data uses the original CNN input format:

```matlab
XTrain       % [1, spf, 2, numTrainSamples], single
XValidation  % [1, spf, 2, numValidationSamples], single
XTest        % [1, spf, 2, numTestSamples], single
```

## Baseline

Run:

```matlab
baseline/generateMixedModDataset
baseline/trainMixedModClassifier
baseline/testMixedModClassifier
```

Outputs:

- `mixedModDataset_C4_2.mat`
- `trainedMixedModNet_C4_2.mat`

This version uses fixed ordered power roles:

```matlab
alpha = 0.8;
SNR = 30;
```

## Generalized AWGN

Run:

```matlab
generalized/generateMixedModDatasetGeneralized
generalized/trainMixedModClassifierGeneralized
generalized/evaluateMixedModAcrossAlpha
```

Outputs:

- `mixedModDataset_C4_2_generalized.mat`
- `trainedMixedModNet_C4_2_generalized.mat`

This version keeps the same six unordered labels while randomizing strong/weak order, power ratio `1:1` to `9:1`, and SNR in `[0,30]` dB.

## Impaired Channel

Run:

```matlab
impaired/generateMixedModDatasetImpaired
impaired/trainMixedModClassifierImpaired
impaired/testMixedModClassifierImpaired
```

Outputs:

- `mixedModDataset_C4_2_impaired.mat`
- `trainedMixedModNet_C4_2_impaired.mat`

The current impaired dataset is configured as a first-stage trainable OTA-like dataset. It adds:

- Rician multipath with `PathDelays = [0 1.8 3.4]/fs`
- `AveragePathGains = [0 -2 -10]`
- `KFactor = 4`
- `MaximumDopplerShift = 4`
- clock offset in `[-1,1]` ppm
- clock-offset-induced carrier frequency offset at `fc = 902e6`
- sampling time drift
- AWGN with SNR in `[15,30]` dB
- DC removal and coarse CFO correction before frame extraction

The impaired training script resumes from an existing impaired model when present, otherwise initializes from `trainedMixedModNet_C4_2_generalized.mat` when available. After this stage converges, increase the difficulty gradually by widening `snrRange` and `maximumClockOffset` in `impaired/generateMixedModDatasetImpaired.m`.

To evaluate an existing AWGN/generalized model under these impairments without retraining, run:

```matlab
impaired/evaluateMixedModWithImpairments
```

## USRP Link

For the close-range two-USRP experiment, train the USRP-tuned model first:

```matlab
usrp_tuned/generateMixedModDatasetUSRPTuned
usrp_tuned/trainMixedModClassifierUSRPTuned
usrp_tuned/testMixedModClassifierUSRPTuned
```

This tuned dataset follows `usrp/runMixedModClassUSRPLink.m` TX mode exactly:

- `strongMod = mixedPairs(classIdx,1)`
- `weakMod = mixedPairs(classIdx,2)`
- `alphaStrong = 0.8`
- `randomStrongWeakOrder = false`

It adds only mild close-range USRP-like impairments and RX-style preprocessing. The USRP receiver script prefers `trainedMixedModNet_C4_2_usrp_tuned.mat`, then falls back to the generalized and baseline models.

For two computers with one USRP N2xx on each computer, run:

```matlab
usrp/runMixedModClassUSRPLink
```

On the transmit computer:

```matlab
radioMode = "tx";
```

On the receive/classifier computer:

```matlab
radioMode = "rx";
```

Both computers must use the same `centerFrequency`, `fs`, `sps`, and `spf`. The receive path applies low-power skipping, DC removal, coarse CFO correction, normalization, and classification.

## Requirements

Use the same MATLAB products required by the original example, especially Communications Toolbox and Deep Learning Toolbox. USRP tests also require the USRP Radio support package.
