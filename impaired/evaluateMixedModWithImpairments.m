%evaluateMixedModWithImpairments Test mixed classifier with OTA impairments
%   This script evaluates a trained mixed-modulation classifier on fresh
%   waveform-level samples impaired by Rician multipath, frequency offset,
%   sampling time drift, and AWGN. The channel follows the original MATLAB
%   modulation classification example's test-channel logic.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

rng(123456);

datasetFile = "mixedModDataset_C4_2_impaired.mat";
modelFile = "trainedMixedModNet_C4_2_impaired.mat";
if ~isfile(modelFile)
  modelFile = "trainedMixedModNet_C4_2_generalized.mat";
end
if ~isfile(modelFile)
  modelFile = "trainedMixedModNet_C4_2.mat";
end

if ~isfile(modelFile)
  error("No mixed-modulation model file found.");
end

load(modelFile, "trainedMixedNet", "mixedPairs", "sps", "spf", "fs");

evaluationMode = "matched-train";  % "matched-train" or "stress-original"

if isfile(datasetFile) && evaluationMode == "matched-train"
  datasetConfig = load(datasetFile, ...
    "powerRatioRange", "snrRange", "pathDelays", "averagePathGains", ...
    "kFactor", "maximumDopplerShift", "maximumClockOffset", ...
    "fc", "enableDCRemoval", "enableCoarseCFOCorrection");
end

if ~exist("mixedPairs", "var")
  mixedPairs = [
    "BPSK" "QPSK"
    "BPSK" "8PSK"
    "BPSK" "16QAM"
    "QPSK" "8PSK"
    "QPSK" "16QAM"
    "8PSK" "16QAM"
    ];
end

if ~exist("sps", "var")
  sps = 8;
end
if ~exist("spf", "var")
  spf = 1024;
end
if ~exist("fs", "var")
  fs = 200e3;
end

randomStrongWeakOrder = true;
numFramesPerClass = 200;

if exist("datasetConfig", "var")
  powerRatioRange = datasetConfig.powerRatioRange;
  snrRange = datasetConfig.snrRange;
  pathDelays = datasetConfig.pathDelays;
  averagePathGains = datasetConfig.averagePathGains;
  kFactor = datasetConfig.kFactor;
  maximumDopplerShift = datasetConfig.maximumDopplerShift;
  maxClockOffset = datasetConfig.maximumClockOffset;
  fc = datasetConfig.fc;
  enableDCRemoval = datasetConfig.enableDCRemoval;
  enableCoarseCFOCorrection = datasetConfig.enableCoarseCFOCorrection;
else
  powerRatioRange = [1 9];
  pathDelays = [0 1.8 3.4] / fs;
  averagePathGains = [0 -2 -10];
  kFactor = 4;
  maximumDopplerShift = 4;
  fc = 902e6;
  enableDCRemoval = true;
  enableCoarseCFOCorrection = true;

  if evaluationMode == "stress-original"
    snrRange = [30 30];
    maxClockOffset = 5;
  else
    snrRange = [15 30];
    maxClockOffset = 1;
  end
end

fprintf("Using model: %s\n", modelFile);
fprintf("Evaluation mode: %s, SNR range [%.1f %.1f] dB, max clock offset %.1f ppm\n", ...
  evaluationMode, snrRange(1), snrRange(2), maxClockOffset);

channel = helperModClassTestChannel(...
  "SampleRate", fs, ...
  "SNR", snrRange(2), ...
  "PathDelays", pathDelays, ...
  "AveragePathGains", averagePathGains, ...
  "KFactor", kFactor, ...
  "MaximumDopplerShift", maximumDopplerShift, ...
  "MaximumClockOffset", maxClockOffset, ...
  "CenterFrequency", fc);

mixedClassNames = mixedPairs(:,1) + "+" + mixedPairs(:,2);
numClasses = size(mixedPairs, 1);
numTotalFrames = numClasses * numFramesPerClass;

YTrue = categorical(repmat(mixedClassNames(1), numTotalFrames, 1), mixedClassNames);
YPred = categorical(repmat(mixedClassNames(1), numTotalFrames, 1), mixedClassNames);
maxScores = zeros(numTotalFrames, 1);

frameCnt = 1;
for classIdx = 1:numClasses
  className = mixedClassNames(classIdx);
  modType1 = mixedPairs(classIdx, 1);
  modType2 = mixedPairs(classIdx, 2);

  fprintf("Testing impaired %s frames (%d/%d)...\n", ...
    className, classIdx, numClasses);

  for frameIdx = 1:numFramesPerClass
    if randomStrongWeakOrder && rand < 0.5
      strongMod = modType2;
      weakMod = modType1;
    else
      strongMod = modType1;
      weakMod = modType2;
    end

    rho = randi(powerRatioRange);
    alphaStrong = rho / (rho + 1);
    sampleSNR = snrRange(1) + diff(snrRange) * rand;

    tx = generateMixedImpairmentTestWaveform(strongMod, weakMod, ...
      alphaStrong, sps, spf, fs);
    channel.SNR = sampleSNR;
    rx = channel(tx);
    rx = preprocessImpairedEvalFrame(rx, fs, enableDCRemoval, ...
      enableCoarseCFOCorrection);
    rx(~isfinite(rx)) = 0;

    unknownFrames = helperModClassGetNNFrames(rx);
    if isempty(unknownFrames)
      error("No classification frame was generated. Increase waveform length.");
    end

    unknownFrame = single(unknownFrames(:,:,:,1));
    [prediction, scores] = classify(trainedMixedNet, unknownFrame);

    YTrue(frameCnt) = categorical(className, mixedClassNames);
    YPred(frameCnt) = prediction;
    maxScores(frameCnt) = max(scores, [], 2);
    frameCnt = frameCnt + 1;
  end
end

testAccuracy = mean(YPred == YTrue);
disp("Impaired-channel test accuracy: " + string(testAccuracy));

classNames = categories(YTrue);
numTestFrames = zeros(numel(classNames), 1);
recall = zeros(numel(classNames), 1);
meanConfidence = zeros(numel(classNames), 1);

for classIdx = 1:numel(classNames)
  classMask = YTrue == classNames{classIdx};
  numTestFrames(classIdx) = nnz(classMask);
  recall(classIdx) = mean(YPred(classMask) == YTrue(classMask));
  meanConfidence(classIdx) = mean(maxScores(classMask));
end

perClassResults = table(categorical(classNames, classNames), ...
  numTestFrames, recall, meanConfidence, ...
  'VariableNames', {'Class', 'NumTestFrames', 'Recall', 'MeanConfidence'});
disp(perClassResults);

figure;
cm = confusionchart(YTrue, YPred);
cm.Title = "Mixed-Modulation Impaired-Channel Confusion Matrix";
cm.RowSummary = "row-normalized";

function tx = generateMixedImpairmentTestWaveform(strongMod, weakMod, ...
  alphaStrong, sps, spf, fs)

txSpf = 4 * spf;

srcStrong = helperModClassGetSource(strongMod, sps, txSpf, fs);
srcWeak = helperModClassGetSource(weakMod, sps, txSpf, fs);
modStrong = helperModClassGetModulator(strongMod, sps, fs);
modWeak = helperModClassGetModulator(weakMod, sps, fs);

sigStrong = modStrong(srcStrong());
sigWeak = modWeak(srcWeak());

transientDelay = 4 * sps;
sigStrong = sigStrong(transientDelay+1:end, 1);
sigWeak = sigWeak(transientDelay+1:end, 1);

sigLength = min(numel(sigStrong), numel(sigWeak));
sigStrong = sigStrong(1:sigLength);
sigWeak = sigWeak(1:sigLength);

sigStrong = sigStrong ./ sqrt(mean(abs(sigStrong).^2));
sigWeak = sigWeak ./ sqrt(mean(abs(sigWeak).^2));

tx = sqrt(alphaStrong) .* sigStrong + sqrt(1 - alphaStrong) .* sigWeak;
tx = tx ./ sqrt(mean(abs(tx).^2));
end

function rxOut = preprocessImpairedEvalFrame(rxIn, fs, enableDCRemoval, ...
  enableCoarseCFOCorrection)

rxOut = rxIn(:);

if enableDCRemoval
  rxOut = rxOut - mean(rxOut, 'omitnan');
end

rxOut(~isfinite(rxOut)) = 0;

if enableCoarseCFOCorrection
  cfoHz = estimateCoarseCFOHz(rxOut, fs);
  n = (0:numel(rxOut)-1).';
  rxOut = rxOut .* exp(-1j * 2 * pi * cfoHz / fs * n);
end
end

function cfoHz = estimateCoarseCFOHz(rx, fs)
rx = rx(:);
if numel(rx) < 2 || mean(abs(rx).^2) == 0
  cfoHz = 0;
  return
end

phaseStep = angle(sum(conj(rx(1:end-1)) .* rx(2:end)));
cfoHz = phaseStep * fs / (2 * pi);

maxCorrectionHz = 0.1 * fs;
cfoHz = max(min(cfoHz, maxCorrectionHz), -maxCorrectionHz);
end
