%generateMixedModDatasetUSRPTuned Generate close-range USRP tuned dataset
%   This dataset matches usrp/runMixedModClassUSRPLink.m TX mode while
%   following the original MathWorks real-time example pattern: generate a
%   longer waveform, apply one channel realization to that waveform, then
%   extract NN frames with helperModClassGetNNFrames.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

rng(45678);

baseModTypes = categorical(["BPSK", "QPSK", "8PSK", "16QAM"]);
mixedPairs = [
  "BPSK" "QPSK"
  "BPSK" "8PSK"
  "BPSK" "16QAM"
  "QPSK" "8PSK"
  "QPSK" "16QAM"
  "8PSK" "16QAM"
  ];
mixedClassNames = mixedPairs(:,1) + "+" + mixedPairs(:,2);

sps = 8;
spf = 1024;
fs = 200e3;
fc = 902e6;
channelType = "USRPTunedOriginalExampleImpairments";

numFramesPerClass = 5000;
trainRatio = 0.70;
validationRatio = 0.15;
testRatio = 0.15;

alphaStrong = 0.8;
alphaTrainRange = [0.5 0.8];
alphaValidationRange = [0.5 0.8];
alphaTestRange = [0.6 0.7];
randomStrongWeakOrder = false;
SNR = 30;
snrRange = [SNR SNR];

pathDelays = [0 1.8 3.4] / fs;
averagePathGains = [0 -2 -10];
kFactor = 4;
maximumDopplerShift = 4;
maximumClockOffset = 5; % ppm, same scale as the original example.
channelFramesPerRealization = 20;

if abs(trainRatio + validationRatio + testRatio - 1) > eps
  error("Train, validation, and test ratios must sum to 1.");
end

numClasses = size(mixedPairs, 1);
numTrainPerClass = round(numFramesPerClass * trainRatio);
numValidationPerClass = round(numFramesPerClass * validationRatio);
numTestPerClass = numFramesPerClass - numTrainPerClass - numValidationPerClass;

numTrainFrames = numClasses * numTrainPerClass;
numValidationFrames = numClasses * numValidationPerClass;
numTestFrames = numClasses * numTestPerClass;

XTrain = zeros(1, spf, 2, numTrainFrames, "single");
XValidation = zeros(1, spf, 2, numValidationFrames, "single");
XTest = zeros(1, spf, 2, numTestFrames, "single");

YTrain = categorical(repmat(mixedClassNames(1), numTrainFrames, 1), mixedClassNames);
YValidation = categorical(repmat(mixedClassNames(1), numValidationFrames, 1), mixedClassNames);
YTest = categorical(repmat(mixedClassNames(1), numTestFrames, 1), mixedClassNames);

clockOffsetTrain = zeros(numTrainFrames, 1);
clockOffsetValidation = zeros(numValidationFrames, 1);
clockOffsetTest = zeros(numTestFrames, 1);
frequencyOffsetTrain = zeros(numTrainFrames, 1);
frequencyOffsetValidation = zeros(numValidationFrames, 1);
frequencyOffsetTest = zeros(numTestFrames, 1);
alphaTrain = zeros(numTrainFrames, 1);
alphaValidation = zeros(numValidationFrames, 1);
alphaTest = zeros(numTestFrames, 1);

trainOffset = 0;
validationOffset = 0;
testOffset = 0;

for classIdx = 1:numClasses
  strongMod = mixedPairs(classIdx, 1);
  weakMod = mixedPairs(classIdx, 2);
  className = mixedClassNames(classIdx);

  fprintf("Generating USRP-tuned %s frames (%d/%d)...\n", ...
    className, classIdx, numClasses);

  [XTrainClass, clockOffsetTrainClass, frequencyOffsetTrainClass, ...
    alphaTrainClass] = generateClassFrames(...
    strongMod, weakMod, alphaTrainRange, numTrainPerClass, ...
    channelFramesPerRealization, sps, spf, fs, fc, SNR, pathDelays, ...
    averagePathGains, kFactor, maximumDopplerShift, maximumClockOffset);

  [XValidationClass, clockOffsetValidationClass, ...
    frequencyOffsetValidationClass, alphaValidationClass] = generateClassFrames(...
    strongMod, weakMod, alphaValidationRange, numValidationPerClass, ...
    channelFramesPerRealization, sps, spf, fs, fc, SNR, pathDelays, ...
    averagePathGains, kFactor, maximumDopplerShift, maximumClockOffset);

  [XTestClass, clockOffsetTestClass, frequencyOffsetTestClass, ...
    alphaTestClass] = generateClassFrames(...
    strongMod, weakMod, alphaTestRange, numTestPerClass, ...
    channelFramesPerRealization, sps, spf, fs, fc, SNR, pathDelays, ...
    averagePathGains, kFactor, maximumDopplerShift, maximumClockOffset);

  trainRange = trainOffset + (1:numTrainPerClass);
  validationRange = validationOffset + (1:numValidationPerClass);
  testRange = testOffset + (1:numTestPerClass);

  XTrain(:,:,:,trainRange) = XTrainClass;
  XValidation(:,:,:,validationRange) = XValidationClass;
  XTest(:,:,:,testRange) = XTestClass;

  YTrain(trainRange) = categorical(repmat(className, numTrainPerClass, 1), mixedClassNames);
  YValidation(validationRange) = categorical(repmat(className, numValidationPerClass, 1), mixedClassNames);
  YTest(testRange) = categorical(repmat(className, numTestPerClass, 1), mixedClassNames);

  clockOffsetTrain(trainRange) = clockOffsetTrainClass;
  clockOffsetValidation(validationRange) = clockOffsetValidationClass;
  clockOffsetTest(testRange) = clockOffsetTestClass;
  frequencyOffsetTrain(trainRange) = frequencyOffsetTrainClass;
  frequencyOffsetValidation(validationRange) = frequencyOffsetValidationClass;
  frequencyOffsetTest(testRange) = frequencyOffsetTestClass;
  alphaTrain(trainRange) = alphaTrainClass;
  alphaValidation(validationRange) = alphaValidationClass;
  alphaTest(testRange) = alphaTestClass;

  trainOffset = trainOffset + numTrainPerClass;
  validationOffset = validationOffset + numValidationPerClass;
  testOffset = testOffset + numTestPerClass;
end

trainOrder = randperm(numel(YTrain));
validationOrder = randperm(numel(YValidation));
testOrder = randperm(numel(YTest));

XTrain = XTrain(:,:,:,trainOrder);
YTrain = YTrain(trainOrder);
clockOffsetTrain = clockOffsetTrain(trainOrder);
frequencyOffsetTrain = frequencyOffsetTrain(trainOrder);
alphaTrain = alphaTrain(trainOrder);

XValidation = XValidation(:,:,:,validationOrder);
YValidation = YValidation(validationOrder);
clockOffsetValidation = clockOffsetValidation(validationOrder);
frequencyOffsetValidation = frequencyOffsetValidation(validationOrder);
alphaValidation = alphaValidation(validationOrder);

XTest = XTest(:,:,:,testOrder);
YTest = YTest(testOrder);
clockOffsetTest = clockOffsetTest(testOrder);
frequencyOffsetTest = frequencyOffsetTest(testOrder);
alphaTest = alphaTest(testOrder);

save("mixedModDataset_C4_2_usrp_tuned.mat", ...
  "XTrain", "YTrain", ...
  "XValidation", "YValidation", ...
  "XTest", "YTest", ...
  "mixedPairs", "baseModTypes", ...
  "channelType", "sps", "spf", "fs", "fc", "numFramesPerClass", ...
  "trainRatio", "validationRatio", "testRatio", ...
  "alphaStrong", "alphaTrainRange", "alphaValidationRange", ...
  "alphaTestRange", "randomStrongWeakOrder", "SNR", "snrRange", ...
  "pathDelays", "averagePathGains", "kFactor", ...
  "maximumDopplerShift", "maximumClockOffset", ...
  "channelFramesPerRealization", ...
  "alphaTrain", "alphaValidation", "alphaTest", ...
  "clockOffsetTrain", "clockOffsetValidation", "clockOffsetTest", ...
  "frequencyOffsetTrain", "frequencyOffsetValidation", "frequencyOffsetTest", "-v7.3");

disp("Saved mixedModDataset_C4_2_usrp_tuned.mat");

function [XClass, clockOffsets, frequencyOffsets, alphaValues] = generateClassFrames(...
  strongMod, weakMod, alphaRange, numFramesPerClass, ...
  framesPerRealization, sps, spf, fs, fc, SNR, pathDelays, ...
  averagePathGains, kFactor, maximumDopplerShift, maximumClockOffset)

XClass = zeros(1, spf, 2, numFramesPerClass, "single");
clockOffsets = zeros(numFramesPerClass, 1);
frequencyOffsets = zeros(numFramesPerClass, 1);
alphaValues = zeros(numFramesPerClass, 1);

frameCount = 0;
while frameCount < numFramesPerClass
  numNeeded = numFramesPerClass - frameCount;
  targetFrames = min(framesPerRealization, numNeeded);
  waveformSpf = (targetFrames + 2) * spf;
  alphaStrong = alphaRange(1) + diff(alphaRange) * rand;

  tx = generateMixedUSRPTunedWaveform(strongMod, weakMod, alphaStrong, ...
    sps, waveformSpf, fs);

  [rx, clockOffset, frequencyOffset] = applyOriginalExampleChannel(...
    tx, fs, fc, SNR, pathDelays, averagePathGains, kFactor, ...
    maximumDopplerShift, maximumClockOffset);

  frames = helperModClassGetNNFrames(rx);
  frames = single(frames);
  if isempty(frames)
    error("No NN frames generated for %s+%s.", strongMod, weakMod);
  end

  numAvailable = min(size(frames, 4), targetFrames);
  insertRange = frameCount + (1:numAvailable);
  XClass(:,:,:,insertRange) = frames(:,:,:,1:numAvailable);
  clockOffsets(insertRange) = clockOffset;
  frequencyOffsets(insertRange) = frequencyOffset;
  alphaValues(insertRange) = alphaStrong;
  frameCount = frameCount + numAvailable;
end
end

function [rx, clockOffset, frequencyOffset] = applyOriginalExampleChannel(...
  tx, fs, fc, SNR, pathDelays, averagePathGains, kFactor, ...
  maximumDopplerShift, maximumClockOffset)

multipathChannel = comm.RicianChannel(...
  'SampleRate', fs, ...
  'PathDelays', pathDelays, ...
  'AveragePathGains', averagePathGains, ...
  'KFactor', kFactor, ...
  'MaximumDopplerShift', maximumDopplerShift);

frequencyShifter = comm.PhaseFrequencyOffset('SampleRate', fs);

reset(multipathChannel);
outMultipathChan = multipathChannel(tx);

clockOffset = (rand() * 2 * maximumClockOffset) - maximumClockOffset;
C = 1 + clockOffset / 1e6;

frequencyOffset = -(C - 1) * fc;
frequencyShifter.FrequencyOffset = frequencyOffset;
outFreqShifter = frequencyShifter(outMultipathChan);

t = (0:length(tx)-1)' / fs;
newFs = fs * C;
tp = (0:length(tx)-1)' / newFs;
outTimeDrift = interp1(t, outFreqShifter, tp, 'linear', 'extrap');

rx = awgn(outTimeDrift, SNR, 0);
rx(~isfinite(rx)) = 0;
end

function y = generateMixedUSRPTunedWaveform(strongMod, weakMod, alphaStrong, ...
  sps, spf, fs)

srcStrong = helperModClassGetSource(strongMod, sps, spf, fs);
srcWeak = helperModClassGetSource(weakMod, sps, spf, fs);
modStrong = helperModClassGetModulator(strongMod, sps, fs);
modWeak = helperModClassGetModulator(weakMod, sps, fs);

sigStrong = modStrong(srcStrong());
sigWeak = modWeak(srcWeak());

sigLength = min(numel(sigStrong), numel(sigWeak));
sigStrong = sigStrong(1:sigLength);
sigWeak = sigWeak(1:sigLength);

sigStrong = sigStrong ./ sqrt(mean(abs(sigStrong).^2));
sigWeak = sigWeak ./ sqrt(mean(abs(sigWeak).^2));

y = sqrt(alphaStrong) .* sigStrong + sqrt(1 - alphaStrong) .* sigWeak;
y = y ./ sqrt(mean(abs(y).^2));
end
