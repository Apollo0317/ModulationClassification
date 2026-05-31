%generateMixedModDatasetImpaired Generate impaired mixed-modulation dataset
%   This script creates a six-class unordered mixed-modulation dataset with
%   randomized strong/weak order, randomized power ratio, randomized SNR,
%   Rician multipath, clock-offset-induced frequency offset, and sampling
%   time drift. The output uses the CNN input format [1, SPF, 2, N].

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

rng(34567);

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
channelType = "RicianMultipathClockOffset";

numFramesPerClass = 5000;
trainRatio = 0.70;
validationRatio = 0.15;
testRatio = 0.15;

powerRatioRange = [1 9];
snrRange = [15 30];
randomStrongWeakOrder = true;
enableDCRemoval = true;
enableCoarseCFOCorrection = true;

pathDelays = [0 1.8 3.4] / fs;
averagePathGains = [0 -2 -10];
kFactor = 4;
maximumDopplerShift = 4;
maximumClockOffset = 1;   % ppm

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

alphaTrain = zeros(numTrainFrames, 1);
alphaValidation = zeros(numValidationFrames, 1);
alphaTest = zeros(numTestFrames, 1);
snrTrain = zeros(numTrainFrames, 1);
snrValidation = zeros(numValidationFrames, 1);
snrTest = zeros(numTestFrames, 1);
powerRatioTrain = zeros(numTrainFrames, 1);
powerRatioValidation = zeros(numValidationFrames, 1);
powerRatioTest = zeros(numTestFrames, 1);
strongModTrain = strings(numTrainFrames, 1);
strongModValidation = strings(numValidationFrames, 1);
strongModTest = strings(numTestFrames, 1);
weakModTrain = strings(numTrainFrames, 1);
weakModValidation = strings(numValidationFrames, 1);
weakModTest = strings(numTestFrames, 1);

clockOffsetTrain = zeros(numTrainFrames, 1);
clockOffsetValidation = zeros(numValidationFrames, 1);
clockOffsetTest = zeros(numTestFrames, 1);
frequencyOffsetTrain = zeros(numTrainFrames, 1);
frequencyOffsetValidation = zeros(numValidationFrames, 1);
frequencyOffsetTest = zeros(numTestFrames, 1);

trainOffset = 0;
validationOffset = 0;
testOffset = 0;

for classIdx = 1:numClasses
  modType1 = mixedPairs(classIdx, 1);
  modType2 = mixedPairs(classIdx, 2);
  className = mixedClassNames(classIdx);

  fprintf("Generating impaired %s frames (%d/%d)...\n", ...
    className, classIdx, numClasses);

  XClass = zeros(1, spf, 2, numFramesPerClass, "single");
  alphaClass = zeros(numFramesPerClass, 1);
  snrClass = zeros(numFramesPerClass, 1);
  powerRatioClass = zeros(numFramesPerClass, 1);
  strongModClass = strings(numFramesPerClass, 1);
  weakModClass = strings(numFramesPerClass, 1);
  clockOffsetClass = zeros(numFramesPerClass, 1);
  frequencyOffsetClass = zeros(numFramesPerClass, 1);

  for frameIdx = 1:numFramesPerClass
    if rand < 0.5
      strongMod = modType1;
      weakMod = modType2;
    else
      strongMod = modType2;
      weakMod = modType1;
    end

    rho = randi(powerRatioRange);
    alphaStrong = rho / (rho + 1);
    sampleSNR = snrRange(1) + diff(snrRange) * rand;

    [framePage, clockOffset, frequencyOffset] = generateImpairedMixedFrame(...
      strongMod, weakMod, alphaStrong, sampleSNR, sps, spf, fs, fc, ...
      pathDelays, averagePathGains, kFactor, maximumDopplerShift, ...
      maximumClockOffset);

    XClass(:,:,:,frameIdx) = framePage;
    alphaClass(frameIdx) = alphaStrong;
    snrClass(frameIdx) = sampleSNR;
    powerRatioClass(frameIdx) = rho;
    strongModClass(frameIdx) = strongMod;
    weakModClass(frameIdx) = weakMod;
    clockOffsetClass(frameIdx) = clockOffset;
    frequencyOffsetClass(frameIdx) = frequencyOffset;
  end

  frameOrder = randperm(numFramesPerClass);
  trainClassIdx = frameOrder(1:numTrainPerClass);
  validationClassIdx = frameOrder(numTrainPerClass + (1:numValidationPerClass));
  testClassIdx = frameOrder(numTrainPerClass + numValidationPerClass + (1:numTestPerClass));

  trainRange = trainOffset + (1:numTrainPerClass);
  validationRange = validationOffset + (1:numValidationPerClass);
  testRange = testOffset + (1:numTestPerClass);

  XTrain(:,:,:,trainRange) = XClass(:,:,:,trainClassIdx);
  XValidation(:,:,:,validationRange) = XClass(:,:,:,validationClassIdx);
  XTest(:,:,:,testRange) = XClass(:,:,:,testClassIdx);

  YTrain(trainRange) = categorical(repmat(className, numTrainPerClass, 1), mixedClassNames);
  YValidation(validationRange) = categorical(repmat(className, numValidationPerClass, 1), mixedClassNames);
  YTest(testRange) = categorical(repmat(className, numTestPerClass, 1), mixedClassNames);

  alphaTrain(trainRange) = alphaClass(trainClassIdx);
  alphaValidation(validationRange) = alphaClass(validationClassIdx);
  alphaTest(testRange) = alphaClass(testClassIdx);
  snrTrain(trainRange) = snrClass(trainClassIdx);
  snrValidation(validationRange) = snrClass(validationClassIdx);
  snrTest(testRange) = snrClass(testClassIdx);
  powerRatioTrain(trainRange) = powerRatioClass(trainClassIdx);
  powerRatioValidation(validationRange) = powerRatioClass(validationClassIdx);
  powerRatioTest(testRange) = powerRatioClass(testClassIdx);
  strongModTrain(trainRange) = strongModClass(trainClassIdx);
  strongModValidation(validationRange) = strongModClass(validationClassIdx);
  strongModTest(testRange) = strongModClass(testClassIdx);
  weakModTrain(trainRange) = weakModClass(trainClassIdx);
  weakModValidation(validationRange) = weakModClass(validationClassIdx);
  weakModTest(testRange) = weakModClass(testClassIdx);
  clockOffsetTrain(trainRange) = clockOffsetClass(trainClassIdx);
  clockOffsetValidation(validationRange) = clockOffsetClass(validationClassIdx);
  clockOffsetTest(testRange) = clockOffsetClass(testClassIdx);
  frequencyOffsetTrain(trainRange) = frequencyOffsetClass(trainClassIdx);
  frequencyOffsetValidation(validationRange) = frequencyOffsetClass(validationClassIdx);
  frequencyOffsetTest(testRange) = frequencyOffsetClass(testClassIdx);

  trainOffset = trainOffset + numTrainPerClass;
  validationOffset = validationOffset + numValidationPerClass;
  testOffset = testOffset + numTestPerClass;
end

trainOrder = randperm(numel(YTrain));
validationOrder = randperm(numel(YValidation));
testOrder = randperm(numel(YTest));

XTrain = XTrain(:,:,:,trainOrder);
YTrain = YTrain(trainOrder);
alphaTrain = alphaTrain(trainOrder);
snrTrain = snrTrain(trainOrder);
powerRatioTrain = powerRatioTrain(trainOrder);
strongModTrain = strongModTrain(trainOrder);
weakModTrain = weakModTrain(trainOrder);
clockOffsetTrain = clockOffsetTrain(trainOrder);
frequencyOffsetTrain = frequencyOffsetTrain(trainOrder);

XValidation = XValidation(:,:,:,validationOrder);
YValidation = YValidation(validationOrder);
alphaValidation = alphaValidation(validationOrder);
snrValidation = snrValidation(validationOrder);
powerRatioValidation = powerRatioValidation(validationOrder);
strongModValidation = strongModValidation(validationOrder);
weakModValidation = weakModValidation(validationOrder);
clockOffsetValidation = clockOffsetValidation(validationOrder);
frequencyOffsetValidation = frequencyOffsetValidation(validationOrder);

XTest = XTest(:,:,:,testOrder);
YTest = YTest(testOrder);
alphaTest = alphaTest(testOrder);
snrTest = snrTest(testOrder);
powerRatioTest = powerRatioTest(testOrder);
strongModTest = strongModTest(testOrder);
weakModTest = weakModTest(testOrder);
clockOffsetTest = clockOffsetTest(testOrder);
frequencyOffsetTest = frequencyOffsetTest(testOrder);

save("mixedModDataset_C4_2_impaired.mat", ...
  "XTrain", "YTrain", ...
  "XValidation", "YValidation", ...
  "XTest", "YTest", ...
  "mixedPairs", "baseModTypes", ...
  "channelType", "sps", "spf", "fs", "fc", "numFramesPerClass", ...
  "trainRatio", "validationRatio", "testRatio", ...
  "powerRatioRange", "snrRange", "randomStrongWeakOrder", ...
  "enableDCRemoval", "enableCoarseCFOCorrection", ...
  "pathDelays", "averagePathGains", "kFactor", ...
  "maximumDopplerShift", "maximumClockOffset", ...
  "alphaTrain", "alphaValidation", "alphaTest", ...
  "snrTrain", "snrValidation", "snrTest", ...
  "strongModTrain", "strongModValidation", "strongModTest", ...
  "weakModTrain", "weakModValidation", "weakModTest", ...
  "powerRatioTrain", "powerRatioValidation", "powerRatioTest", ...
  "clockOffsetTrain", "clockOffsetValidation", "clockOffsetTest", ...
  "frequencyOffsetTrain", "frequencyOffsetValidation", "frequencyOffsetTest", "-v7.3");

disp("Saved mixedModDataset_C4_2_impaired.mat");

function [framePage, clockOffset, frequencyOffset] = generateImpairedMixedFrame(...
  strongMod, weakMod, alphaStrong, sampleSNR, sps, spf, fs, fc, ...
  pathDelays, averagePathGains, kFactor, maximumDopplerShift, maximumClockOffset)

tx = generateMixedImpairedWaveform(strongMod, weakMod, alphaStrong, sps, spf, fs);

multipathChannel = comm.RicianChannel(...
  'SampleRate', fs, ...
  'PathDelays', pathDelays, ...
  'AveragePathGains', averagePathGains, ...
  'KFactor', kFactor, ...
  'MaximumDopplerShift', maximumDopplerShift);
frequencyShifter = comm.PhaseFrequencyOffset('SampleRate', fs);

reset(multipathChannel);
rx = multipathChannel(tx);

clockOffset = (rand() * 2 * maximumClockOffset) - maximumClockOffset;
C = 1 + clockOffset / 1e6;
frequencyOffset = -(C - 1) * fc;

frequencyShifter.FrequencyOffset = frequencyOffset;
rx = frequencyShifter(rx);

t = (0:length(tx)-1)' / fs;
newFs = fs * C;
tp = (0:length(tx)-1)' / newFs;
rx = interp1(t, rx, tp, 'linear', 'extrap');

rx = awgn(rx, sampleSNR, 0);
rx = preprocessImpairedFrame(rx, fs);
rx(~isfinite(rx)) = 0;

framesComplex = helperModClassFrameGenerator(rx, spf, spf, 32, sps);
if isempty(framesComplex)
  error("No frame generated from impaired waveform.");
end

frameComplex = framesComplex(:,1);
I = permute(real(frameComplex), [2 1]);
Q = permute(imag(frameComplex), [2 1]);
framePage = single(cat(3, I, Q));
end

function rxOut = preprocessImpairedFrame(rxIn, fs)
rxOut = rxIn(:);
rxOut = rxOut - mean(rxOut, 'omitnan');
rxOut(~isfinite(rxOut)) = 0;

cfoHz = estimateCoarseCFOHz(rxOut, fs);
n = (0:numel(rxOut)-1).';
rxOut = rxOut .* exp(-1j * 2 * pi * cfoHz / fs * n);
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

function tx = generateMixedImpairedWaveform(strongMod, weakMod, alphaStrong, ...
  sps, spf, fs)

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
