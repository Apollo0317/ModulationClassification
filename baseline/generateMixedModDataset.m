%generateMixedModDataset Generate C(4,2) mixed-modulation dataset
%   This script creates a six-class mixed-modulation dataset aligned with
%   the MATLAB modulation classification example CNN input format:
%   [1, SPF, 2, NumFrames].

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

rng(12345);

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

alpha = 0.8;
SNR = 30;                  % dB
channelType = "AWGN";
numFramesPerClass = 3000;
trainRatio = 0.70;
validationRatio = 0.15;
testRatio = 0.15;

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

cfg = struct();
cfg.sps = sps;
cfg.spf = spf;
cfg.fs = fs;
cfg.alpha = alpha;
cfg.SNR = SNR;
cfg.transDelay = 32;       % Matches helperModClassGetNNFrames.m.

trainOffset = 0;
validationOffset = 0;
testOffset = 0;

for classIdx = 1:numClasses
  modType1 = mixedPairs(classIdx, 1);
  modType2 = mixedPairs(classIdx, 2);
  className = mixedClassNames(classIdx);

  fprintf("Generating %s frames (%d/%d)...\n", className, classIdx, numClasses);

  XClass = zeros(1, spf, 2, numFramesPerClass, "single");
  for frameIdx = 1:numFramesPerClass
    XClass(:,:,:,frameIdx) = helperMixedModClassFrameGenerator(modType1, modType2, cfg);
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

  trainOffset = trainOffset + numTrainPerClass;
  validationOffset = validationOffset + numValidationPerClass;
  testOffset = testOffset + numTestPerClass;
end

trainOrder = randperm(numel(YTrain));
validationOrder = randperm(numel(YValidation));
testOrder = randperm(numel(YTest));

XTrain = XTrain(:,:,:,trainOrder);
YTrain = YTrain(trainOrder);
XValidation = XValidation(:,:,:,validationOrder);
YValidation = YValidation(validationOrder);
XTest = XTest(:,:,:,testOrder);
YTest = YTest(testOrder);

save("mixedModDataset_C4_2.mat", ...
  "XTrain", "YTrain", ...
  "XValidation", "YValidation", ...
  "XTest", "YTest", ...
  "mixedPairs", "baseModTypes", "alpha", "SNR", ...
  "channelType", "sps", "spf", "fs", "numFramesPerClass", ...
  "trainRatio", "validationRatio", "testRatio", "-v7.3");

disp("Saved mixedModDataset_C4_2.mat");
