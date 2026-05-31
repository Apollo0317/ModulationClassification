%generateMixedModDatasetGeneralized Generate generalized C(4,2) dataset
%   This script creates a six-class unordered mixed-modulation dataset with
%   randomized strong/weak ordering, power ratio, and SNR. The output uses
%   the original example CNN input format: [1, SPF, 2, NumFrames].

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

rng(23456);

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
channelType = "AWGN";

numFramesPerClass = 5000;
trainRatio = 0.70;
validationRatio = 0.15;
testRatio = 0.15;

powerRatioRange = [1 9];
snrRange = [0 30];
randomStrongWeakOrder = true;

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

cfg = struct();
cfg.sps = sps;
cfg.spf = spf;
cfg.fs = fs;
cfg.transDelay = 32;

trainOffset = 0;
validationOffset = 0;
testOffset = 0;

for classIdx = 1:numClasses
  modType1 = mixedPairs(classIdx, 1);
  modType2 = mixedPairs(classIdx, 2);
  className = mixedClassNames(classIdx);

  fprintf("Generating generalized %s frames (%d/%d)...\n", ...
    className, classIdx, numClasses);

  XClass = zeros(1, spf, 2, numFramesPerClass, "single");
  alphaClass = zeros(numFramesPerClass, 1);
  snrClass = zeros(numFramesPerClass, 1);
  powerRatioClass = zeros(numFramesPerClass, 1);
  strongModClass = strings(numFramesPerClass, 1);
  weakModClass = strings(numFramesPerClass, 1);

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

    cfg.alpha = alphaStrong;
    cfg.SNR = sampleSNR;

    XClass(:,:,:,frameIdx) = ...
      helperMixedModClassFrameGenerator(strongMod, weakMod, cfg);

    alphaClass(frameIdx) = alphaStrong;
    snrClass(frameIdx) = sampleSNR;
    powerRatioClass(frameIdx) = rho;
    strongModClass(frameIdx) = strongMod;
    weakModClass(frameIdx) = weakMod;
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

XValidation = XValidation(:,:,:,validationOrder);
YValidation = YValidation(validationOrder);
alphaValidation = alphaValidation(validationOrder);
snrValidation = snrValidation(validationOrder);
powerRatioValidation = powerRatioValidation(validationOrder);
strongModValidation = strongModValidation(validationOrder);
weakModValidation = weakModValidation(validationOrder);

XTest = XTest(:,:,:,testOrder);
YTest = YTest(testOrder);
alphaTest = alphaTest(testOrder);
snrTest = snrTest(testOrder);
powerRatioTest = powerRatioTest(testOrder);
strongModTest = strongModTest(testOrder);
weakModTest = weakModTest(testOrder);

save("mixedModDataset_C4_2_generalized.mat", ...
  "XTrain", "YTrain", ...
  "XValidation", "YValidation", ...
  "XTest", "YTest", ...
  "mixedPairs", "baseModTypes", ...
  "channelType", "sps", "spf", "fs", "numFramesPerClass", ...
  "trainRatio", "validationRatio", "testRatio", ...
  "powerRatioRange", "snrRange", "randomStrongWeakOrder", ...
  "alphaTrain", "alphaValidation", "alphaTest", ...
  "snrTrain", "snrValidation", "snrTest", ...
  "strongModTrain", "strongModValidation", "strongModTest", ...
  "weakModTrain", "weakModValidation", "weakModTest", ...
  "powerRatioTrain", "powerRatioValidation", "powerRatioTest", "-v7.3");

disp("Saved mixedModDataset_C4_2_generalized.mat");
