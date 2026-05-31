%trainMixedModClassifierUSRPTuned Train close-range USRP tuned classifier
%   Run usrp_tuned/generateMixedModDatasetUSRPTuned.m before this script.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

datasetFile = "mixedModDataset_C4_2_usrp_tuned.mat";
outputNetworkFile = "trainedMixedModNet_C4_2_usrp_tuned.mat";
resumeNetworkFile = outputNetworkFile;
generalizedNetworkFile = "trainedMixedModNet_C4_2_generalized.mat";

% Options: "generalized-transfer", "scratch", "resume-usrp-tuned"
% The generalized AWGN model has already learned power-ratio variation, so
% it is a better starting point for the weak-user part of this tuned task.
trainingMode = "generalized-transfer";

if ~isfile(datasetFile)
  error("Dataset file %s was not found. Run usrp_tuned/generateMixedModDatasetUSRPTuned.m first.", datasetFile);
end

load(datasetFile, ...
  "XTrain", "YTrain", ...
  "XValidation", "YValidation", ...
  "mixedPairs", "baseModTypes", ...
  "alphaStrong", "alphaTrainRange", "alphaValidationRange", ...
  "alphaTestRange", "randomStrongWeakOrder", "SNR", "snrRange", ...
  "pathDelays", "averagePathGains", "kFactor", ...
  "maximumDopplerShift", "maximumClockOffset", ...
  "channelFramesPerRealization", ...
  "sps", "spf", "fs", "fc");

if ~exist("channelFramesPerRealization", "var")
  error("Dataset %s is an older USRP-tuned version. Regenerate it with usrp_tuned/generateMixedModDatasetUSRPTuned.m.", datasetFile);
end

mixedClassNames = categories(YTrain);
numClasses = numel(mixedClassNames);
if numClasses ~= 6
  error("Expected 6 mixed-modulation classes, found %d.", numClasses);
end

miniBatchSize = min(512, numel(YTrain));
validationFrequency = max(1, floor(numel(YTrain) / miniBatchSize));
executionEnvironment = "gpu";
if executionEnvironment == "gpu"
  parallel.gpu.enableCUDAForwardCompatibility(true);
  gpuInfo = gpuDevice();
  disp("Using GPU: " + string(gpuInfo.Name));
end

switch trainingMode
  case "resume-usrp-tuned"
    if isfile(resumeNetworkFile)
      resumeData = load(resumeNetworkFile, "trainedMixedNet");
      layers = resumeData.trainedMixedNet.Layers;
      initialLearnRate = 2e-4;
      maxEpochs = 20;
      learnRateDropPeriod = 8;
      learnRateDropFactor = 0.5;
      disp("Resuming USRP-tuned model from " + resumeNetworkFile);
    elseif isfile(generalizedNetworkFile)
      transferData = load(generalizedNetworkFile, "trainedMixedNet");
      layers = transferData.trainedMixedNet.Layers;
      initialLearnRate = 5e-4;
      maxEpochs = 25;
      learnRateDropPeriod = 8;
      learnRateDropFactor = 0.5;
      disp("Initializing USRP-tuned model from " + generalizedNetworkFile);
    else
      layers = helperModClassCNN(mixedClassNames, sps, spf);
      initialLearnRate = 2e-2;
      maxEpochs = 40;
      learnRateDropPeriod = 9;
      learnRateDropFactor = 0.1;
      disp("No prior mixed model found. Training USRP-tuned model from scratch.");
    end

  case "generalized-transfer"
    if ~isfile(generalizedNetworkFile)
      error("Generalized network file %s was not found.", generalizedNetworkFile);
    end
    transferData = load(generalizedNetworkFile, "trainedMixedNet");
    layers = transferData.trainedMixedNet.Layers;
    initialLearnRate = 5e-4;
    maxEpochs = 25;
    learnRateDropPeriod = 8;
    learnRateDropFactor = 0.5;
    disp("Initializing USRP-tuned model from " + generalizedNetworkFile);

  case "scratch"
    layers = helperModClassCNN(mixedClassNames, sps, spf);
    initialLearnRate = 5e-3;
    maxEpochs = 40;
    learnRateDropPeriod = 9;
    learnRateDropFactor = 0.1;
    disp("Training USRP-tuned model from scratch.");

  otherwise
    error("Unsupported trainingMode: %s", trainingMode);
end

options = trainingOptions('sgdm', ...
  'InitialLearnRate', initialLearnRate, ...
  'MaxEpochs', maxEpochs, ...
  'MiniBatchSize', miniBatchSize, ...
  'Shuffle', 'every-epoch', ...
  'Plots', 'training-progress', ...
  'Verbose', false, ...
  'ValidationData', {XValidation, YValidation}, ...
  'ValidationFrequency', validationFrequency, ...
  'LearnRateSchedule', 'piecewise', ...
  'LearnRateDropPeriod', learnRateDropPeriod, ...
  'LearnRateDropFactor', learnRateDropFactor, ...
  'ExecutionEnvironment', executionEnvironment);

trainedMixedNet = trainNetwork(XTrain, YTrain, layers, options);

save(outputNetworkFile, ...
  "trainedMixedNet", "mixedPairs", "baseModTypes", ...
  "alphaStrong", "alphaTrainRange", "alphaValidationRange", ...
  "alphaTestRange", "randomStrongWeakOrder", "SNR", "snrRange", ...
  "pathDelays", "averagePathGains", "kFactor", ...
  "maximumDopplerShift", "maximumClockOffset", ...
  "channelFramesPerRealization", ...
  "sps", "spf", "fs", "fc", "trainingMode", ...
  "initialLearnRate", "maxEpochs", "miniBatchSize", "executionEnvironment");

disp("Saved " + outputNetworkFile);
