%trainMixedModClassifierGeneralized Train or resume generalized classifier
%   Run generateMixedModDatasetGeneralized.m before this script. By default
%   this script resumes training from trainedMixedModNet_C4_2_generalized.mat
%   on mixedModDataset_C4_2_generalized.mat. If the generalized model file
%   does not exist, it trains a generalized model from scratch.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

datasetFile = "mixedModDataset_C4_2_generalized.mat";
resumeNetworkFile = "trainedMixedModNet_C4_2_generalized.mat";
outputNetworkFile = "trainedMixedModNet_C4_2_generalized.mat";

% Options: "resume-generalized", "scratch"
trainingMode = "resume-generalized";

if ~isfile(datasetFile)
  error("Dataset file %s was not found. Run generateMixedModDatasetGeneralized.m first.", datasetFile);
end

load(datasetFile, ...
  "XTrain", "YTrain", ...
  "XValidation", "YValidation", ...
  "mixedPairs", "baseModTypes", ...
  "powerRatioRange", "snrRange", "randomStrongWeakOrder", ...
  "sps", "spf", "fs");

mixedClassNames = categories(YTrain);
numClasses = numel(mixedClassNames);
if numClasses ~= 6
  error("Expected 6 mixed-modulation classes, found %d.", numClasses);
end

miniBatchSize = min(1024, numel(YTrain));
validationFrequency = max(1, floor(numel(YTrain) / miniBatchSize));
executionEnvironment = "gpu";
if executionEnvironment == "gpu"
  parallel.gpu.enableCUDAForwardCompatibility(true);
  gpuInfo = gpuDevice();
  disp("Using GPU: " + string(gpuInfo.Name));
end

switch trainingMode
  case "resume-generalized"
    if isfile(resumeNetworkFile)
      resumeData = load(resumeNetworkFile, "trainedMixedNet");
      layers = resumeData.trainedMixedNet.Layers;
      initialLearnRate = 5e-4;
      maxEpochs = 20;
      learnRateDropPeriod = 8;
      learnRateDropFactor = 0.5;
      disp("Resuming generalized model from " + resumeNetworkFile);
    else
      layers = helperModClassCNN(mixedClassNames, sps, spf);
      initialLearnRate = 2e-2;
      maxEpochs = 40;
      learnRateDropPeriod = 9;
      learnRateDropFactor = 0.1;
      disp("Generalized model file not found. Training from scratch.");
    end

  case "scratch"
    layers = helperModClassCNN(mixedClassNames, sps, spf);
    initialLearnRate = 2e-2;
    maxEpochs = 40;
    learnRateDropPeriod = 9;
    learnRateDropFactor = 0.1;
    disp("Training generalized model from scratch.");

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
  "powerRatioRange", "snrRange", "randomStrongWeakOrder", ...
  "sps", "spf", "fs", "trainingMode", "resumeNetworkFile", ...
  "initialLearnRate", "maxEpochs", "miniBatchSize", "executionEnvironment");

disp("Saved " + outputNetworkFile);
