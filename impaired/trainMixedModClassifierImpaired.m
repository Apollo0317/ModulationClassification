%trainMixedModClassifierImpaired Train classifier on impaired dataset
%   Run generateMixedModDatasetImpaired.m before this script. This trains a
%   separate model and does not overwrite AWGN/generalized models.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

datasetFile = "mixedModDataset_C4_2_impaired.mat";
outputNetworkFile = "trainedMixedModNet_C4_2_impaired.mat";
resumeNetworkFile = "trainedMixedModNet_C4_2_impaired.mat";
generalizedNetworkFile = "trainedMixedModNet_C4_2_generalized.mat";

% Options: "resume-impaired", "generalized-transfer", "scratch"
trainingMode = "resume-impaired";

if ~isfile(datasetFile)
  error("Dataset file %s was not found. Run generateMixedModDatasetImpaired.m first.", datasetFile);
end

load(datasetFile, ...
  "XTrain", "YTrain", ...
  "XValidation", "YValidation", ...
  "mixedPairs", "baseModTypes", ...
  "powerRatioRange", "snrRange", "randomStrongWeakOrder", ...
  "enableDCRemoval", "enableCoarseCFOCorrection", ...
  "pathDelays", "averagePathGains", "kFactor", ...
  "maximumDopplerShift", "maximumClockOffset", ...
  "sps", "spf", "fs", "fc");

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
  case "resume-impaired"
    if isfile(resumeNetworkFile)
      resumeData = load(resumeNetworkFile, "trainedMixedNet");
      layers = resumeData.trainedMixedNet.Layers;
      initialLearnRate = 5e-4;
      maxEpochs = 20;
      learnRateDropPeriod = 8;
      learnRateDropFactor = 0.5;
      disp("Resuming impaired model from " + resumeNetworkFile);
    elseif isfile(generalizedNetworkFile)
      transferData = load(generalizedNetworkFile, "trainedMixedNet");
      layers = transferData.trainedMixedNet.Layers;
      initialLearnRate = 2e-3;
      maxEpochs = 30;
      learnRateDropPeriod = 8;
      learnRateDropFactor = 0.5;
      disp("Initializing impaired model from " + generalizedNetworkFile);
    else
      layers = helperModClassCNN(mixedClassNames, sps, spf);
      initialLearnRate = 2e-2;
      maxEpochs = 40;
      learnRateDropPeriod = 9;
      learnRateDropFactor = 0.1;
      disp("No prior mixed model found. Training impaired model from scratch.");
    end

  case "generalized-transfer"
    if ~isfile(generalizedNetworkFile)
      error("Generalized network file %s was not found.", generalizedNetworkFile);
    end
    transferData = load(generalizedNetworkFile, "trainedMixedNet");
    layers = transferData.trainedMixedNet.Layers;
    initialLearnRate = 2e-3;
    maxEpochs = 30;
    learnRateDropPeriod = 8;
    learnRateDropFactor = 0.5;
    disp("Initializing impaired model from " + generalizedNetworkFile);

  case "scratch"
    layers = helperModClassCNN(mixedClassNames, sps, spf);
    initialLearnRate = 2e-2;
    maxEpochs = 40;
    learnRateDropPeriod = 9;
    learnRateDropFactor = 0.1;
    disp("Training impaired model from scratch.");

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
  'ExecutionEnvironment', executionEnvironment ...
  );

trainedMixedNet = trainNetwork(XTrain, YTrain, layers, options);

save(outputNetworkFile, ...
  "trainedMixedNet", "mixedPairs", "baseModTypes", ...
  "powerRatioRange", "snrRange", "randomStrongWeakOrder", ...
  "enableDCRemoval", "enableCoarseCFOCorrection", ...
  "pathDelays", "averagePathGains", "kFactor", ...
  "maximumDopplerShift", "maximumClockOffset", ...
  "sps", "spf", "fs", "fc", "maxEpochs", "miniBatchSize", ...
  "executionEnvironment", "trainingMode", "resumeNetworkFile", ...
  "generalizedNetworkFile", "initialLearnRate");

disp("Saved " + outputNetworkFile);
