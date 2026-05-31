%trainMixedModClassifier Train the C(4,2) mixed-modulation classifier
%   Run generateMixedModDataset.m before this script. This script reuses
%   the original example CNN and SGDM training option helper.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

datasetFile = "mixedModDataset_C4_2.mat";
if ~isfile(datasetFile)
  error("Dataset file %s was not found. Run generateMixedModDataset.m first.", datasetFile);
end

load(datasetFile, ...
  "XTrain", "YTrain", ...
  "XValidation", "YValidation", ...
  "mixedPairs", "baseModTypes", "alpha", "SNR", "sps", "spf", "fs");

mixedClassNames = categories(YTrain);
numClasses = numel(mixedClassNames);
if numClasses ~= 6
  error("Expected 6 mixed-modulation classes, found %d.", numClasses);
end

layers = helperModClassCNN(mixedClassNames, sps, spf);

maxEpochs = 20;
miniBatchSize = min(1024, numel(YTrain));

options = helperModClassTrainingOptions(maxEpochs, miniBatchSize, ...
  numel(YTrain), XValidation, YValidation);

trainedMixedNet = trainNetwork(XTrain, YTrain, layers, options);

save("trainedMixedModNet_C4_2.mat", ...
  "trainedMixedNet", "mixedPairs", "baseModTypes", ...
  "alpha", "SNR", "sps", "spf", "fs");

disp("Saved trainedMixedModNet_C4_2.mat");
