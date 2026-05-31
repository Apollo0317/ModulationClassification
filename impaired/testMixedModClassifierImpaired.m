%testMixedModClassifierImpaired Evaluate impaired trained classifier
%   This script evaluates trainedMixedModNet_C4_2_impaired.mat on the saved
%   impaired test split and reports accuracy, per-class recall, and a
%   confusion chart.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

datasetFile = "mixedModDataset_C4_2_impaired.mat";
networkFile = "trainedMixedModNet_C4_2_impaired.mat";

if ~isfile(datasetFile)
  error("Dataset file %s was not found. Run generateMixedModDatasetImpaired.m first.", datasetFile);
end

if ~isfile(networkFile)
  error("Network file %s was not found. Run trainMixedModClassifierImpaired.m first.", networkFile);
end

load(datasetFile, "XTest", "YTest");
load(networkFile, "trainedMixedNet");

[YPred, scores] = classify(trainedMixedNet, XTest);
testAccuracy = mean(YPred == YTest);
disp("Impaired test accuracy: " + string(testAccuracy));

classNames = categories(YTest);
numClasses = numel(classNames);
numTestFrames = zeros(numClasses, 1);
recall = zeros(numClasses, 1);
meanConfidence = zeros(numClasses, 1);
maxScores = max(scores, [], 2);

for classIdx = 1:numClasses
  classMask = YTest == classNames{classIdx};
  numTestFrames(classIdx) = nnz(classMask);
  recall(classIdx) = mean(YPred(classMask) == YTest(classMask));
  meanConfidence(classIdx) = mean(maxScores(classMask));
end

perClassResults = table(categorical(classNames, classNames), ...
  numTestFrames, recall, meanConfidence, ...
  'VariableNames', {'Class', 'NumTestFrames', 'Recall', 'MeanConfidence'});
disp(perClassResults);

figure;
cm = confusionchart(YTest, YPred);
cm.Title = "Impaired Mixed-Modulation Test Confusion Matrix";
cm.RowSummary = "row-normalized";
