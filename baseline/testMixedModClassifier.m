%testMixedModClassifier Evaluate the C(4,2) mixed-modulation classifier
%   This script evaluates the trained network on the saved hold-out test
%   split and on a freshly generated independent random test set.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

datasetFile = "mixedModDataset_C4_2.mat";
networkFile = "trainedMixedModNet_C4_2.mat";
numFreshFramesPerClass = 200;

if ~isfile(datasetFile)
  error("Dataset file %s was not found. Run generateMixedModDataset.m first.", datasetFile);
end

if ~isfile(networkFile)
  error("Network file %s was not found. Run trainMixedModClassifier.m first.", networkFile);
end

load(datasetFile, "XTest", "YTest", "mixedPairs", ...
  "alpha", "SNR", "sps", "spf", "fs");
load(networkFile, "trainedMixedNet");

evaluateMixedModTestSet(trainedMixedNet, XTest, YTest, ...
  "Saved hold-out test set", true);

rng('shuffle');

cfg = struct();
cfg.sps = sps;
cfg.spf = spf;
cfg.fs = fs;
cfg.alpha = alpha-0.1;
cfg.SNR = SNR;
cfg.transDelay = 32;

[XFreshTest, YFreshTest] = generateFreshMixedTestSet(mixedPairs, cfg, ...
  numFreshFramesPerClass);

evaluateMixedModTestSet(trainedMixedNet, XFreshTest, YFreshTest, ...
  "Fresh independent random test set", true);

plotMixedConstellationExamples(XFreshTest, YFreshTest, ...
  "Fresh Independent Mixed-Modulation Test Frames");

function [XTestNew, YTestNew] = generateFreshMixedTestSet(mixedPairs, cfg, numFramesPerClass)
mixedClassNames = mixedPairs(:,1) + "+" + mixedPairs(:,2);
numClasses = size(mixedPairs, 1);
numFrames = numClasses * numFramesPerClass;

XTestNew = zeros(1, cfg.spf, 2, numFrames, "single");
YTestNew = categorical(repmat(mixedClassNames(1), numFrames, 1), mixedClassNames);

frameOffset = 0;
for classIdx = 1:numClasses
  modType1 = mixedPairs(classIdx, 1);
  modType2 = mixedPairs(classIdx, 2);
  className = mixedClassNames(classIdx);
  frameRange = frameOffset + (1:numFramesPerClass);

  fprintf("Generating fresh %s test frames (%d/%d)...\n", ...
    className, classIdx, numClasses);

  for frameIdx = 1:numFramesPerClass
    XTestNew(:,:,:,frameRange(frameIdx)) = ...
      helperMixedModClassFrameGenerator(modType1, modType2, cfg);
  end

  YTestNew(frameRange) = categorical(repmat(className, numFramesPerClass, 1), ...
    mixedClassNames);
  frameOffset = frameOffset + numFramesPerClass;
end

testOrder = randperm(numFrames);
XTestNew = XTestNew(:,:,:,testOrder);
YTestNew = YTestNew(testOrder);
end

function evaluateMixedModTestSet(trainedMixedNet, XTestSet, YTestSet, testSetName, showChart)
YPred = classify(trainedMixedNet, XTestSet);
testAccuracy = mean(YPred == YTestSet);

disp(testSetName + " accuracy: " + string(testAccuracy));

classNames = categories(YTestSet);
numClasses = numel(classNames);
numTestFrames = zeros(numClasses, 1);
recall = zeros(numClasses, 1);

for classIdx = 1:numClasses
  classMask = YTestSet == classNames{classIdx};
  numTestFrames(classIdx) = nnz(classMask);
  recall(classIdx) = mean(YPred(classMask) == YTestSet(classMask));
end

perClassResults = table(categorical(classNames, classNames), ...
  numTestFrames, recall, ...
  'VariableNames', {'Class', 'NumTestFrames', 'Recall'});
disp(perClassResults);

if showChart
  figure;
  confusionchart(YTestSet, YPred);
  title(testSetName + " Confusion Matrix");
end
end

function plotMixedConstellationExamples(XTestSet, YTestSet, figureTitle)
classNames = categories(YTestSet);
numPlots = min(numel(classNames), 6);
figure;
for classIdx = 1:numPlots
  sampleIdx = find(YTestSet == classNames{classIdx}, 1);
  frameI = squeeze(XTestSet(1,:,1,sampleIdx));
  frameQ = squeeze(XTestSet(1,:,2,sampleIdx));

  subplot(2, ceil(numPlots / 2), classIdx);
  plot(frameI, frameQ, ".");
  axis equal;
  grid on;
  title(classNames{classIdx});
  xlabel("I");
  ylabel("Q");
end
sgtitle(figureTitle);
end
