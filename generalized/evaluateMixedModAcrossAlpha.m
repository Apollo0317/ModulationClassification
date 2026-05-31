%evaluateMixedModAcrossAlpha Compare fixed-alpha and generalized models
%   This script evaluates the fixed-alpha baseline model and generalized
%   model on fresh independent test sets across alpha values. It supports
%   same-order and random-order strong/weak user tests.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

baselineNetworkFile = "trainedMixedModNet_C4_2.mat";
generalizedNetworkFile = "trainedMixedModNet_C4_2_generalized.mat";

if ~isfile(baselineNetworkFile)
  error("Baseline network file %s was not found. Run trainMixedModClassifier.m first.", baselineNetworkFile);
end

if ~isfile(generalizedNetworkFile)
  error("Generalized network file %s was not found. Run trainMixedModClassifierGeneralized.m first.", generalizedNetworkFile);
end

load(baselineNetworkFile, "trainedMixedNet", "mixedPairs", "sps", "spf", "fs");
fixedAlphaNet = trainedMixedNet;

load(generalizedNetworkFile, "trainedMixedNet");
generalizedNet = trainedMixedNet;

alphaTestList = [0.5 0.6 0.7 0.8 0.9];
SNRTest = 25;
numFreshFramesPerClass = 200;

disp("Same-order test: strong/weak order follows mixedPairs columns.");
sameOrderResults = evaluateAlphaList(fixedAlphaNet, generalizedNet, mixedPairs, ...
  sps, spf, fs, alphaTestList, SNRTest, numFreshFramesPerClass, false);
disp(sameOrderResults);

disp("Random-order test: strong/weak order is randomized per sample.");
randomOrderResults = evaluateAlphaList(fixedAlphaNet, generalizedNet, mixedPairs, ...
  sps, spf, fs, alphaTestList, SNRTest, numFreshFramesPerClass, true);
disp(randomOrderResults);

function results = evaluateAlphaList(fixedAlphaNet, generalizedNet, mixedPairs, ...
  sps, spf, fs, alphaTestList, SNRTest, numFreshFramesPerClass, randomOrder)

numAlpha = numel(alphaTestList);
fixedAccuracy = zeros(numAlpha, 1);
generalizedAccuracy = zeros(numAlpha, 1);

for alphaIdx = 1:numAlpha
  alphaTest = alphaTestList(alphaIdx);
  fprintf("Generating alpha %.2f test set...\n", alphaTest);

  [XFresh, YFresh] = generateFreshAlphaTestSet(mixedPairs, sps, spf, fs, ...
    alphaTest, SNRTest, numFreshFramesPerClass, randomOrder);

  [fixedAccuracy(alphaIdx), fixedRecall] = evaluateNetwork( ...
    fixedAlphaNet, XFresh, YFresh);
  [generalizedAccuracy(alphaIdx), generalizedRecall] = evaluateNetwork( ...
    generalizedNet, XFresh, YFresh);

  fprintf("Alpha %.2f per-class recall\n", alphaTest);
  recallTable = table(categories(YFresh), fixedRecall, generalizedRecall, ...
    'VariableNames', {'Class', 'FixedAlphaRecall', 'GeneralizedRecall'});
  disp(recallTable);
end

results = table(alphaTestList(:), fixedAccuracy, generalizedAccuracy, ...
  'VariableNames', {'Alpha', 'FixedAlphaAccuracy', 'GeneralizedAccuracy'});
end

function [XFresh, YFresh] = generateFreshAlphaTestSet(mixedPairs, sps, spf, fs, ...
  alphaTest, SNRTest, numFramesPerClass, randomOrder)

mixedClassNames = mixedPairs(:,1) + "+" + mixedPairs(:,2);
numClasses = size(mixedPairs, 1);
numFrames = numClasses * numFramesPerClass;

XFresh = zeros(1, spf, 2, numFrames, "single");
YFresh = categorical(repmat(mixedClassNames(1), numFrames, 1), mixedClassNames);

cfg = struct();
cfg.sps = sps;
cfg.spf = spf;
cfg.fs = fs;
cfg.alpha = alphaTest;
cfg.SNR = SNRTest;
cfg.transDelay = 32;

frameOffset = 0;
for classIdx = 1:numClasses
  modType1 = mixedPairs(classIdx, 1);
  modType2 = mixedPairs(classIdx, 2);
  className = mixedClassNames(classIdx);
  frameRange = frameOffset + (1:numFramesPerClass);

  for frameIdx = 1:numFramesPerClass
    if randomOrder && rand < 0.5
      strongMod = modType2;
      weakMod = modType1;
    else
      strongMod = modType1;
      weakMod = modType2;
    end

    XFresh(:,:,:,frameRange(frameIdx)) = ...
      helperMixedModClassFrameGenerator(strongMod, weakMod, cfg);
  end

  YFresh(frameRange) = categorical(repmat(className, numFramesPerClass, 1), ...
    mixedClassNames);
  frameOffset = frameOffset + numFramesPerClass;
end

testOrder = randperm(numFrames);
XFresh = XFresh(:,:,:,testOrder);
YFresh = YFresh(testOrder);
end

function [accuracy, recall] = evaluateNetwork(net, XTest, YTest)
YPred = classify(net, XTest);
accuracy = mean(YPred == YTest);

classNames = categories(YTest);
numClasses = numel(classNames);
recall = zeros(numClasses, 1);
for classIdx = 1:numClasses
  classMask = YTest == classNames{classIdx};
  recall(classIdx) = mean(YPred(classMask) == YTest(classMask));
end
end
