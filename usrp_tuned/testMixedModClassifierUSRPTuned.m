%testMixedModClassifierUSRPTuned Evaluate close-range USRP tuned classifier

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

datasetFile = "mixedModDataset_C4_2_usrp_tuned.mat";
networkFile = "trainedMixedModNet_C4_2_usrp_tuned.mat";

if ~isfile(datasetFile)
  error("Dataset file %s was not found. Run usrp_tuned/generateMixedModDatasetUSRPTuned.m first.", datasetFile);
end

if ~isfile(networkFile)
  error("Network file %s was not found. Run usrp_tuned/trainMixedModClassifierUSRPTuned.m first.", networkFile);
end

load(datasetFile, "XTest", "YTest");
load(networkFile, "trainedMixedNet");

[YPred, scores] = classify(trainedMixedNet, XTest);
testAccuracy = mean(YPred == YTest);
disp("USRP-tuned test accuracy: " + string(testAccuracy));

voteWindow = 20;
[YVoteTrue, YVotePred] = computeGroupedVotePredictions(scores, YTest, voteWindow);
votedAccuracy = mean(YVotePred == YVoteTrue);
disp("USRP-tuned " + string(voteWindow) + "-frame score-vote accuracy: " + ...
  string(votedAccuracy));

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
cm.Title = "USRP-Tuned Mixed-Modulation Test Confusion Matrix";
cm.RowSummary = "row-normalized";

figure;
cmVote = confusionchart(YVoteTrue, YVotePred);
cmVote.Title = "USRP-Tuned " + string(voteWindow) + ...
  "-Frame Score-Vote Confusion Matrix";
cmVote.RowSummary = "row-normalized";

function [voteTrueLabels, votePredLabels] = computeGroupedVotePredictions(...
  scores, labels, voteWindow)
classNames = categories(labels);
maxVotes = 0;

for trueClassIdx = 1:numel(classNames)
  classMask = labels == classNames{trueClassIdx};
  maxVotes = maxVotes + floor(nnz(classMask) / voteWindow);
end

voteTrueLabels = categorical(repmat(classNames(1), maxVotes, 1), classNames);
votePredLabels = categorical(repmat(classNames(1), maxVotes, 1), classNames);
voteIdx = 0;

for trueClassIdx = 1:numel(classNames)
  classMask = labels == classNames{trueClassIdx};
  classScores = scores(classMask,:);
  numGroups = floor(size(classScores, 1) / voteWindow);

  for groupIdx = 1:numGroups
    groupRange = (groupIdx - 1) * voteWindow + (1:voteWindow);
    meanScores = mean(classScores(groupRange,:), 1);
    [~, predictedClassIdx] = max(meanScores);
    voteIdx = voteIdx + 1;
    voteTrueLabels(voteIdx) = categorical(classNames(trueClassIdx), classNames);
    votePredLabels(voteIdx) = categorical(classNames(predictedClassIdx), classNames);
  end
end

voteTrueLabels = voteTrueLabels(1:voteIdx);
votePredLabels = votePredLabels(1:voteIdx);
end
