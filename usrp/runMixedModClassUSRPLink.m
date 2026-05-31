%runMixedModClassUSRPLink Two-computer USRP mixed-modulation link
%   Use this single entry script on two computers. Set radioMode = "tx" on
%   the transmit computer and radioMode = "rx" on the receive/classifier
%   computer. This script is designed for one USRP N2xx per computer.

clear;
clc;

projectRoot = setupMixedModPaths();
cd(projectRoot);

radioMode = "rx";          % "tx" or "rx"
usrpPlatform = "N200/N210/USRP2";

centerFrequency = 902e6;
fs = 200e3;
sps = 8;
spf = 1024;
rxSamplesPerFrame = 4 * spf;

txGain = 15;
rxGain = 20;
masterClockRate = 100e6;

% Match the current USRP-tuned dataset test range around alpha 0.6-0.7.
alphaStrong = 0.65;
randomStrongWeakOrder = false;
txClassHoldTime = 12;      % seconds per mixed class
rxNumFrames = inf;
rxPauseDuration = 0;
rxNoisePowerThreshold = 0.01;
rxEnableDCRemoval = true;
rxEnableCoarseCFOCorrection = false;
rxDiagnosticInterval = 20;
rxVoteWindow = 20;
rxStablePrintInterval = 10;

modelFile = "trainedMixedModNet_C4_2_usrp_tuned.mat";
if ~isfile(modelFile)
  modelFile = "trainedMixedModNet_C4_2_generalized.mat";
end
if ~isfile(modelFile)
  modelFile = "trainedMixedModNet_C4_2.mat";
end

mixedPairs = [
  "BPSK" "QPSK"
  "BPSK" "8PSK"
  "BPSK" "16QAM"
  "QPSK" "8PSK"
  "QPSK" "16QAM"
  "8PSK" "16QAM"
  ];

switch radioMode
  case "tx"
    runUSRPMixedModTx(usrpPlatform, masterClockRate, centerFrequency, fs, ...
      txGain, sps, spf, mixedPairs, alphaStrong, randomStrongWeakOrder, ...
      txClassHoldTime);

  case "rx"
    runUSRPMixedModRxClassifier(usrpPlatform, masterClockRate, ...
      centerFrequency, fs, rxGain, spf, rxSamplesPerFrame, modelFile, rxNumFrames, ...
      rxPauseDuration, rxNoisePowerThreshold, rxEnableDCRemoval, ...
      rxEnableCoarseCFOCorrection, rxDiagnosticInterval, rxVoteWindow, ...
      rxStablePrintInterval);

  otherwise
    error("Unsupported radioMode: %s. Use ""tx"" or ""rx"".", radioMode);
end

function runUSRPMixedModTx(usrpPlatform, masterClockRate, centerFrequency, fs, ...
  txGain, sps, spf, mixedPairs, alphaStrong, randomStrongWeakOrder, ...
  txClassHoldTime)

if helperIsUSRPInstalled() ~= true
  error("USRP support package is not installed.");
end

txRadioInfo = findsdru();
idx = contains({txRadioInfo.Platform}, usrpPlatform);
txRadioInfo = txRadioInfo(idx);
if isempty(txRadioInfo)
  error("No USRP radio found for platform %s.", usrpPlatform);
end

txRadio = comm.SDRuTransmitter("Platform", txRadioInfo(1).Platform);
configureUSRPAddress(txRadio, txRadioInfo(1));
txRadio.MasterClockRate = masterClockRate;
txRadio.InterpolationFactor = masterClockRate / fs;
txRadio.CenterFrequency = centerFrequency;
txRadio.Gain = txGain;

txRadio %#ok<NOPRT>

mixedClassNames = mixedPairs(:,1) + "+" + mixedPairs(:,2);
numClasses = size(mixedPairs, 1);

rng(1235);
cleanupObj = onCleanup(@() release(txRadio));

while true
  for classIdx = 1:numClasses
    modType1 = mixedPairs(classIdx, 1);
    modType2 = mixedPairs(classIdx, 2);

    if randomStrongWeakOrder && rand < 0.5
      strongMod = modType2;
      weakMod = modType1;
    else
      strongMod = modType1;
      weakMod = modType2;
    end

    txWaveform = generateMixedUSRPTxWaveform(strongMod, weakMod, ...
      alphaStrong, sps, spf, fs);

    fprintf("TX class %s, strong=%s, weak=%s, alpha=%.2f\n", ...
      mixedClassNames(classIdx), strongMod, weakMod, alphaStrong);

    tic;
    while toc < txClassHoldTime
      underrun = txRadio(txWaveform);
      if underrun
        disp("USRP transmitter underrun detected.")
      end
    end
  end
end
end

function runUSRPMixedModRxClassifier(usrpPlatform, masterClockRate, ...
  centerFrequency, fs, rxGain, ~, samplesPerFrame, modelFile, rxNumFrames, ...
  pauseDuration, noisePowerThreshold, enableDCRemoval, ...
  enableCoarseCFOCorrection, diagnosticInterval, voteWindow, ...
  stablePrintInterval)

if helperIsUSRPInstalled() ~= true
  error("USRP support package is not installed.");
end

if ~isfile(modelFile)
  error("Model file %s was not found.", modelFile);
end

rxRadioInfo = findsdru();
idx = contains({rxRadioInfo.Platform}, usrpPlatform);
rxRadioInfo = rxRadioInfo(idx);
if isempty(rxRadioInfo)
  error("No USRP radio found for platform %s.", usrpPlatform);
end

modelData = load(modelFile, "trainedMixedNet");
trainedMixedNet = modelData.trainedMixedNet;
classNames = string(trainedMixedNet.Layers(end).Classes);
scoreHistory = zeros(voteWindow, numel(classNames));
scoreHistoryCount = 0;
lastStableName = "";

rxRadio = comm.SDRuReceiver("Platform", rxRadioInfo(1).Platform);
configureUSRPAddress(rxRadio, rxRadioInfo(1));
rxRadio.MasterClockRate = masterClockRate;
rxRadio.DecimationFactor = masterClockRate / fs;
rxRadio.CenterFrequency = centerFrequency;
rxRadio.Gain = rxGain;
rxRadio.SamplesPerFrame = samplesPerFrame;
rxRadio.EnableBurstMode = true;
rxRadio.NumFramesInBurst = 1;
rxRadio.OutputDataType = 'single';

rxRadio %#ok<NOPRT>
fprintf("RX using model %s\n", modelFile);
fprintf("RX voteWindow=%d, DCRemoval=%d, CoarseCFOCorrection=%d\n", ...
  voteWindow, enableDCRemoval, enableCoarseCFOCorrection);

cleanupObj = onCleanup(@() release(rxRadio));

frameIdx = 1;
while frameIdx <= rxNumFrames
  rxRaw = rxRadio();
  rxRaw = rxRaw(:);

  if numel(rxRaw) < samplesPerFrame
    warning("Received frame has fewer than %d samples. Skipping.", ...
      samplesPerFrame);
    continue
  end

  rxRaw = rxRaw(1:samplesPerFrame);
  rawPower = mean(abs(rxRaw).^2);
  peakAmp = max(abs(rxRaw));
  dcOffset = abs(mean(rxRaw));

  if rawPower < noisePowerThreshold
    if mod(frameIdx, diagnosticInterval) == 1
      fprintf("RX frame %d: no signal, rawPower %.4g, peak %.4g, dc %.4g\n", ...
        frameIdx, rawPower, peakAmp, dcOffset);
    end
    frameIdx = frameIdx + 1;
    pause(pauseDuration);
    continue
  end

  rx = preprocessUSRPRxFrame(rxRaw, fs, enableDCRemoval, ...
    enableCoarseCFOCorrection);

  framePower = mean(abs(rx).^2);
  if framePower > 0
    rx = rx / sqrt(framePower);
  end

  reshapedRx = single(helperModClassGetNNFrames(rx));
  if isempty(reshapedRx)
    warning("No NN frames extracted from received buffer. Skipping.");
    continue
  end

  [predictedLabels, scores] = classify(trainedMixedNet, reshapedRx);

  for nnFrameIdx = 1:size(reshapedRx, 4)
    scoreHistoryCount = scoreHistoryCount + 1;
    historyIdx = mod(scoreHistoryCount - 1, voteWindow) + 1;
    scoreHistory(historyIdx,:) = scores(nnFrameIdx,:);
  end

  frameScores = mean(scores, 1);
  [confidence, predictedIdx] = max(frameScores);
  predictedName = classNames(predictedIdx);
  instantNames = string(predictedLabels);

  validHistoryCount = min(scoreHistoryCount, voteWindow);
  meanScores = mean(scoreHistory(1:validHistoryCount,:), 1);
  [votedConfidence, votedIdx] = max(meanScores);
  votedName = classNames(votedIdx);
  stableReady = validHistoryCount >= voteWindow;
  stableChanged = stableReady && (votedName ~= lastStableName);
  stablePeriodic = stableReady && mod(frameIdx, stablePrintInterval) == 1;

  if mod(frameIdx, diagnosticInterval) == 1
    cfoHz = estimateCoarseCFOHz(rxRaw - mean(rxRaw), fs);
    fprintf("RX diag %d: buffer=%s %.3f, voted=%s %.3f/%d, nnFrames=%d, rawPower %.4g, peak %.4g, dc %.4g, cfo %.1f Hz\n", ...
      frameIdx, predictedName, confidence, votedName, votedConfidence, ...
      validHistoryCount, size(reshapedRx, 4), rawPower, peakAmp, dcOffset, cfoHz);
  end

  if ~stableReady
    fprintf("RX warming vote %d/%d: buffer=%s %.3f, first=%s\n", ...
      validHistoryCount, voteWindow, predictedName, confidence, instantNames(1));
  elseif stableChanged || stablePeriodic
    fprintf("RX stable: %s, confidence %.3f, frame %d\n", ...
      votedName, votedConfidence, frameIdx);
    lastStableName = votedName;
  end

  frameIdx = frameIdx + 1;
  pause(pauseDuration);
end
end

function rxOut = preprocessUSRPRxFrame(rxIn, fs, enableDCRemoval, ...
  enableCoarseCFOCorrection)

rxOut = rxIn(:);

if enableDCRemoval
  rxOut = rxOut - mean(rxOut);
end

if enableCoarseCFOCorrection
  cfoHz = estimateCoarseCFOHz(rxOut, fs);
  n = (0:numel(rxOut)-1).';
  rxOut = rxOut .* exp(-1j * 2 * pi * cfoHz / fs * n);
end
end

function cfoHz = estimateCoarseCFOHz(rx, fs)
rx = rx(:);
if numel(rx) < 2 || mean(abs(rx).^2) == 0
  cfoHz = 0;
  return
end

phaseStep = angle(sum(conj(rx(1:end-1)) .* rx(2:end)));
cfoHz = phaseStep * fs / (2 * pi);

maxCorrectionHz = 0.1 * fs;
cfoHz = max(min(cfoHz, maxCorrectionHz), -maxCorrectionHz);
end

function configureUSRPAddress(radioObj, radioInfo)
switch radioInfo.Platform
  case {"B200", "B210"}
    radioObj.SerialNum = radioInfo.SerialNum;
  case {"N200/N210/USRP2", "X300", "X310"}
    radioObj.IPAddress = radioInfo.IPAddress;
  otherwise
    error("Unsupported USRP platform: %s", radioInfo.Platform);
end
end

function y = generateMixedUSRPTxWaveform(strongMod, weakMod, alphaStrong, ...
  sps, spf, fs)

txSpf = 16 * spf;

srcStrong = helperModClassGetSource(strongMod, sps, txSpf, fs);
srcWeak = helperModClassGetSource(weakMod, sps, txSpf, fs);
modStrong = helperModClassGetModulator(strongMod, sps, fs);
modWeak = helperModClassGetModulator(weakMod, sps, fs);

sigStrong = modStrong(srcStrong());
sigWeak = modWeak(srcWeak());

sigLength = min(numel(sigStrong), numel(sigWeak));
sigStrong = sigStrong(1:sigLength);
sigWeak = sigWeak(1:sigLength);

sigStrong = sigStrong ./ sqrt(mean(abs(sigStrong).^2));
sigWeak = sigWeak ./ sqrt(mean(abs(sigWeak).^2));

y = sqrt(alphaStrong) .* sigStrong + sqrt(1 - alphaStrong) .* sigWeak;
y = y ./ sqrt(mean(abs(y).^2));

maxVal = max(max(abs(real(y))), max(abs(imag(y))));
if maxVal > 0
  y = y * 0.7 / maxVal;
end

y = complex(single(real(y)), single(imag(y)));
end
