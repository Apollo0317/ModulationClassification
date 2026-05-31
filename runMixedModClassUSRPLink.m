%runMixedModClassUSRPLink Two-computer USRP mixed-modulation link
%   Use this single entry script on two computers. Set radioMode = "tx" on
%   the transmit computer and radioMode = "rx" on the receive/classifier
%   computer. This script is designed for one USRP N2xx per computer.

clear;
clc;

radioMode = "rx";          % "tx" or "rx"
usrpPlatform = "N200/N210/USRP2";

centerFrequency = 902e6;
fs = 200e3;
sps = 8;
spf = 1024;

txGain = 15;
rxGain = 20;
masterClockRate = 100e6;

alphaStrong = 0.8;
randomStrongWeakOrder = false;
txClassHoldTime = 10;      % seconds per mixed class
rxNumFrames = inf;
rxPauseDuration = 0.05;
rxNoisePowerThreshold = 0.01;
rxEnableDCRemoval = true;
rxEnableCoarseCFOCorrection = true;
rxDiagnosticInterval = 10;

modelFile = "trainedMixedModNet_C4_2_generalized.mat";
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
      centerFrequency, fs, rxGain, spf, modelFile, rxNumFrames, ...
      rxPauseDuration, rxNoisePowerThreshold, rxEnableDCRemoval, ...
      rxEnableCoarseCFOCorrection, rxDiagnosticInterval);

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
  centerFrequency, fs, rxGain, spf, modelFile, rxNumFrames, pauseDuration, ...
  noisePowerThreshold, enableDCRemoval, enableCoarseCFOCorrection, ...
  diagnosticInterval)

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

rxRadio = comm.SDRuReceiver("Platform", rxRadioInfo(1).Platform);
configureUSRPAddress(rxRadio, rxRadioInfo(1));
rxRadio.MasterClockRate = masterClockRate;
rxRadio.DecimationFactor = masterClockRate / fs;
rxRadio.CenterFrequency = centerFrequency;
rxRadio.Gain = rxGain;
rxRadio.SamplesPerFrame = spf;
rxRadio.EnableBurstMode = true;
rxRadio.NumFramesInBurst = 1;
rxRadio.OutputDataType = 'single';

rxRadio %#ok<NOPRT>

cleanupObj = onCleanup(@() release(rxRadio));

frameIdx = 1;
while frameIdx <= rxNumFrames
  rxRaw = rxRadio();
  rxRaw = rxRaw(:);

  if numel(rxRaw) < spf
    warning("Received frame has fewer than %d samples. Skipping.", spf);
    continue
  end

  rxRaw = rxRaw(1:spf);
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

  reshapedRx = zeros(1, spf, 2, 1, "single");
  reshapedRx(1,:,1,1) = real(rx(1:spf));
  reshapedRx(1,:,2,1) = imag(rx(1:spf));

  [predictedLabel, scores] = classify(trainedMixedNet, reshapedRx);
  confidence = max(scores, [], 2);
  predictedName = string(predictedLabel);

  if mod(frameIdx, diagnosticInterval) == 1
    cfoHz = estimateCoarseCFOHz(rxRaw - mean(rxRaw), fs);
    fprintf("RX frame %d: %s, confidence %.3f, rawPower %.4g, peak %.4g, dc %.4g, cfo %.1f Hz\n", ...
      frameIdx, predictedName, confidence, rawPower, peakAmp, dcOffset, cfoHz);
  else
    fprintf("RX frame %d: %s, confidence %.3f\n", ...
      frameIdx, predictedName, confidence);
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

transientDelay = 4 * sps;
sigStrong = sigStrong(transientDelay+1:end, 1);
sigWeak = sigWeak(transientDelay+1:end, 1);

sigLength = min(numel(sigStrong), numel(sigWeak));
sigStrong = sigStrong(1:sigLength);
sigWeak = sigWeak(1:sigLength);

sigStrong = sigStrong ./ sqrt(mean(abs(sigStrong).^2));
sigWeak = sigWeak ./ sqrt(mean(abs(sigWeak).^2));

y = sqrt(alphaStrong) .* sigStrong + sqrt(1 - alphaStrong) .* sigWeak;

maxVal = max(max(abs(real(y))), max(abs(imag(y))));
if maxVal > 0
  y = y * 0.7 / maxVal;
end

y = complex(single(real(y)), single(imag(y)));
end
