% Generate filter outputs and FFT spectra for QPSK, 8-PSK, and 64-QAM.
% Results are saved under the Result folder.

clear; clc; close all;
rng(2026);

resultDir = fullfile(pwd, "Result");
if ~exist(resultDir, "dir")
  mkdir(resultDir);
end

sps = 8;                 % Samples per symbol
spf = 1024;              % Samples per frame
fs = 200e3;              % Sample rate (Hz)
numSymbols = spf / sps;
rolloff = 0.35;
filterSpan = 4;
filterCoeffs = rcosdesign(rolloff, filterSpan, sps);

modConfigs = struct( ...
  "name", {"QPSK", "8-PSK", "64-QAM"}, ...
  "fileStem", {"QPSK", "8PSK", "64QAM"}, ...
  "M", {4, 8, 64});

allOutputs = struct([]);

for idx = 1:numel(modConfigs)
  cfg = modConfigs(idx);
  data = randi([0 cfg.M - 1], numSymbols, 1);

  switch cfg.name
    case "QPSK"
      symbols = pskmod(data, cfg.M, pi/4);
    case "8-PSK"
      symbols = pskmod(data, cfg.M);
    case "64-QAM"
      symbols = qammod(data, cfg.M, "UnitAveragePower", true);
    otherwise
      error("Unsupported modulation type: %s", cfg.name);
  end

  % Pulse shaping output required by the assignment.
  output = filter(filterCoeffs, 1, upsample(symbols, sps));

  nfft = 4096;
  spectrum = fftshift(fft(output, nfft));
  spectrumDb = 20 * log10(abs(spectrum) / max(abs(spectrum)) + eps);
  timeMs = 1e3 * (0:numel(output)-1)' / fs;
  freqKHz = ((-nfft/2):(nfft/2-1))' * fs / nfft / 1e3;

  allOutputs(idx).modulation = cfg.name; %#ok<SAGROW>
  allOutputs(idx).inputData = data;
  allOutputs(idx).symbols = symbols;
  allOutputs(idx).filterOutput = output;
  allOutputs(idx).frequencyKHz = freqKHz;
  allOutputs(idx).spectrumDb = spectrumDb;

  timeFig = figure("Name", cfg.name + " time domain", "Color", "w");
  plot(timeMs, real(output), "LineWidth", 1.0); hold on;
  plot(timeMs, imag(output), "LineWidth", 1.0); hold off;
  grid on;
  xlabel("Time (ms)");
  ylabel("Amplitude");
  title(cfg.name + " filter output in time domain");
  legend("In-phase", "Quadrature", "Location", "best");
  hideAxesToolbars(timeFig);
  print(timeFig, fullfile(resultDir, cfg.fileStem + "_time_domain.png"), ...
    "-dpng", "-r150");
  close(timeFig);

  spectrumFig = figure("Name", cfg.name + " spectrum", "Color", "w");
  plot(freqKHz, spectrumDb, "LineWidth", 1.0);
  grid on;
  xlabel("Frequency (kHz)");
  ylabel("Magnitude (dB)");
  title(cfg.name + " FFT spectrum");
  ylim([-80 5]);
  hideAxesToolbars(spectrumFig);
  print(spectrumFig, fullfile(resultDir, cfg.fileStem + "_spectrum.png"), ...
    "-dpng", "-r150");
  close(spectrumFig);
end

summaryFig = figure("Name", "Filter outputs and FFT spectra", ...
  "Color", "w", "Position", [100 100 1100 760]);
for idx = 1:numel(allOutputs)
  output = allOutputs(idx).filterOutput;
  timeMs = 1e3 * (0:numel(output)-1)' / fs;

  subplot(numel(allOutputs), 2, 2*idx - 1);
  plot(timeMs, real(output), "LineWidth", 1.0); hold on;
  plot(timeMs, imag(output), "LineWidth", 1.0); hold off;
  grid on;
  xlabel("Time (ms)");
  ylabel("Amplitude");
  title(allOutputs(idx).modulation + " time domain");
  legend("I", "Q", "Location", "best");

  subplot(numel(allOutputs), 2, 2*idx);
  plot(allOutputs(idx).frequencyKHz, allOutputs(idx).spectrumDb, ...
    "LineWidth", 1.0);
  grid on;
  xlabel("Frequency (kHz)");
  ylabel("Magnitude (dB)");
  title(allOutputs(idx).modulation + " FFT spectrum");
  ylim([-80 5]);
end
hideAxesToolbars(summaryFig);
print(summaryFig, fullfile(resultDir, "filter_outputs_summary.png"), ...
  "-dpng", "-r150");
close(summaryFig);
save(fullfile(resultDir, "filter_outputs_data.mat"), ...
  "allOutputs", "filterCoeffs", "sps", "spf", "fs", "rolloff", "filterSpan");

disp("Filter output plots and data saved to: " + resultDir);

function hideAxesToolbars(fig)
axesHandles = findall(fig, "Type", "axes");
for ax = reshape(axesHandles, 1, [])
  if isprop(ax, "Toolbar") && ~isempty(ax.Toolbar)
    ax.Toolbar.Visible = "off";
  end
end
end
