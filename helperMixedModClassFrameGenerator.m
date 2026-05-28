function framePage = helperMixedModClassFrameGenerator(modType1, modType2, cfg)
%helperMixedModClassFrameGenerator Generate one mixed-modulation CNN sample
%   FRAMEPAGE = helperMixedModClassFrameGenerator(MODTYPE1,MODTYPE2,CFG)
%   generates one ideal synchronized AWGN mixed-modulation sample from two
%   modulation types. This helper is not a replacement for
%   helperModClassFrameGenerator, which extracts frames from an existing
%   waveform. The output size is [1, CFG.spf, 2], matching the original
%   modulation classification CNN input convention.

requiredFields = ["sps", "spf", "fs", "alpha", "SNR"];
for fieldIdx = 1:numel(requiredFields)
  fieldName = char(requiredFields(fieldIdx));
  if ~isfield(cfg, fieldName)
    error("cfg.%s is required.", fieldName);
  end
end

if ~isfield(cfg, "transDelay")
  cfg.transDelay = 32;
end

if cfg.alpha < 0 || cfg.alpha > 1
  error("cfg.alpha must be in the interval [0, 1].");
end

modType1 = string(modType1);
modType2 = string(modType2);

waveformLength = ceil((cfg.spf + cfg.transDelay + cfg.sps + 1) / cfg.sps) * cfg.sps;

src1 = helperModClassGetSource(modType1, cfg.sps, waveformLength, cfg.fs);
src2 = helperModClassGetSource(modType2, cfg.sps, waveformLength, cfg.fs);
modulator1 = helperModClassGetModulator(modType1, cfg.sps, cfg.fs);
modulator2 = helperModClassGetModulator(modType2, cfg.sps, cfg.fs);

sig1 = modulator1(src1());
sig2 = modulator2(src2());

sigLength = min(numel(sig1), numel(sig2));
sig1 = sig1(1:sigLength);
sig2 = sig2(1:sigLength);

sig1 = sig1 ./ sqrt(mean(abs(sig1).^2));
sig2 = sig2 ./ sqrt(mean(abs(sig2).^2));

rxMix = sqrt(cfg.alpha) .* sig1 + sqrt(1 - cfg.alpha) .* sig2;
rxMix = awgn(rxMix, cfg.SNR, "measured");

framesComplex = helperModClassFrameGenerator(rxMix, cfg.spf, cfg.spf, ...
  cfg.transDelay, cfg.sps);

if isempty(framesComplex)
  error("Mixed waveform was too short to extract a frame.");
end

frameComplex = framesComplex(:,1);
I = permute(real(frameComplex), [2 1]);
Q = permute(imag(frameComplex), [2 1]);
framePage = single(cat(3, I, Q));
end
