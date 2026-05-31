function projectRoot = setupMixedModPaths()
%setupMixedModPaths Add project folders needed by mixed-mod scripts
%   PROJECTROOT = setupMixedModPaths() adds the original example root and
%   mixed-mod extension folders to the MATLAB path. It also returns the
%   project root directory.

thisFile = mfilename("fullpath");
commonDir = fileparts(thisFile);
projectRoot = fileparts(commonDir);

addpath(projectRoot);
addpath(fullfile(projectRoot, "common"));
addpath(fullfile(projectRoot, "baseline"));
addpath(fullfile(projectRoot, "generalized"));
addpath(fullfile(projectRoot, "impaired"));
addpath(fullfile(projectRoot, "usrp"));
addpath(fullfile(projectRoot, "usrp_tuned"));
end
