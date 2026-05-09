function paths = autospec_transfer_paths()
%AUTOSPEC_TRANSFER_PATHS Central path configuration for the transfer package.
%
% Edit this file if you move any dependency folder. Relative defaults are
% resolved from the location of this file, so the package can be copied as a
% folder and run without changing paths.

paths.rootDir = string(fileparts(mfilename("fullpath")));
paths.modelDir = fullfile(paths.rootDir, "pytorch_model");
paths.matlabHelpersDir = fullfile(paths.rootDir, "matlab_helpers");
paths.spectralProbeDir = paths.matlabHelpersDir;
paths.matricesDir = fullfile(paths.rootDir, "test_matrices");
paths.outputRootDir = fullfile(paths.rootDir, "output_data");

% Leave empty to auto-detect from AUTOSPEC_PYTHON, python3, then python.
% Set this when MATLAB's default Python cannot import torch.
paths.pythonExe = "";
end
