function paths = autospec_transfer_paths()
%AUTOSPEC_TRANSFER_PATHS Central path configuration for the transfer package.
%
% Edit this file if you move any dependency folder. Relative defaults are
% resolved from the location of this file, so the package can be copied as a
% folder and run without changing paths.

paths.rootDir = string(fileparts(mfilename("fullpath")));
paths.modelDir = fullfile(paths.rootDir, "pytorch_model");
paths.checkpointsDir = fullfile(paths.modelDir, "checkpoints");
paths.matlabHelpersDir = fullfile(paths.rootDir, "matlab_helpers");
paths.spectralProbeDir = paths.matlabHelpersDir;
paths.matricesDir = fullfile(paths.rootDir, "test_matrices");
paths.outputRootDir = fullfile(paths.rootDir, "output_data");

% Prefer an explicit environment override; otherwise use the local autospec
% Conda environment for this machine when it exists.
paths.pythonExe = string(strtrim(getenv("AUTOSPEC_PYTHON")));
localPython = fullfile(string(getenv("HOME")), "miniconda3", "envs", "autospec", "bin", "python");
if strlength(paths.pythonExe) == 0 && isfile(localPython)
    paths.pythonExe = localPython;
end
end
