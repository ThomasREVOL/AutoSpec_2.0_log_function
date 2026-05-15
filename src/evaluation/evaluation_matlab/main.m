function experimentDirs = main()
%MAIN Run the packaged AutoSpec experiments.
%
% From MATLAB:
%   cd src/evaluation/evaluation_matlab
%   experimentDirs = main();

rootDir = fileparts(mfilename("fullpath"));
addpath(rootDir);
addpath(fullfile(rootDir, "experiments"));
addpath(fullfile(rootDir, "matlab_helpers"));

experimentDirs = struct();
experimentDirs.solverComparison = run_solver_comparison();
experimentDirs.laplacianSpectrumDiagnostics = run_laplacian_spectrum_diagnostics();
end
