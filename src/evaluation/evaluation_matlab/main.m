function experimentDirs = main(options)
%MAIN Run the packaged AutoSpec experiments.
%
% From MATLAB:
%   cd src/evaluation/evaluation_matlab
%   experimentDirs = main();
%   experimentDirs = main(linearModelName="linsolve_model_15_layer");

arguments
    options.linearModelName (1,1) string = "linsolve_model_15_layer" % or "linsolve_model_10_layer"
    options.eigsModelName (1,1) string = "final_model_eigs"
end

rootDir = fileparts(mfilename("fullpath"));
addpath(rootDir);
addpath(fullfile(rootDir, "experiments"));
addpath(fullfile(rootDir, "matlab_helpers"));

fprintf("AutoSpec packaged experiments\n");
fprintf("  linearModelName = %s\n", options.linearModelName);
fprintf("  eigsModelName   = %s\n\n", options.eigsModelName);

experimentDirs = struct();
experimentDirs.linearModelName = options.linearModelName;
experimentDirs.eigsModelName = options.eigsModelName;
experimentDirs.solverComparison = run_solver_comparison("", "", options.linearModelName);
experimentDirs.laplacianSpectrumDiagnostics = run_laplacian_spectrum_diagnostics("", "", options.linearModelName);
experimentDirs.eigsComparison = run_eigs_ratio_comparison("", "", options.eigsModelName);
end
