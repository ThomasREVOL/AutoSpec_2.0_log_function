function expDir = run_laplacian_spectrum_diagnostics(outputRootDir, matricesDir)
%RUN_LAPLACIAN_SPECTRUM_DIAGNOSTICS Plot preconditioned spectra for the Laplacian matrix.
%
% It reads laplacian.mat from
% paths.matricesDir. Edit autospec_transfer_paths.m to change package
% directories or the Python executable. Run from this folder with:
%
%   expDir = run_laplacian_spectrum_diagnostics();
%   expDir = run_laplacian_spectrum_diagnostics("/path/to/output_data");
%   expDir = run_laplacian_spectrum_diagnostics("/path/to/output_data", "/path/to/test_matrices");

arguments
    outputRootDir (1,1) string = ""
    matricesDir (1,1) string = ""
end

experimentsDir = fileparts(mfilename("fullpath"));
rootDir = fileparts(experimentsDir);
addpath(rootDir);
addpath(experimentsDir);
paths = autospec_transfer_paths();
config = defaultConfig(paths, outputRootDir, matricesDir);

addpath(char(config.modelDir));
addpath(char(config.spectralProbeDir));

if ~exist(config.outputRootDir, "dir"), mkdir(config.outputRootDir); end
timestampText = char(datetime("now", "Format", "yyyy-MM-dd_HHmmss"));
expDir = fullfile(config.outputRootDir, "laplacian_experiment_" + string(timestampText) + "_" + config.modelName);
mkdir(expDir);

logFile = fullfile(expDir, "run_log.txt");
diary(logFile);
diary on;
cleanupDiary = onCleanup(@() diary("off"));

fprintf("Experiment started: %s\n", char(datetime("now")));
fprintf("rootDir       = %s\n", config.rootDir);
fprintf("matricesDir   = %s\n", config.matricesDir);
fprintf("outputRootDir = %s\n", config.outputRootDir);
fprintf("expDir        = %s\n", expDir);
fprintf("modelName     = %s\n\n", config.modelName);

manifest.timestamp = timestampText;
manifest.matlabVersion = version;
manifest.params = config;
save(fullfile(expDir, "manifest.mat"), "manifest");

globalSummary = table('Size', [0 9], ...
    'VariableTypes', ["string","string","double","double","double","double","double","double","double"], ...
    'VariableNames', {'baseName','method','seed','probeIter','matrixSize','lowerEigenEstimate','upperEigenEstimate', ...
                      'conditionP','conditionAP'});

fprintf("Number of problems to run: %d\n", numel(config.baseNames));
for i = 1:numel(config.baseNames)
    fprintf("  %s\n", config.baseNames{i});
end
fprintf("\n");

for p = 1:numel(config.baseNames)
    baseName = config.baseNames{p};

    for seed = config.seeds
        rng(seed);
        fprintf("\n============================================================\n");
        fprintf("Running problem [%d/%d], seed %d: %s\n", p, numel(config.baseNames), seed, baseName);
        fprintf("============================================================\n");

        problemDir = fullfile(expDir, baseName);
        resultsDir = fullfile(problemDir, "data");
        figuresDir = fullfile(problemDir, "figures");
        if ~exist(resultsDir, "dir"), mkdir(resultsDir); end
        if ~exist(figuresDir, "dir"), mkdir(figuresDir); end

        matrixFile = fullfile(config.matricesDir, baseName + ".mat");
        clear Problem;
        if exist(matrixFile, "file")
            load(matrixFile, "Problem");
        else
            warning("Skipping %s, missing matrix file: %s", baseName, matrixFile);
            continue;
        end
        if ~exist("Problem", "var") || ~isfield(Problem, "A")
            warning("Skipping %s, file does not define Problem.A", baseName);
            continue;
        end

        matrix = buildDiagonalSpectrumMatrix(sparse(Problem.A), baseName);
        matrixSize = size(matrix, 1);
        matrixOperator = @(x) matrix * x;

        preprocessFlags = getPreprocessFlags(config.preconditionerType);
        scalingFactorMatrix = buildLeftScaling(matrix, preprocessFlags);
        inverseScaling = @(x) ((scalingFactorMatrix \ x)' / scalingFactorMatrix)';

        perProblem = cell(1, numel(config.lanczosIterations));
        for j = 1:numel(config.lanczosIterations)
            probeIter = config.lanczosIterations(j);
            rng(seed);

            probeInput = abs(buildSpectralProbeInput(matrixOperator, inverseScaling, matrixSize, config.numProbeValues, probeIter));
            scalingFactor = probeInput(1);
            scaledMatrixOperator = @(x) matrixOperator(x) / scalingFactor;
            scaledProbeInput = probeInput ./ scalingFactor;

            lowerEigenEstimate = scaledProbeInput(config.numProbeValues * 3) * scalingFactor;
            upperEigenEstimate = scaledProbeInput(1) * scalingFactor;

            autospecCoefficients = infer_autospec_coefficients_from_probe( ...
                scaledProbeInput(1:config.numProbeValues * 4), config.modelDir, config.pythonExe);
            autospecCoefficients = autospecCoefficients(1:config.numAutospecIterations, :);

            classicalChebyshevMap = ...
                buildChebyshevPreconditioners(scaledMatrixOperator, inverseScaling, scalingFactor, lowerEigenEstimate, upperEigenEstimate, config);

            autospecMap = buildAutospecMap(autospecCoefficients, scaledMatrixOperator, inverseScaling);
            neumannMap = buildNeumannMap(scaledMatrixOperator, inverseScaling, scalingFactor, upperEigenEstimate, config.neumannDegree);

            spectrumDiagnostics = computeAndPlotPreconditionedSpectra( ...
                scaledMatrixOperator, neumannMap, classicalChebyshevMap, autospecMap, ...
                matrix, scalingFactor, figuresDir, baseName, seed, probeIter);

            perProblem{j}.matrixSize = matrixSize;
            perProblem{j}.lowerEigenEstimate = lowerEigenEstimate;
            perProblem{j}.upperEigenEstimate = upperEigenEstimate;
            perProblem{j}.probeIter = probeIter;
            perProblem{j}.spectrumDiagnostics = spectrumDiagnostics;

            globalSummary = [globalSummary; spectrumDiagnosticsToTable( ...
                spectrumDiagnostics, baseName, seed, probeIter, matrixSize, lowerEigenEstimate, upperEigenEstimate)]; %#ok<AGROW>
        end

        save(fullfile(resultsDir, sprintf("results_seed_%d.mat", seed)), ...
            "perProblem", "baseName", "seed", "config");
        save(fullfile(resultsDir, "summary_all.mat"), "globalSummary");
        writetable(globalSummary, fullfile(resultsDir, "summary_all.csv"));
    end
end

save(fullfile(expDir, "summary_all.mat"), "globalSummary");
writetable(globalSummary, fullfile(expDir, "summary_all.csv"));
fprintf("\nAll done. Saved experiment folder:\n  %s\n", expDir);
end

function config = defaultConfig(paths, outputRootDir, matricesDir)
config.rootDir = paths.rootDir;
config.modelName = "linsolve_model_10_layer";
config.baseNames = {'laplacian'};
config.seeds = 50;
config.numAutospecIterations = inferLayerCountFromModelName(config.modelName);
config.numProbeValues = 20;
config.chebyshevDegree = config.numAutospecIterations + 1;
config.neumannDegree = config.chebyshevDegree;
config.lanczosIterations = 50;
config.preconditionerType = "none";
if strlength(matricesDir) == 0
    config.matricesDir = paths.matricesDir;
else
    config.matricesDir = matricesDir;
end
if strlength(outputRootDir) == 0
    config.outputRootDir = paths.outputRootDir;
else
    config.outputRootDir = outputRootDir;
end
config.modelDir = paths.modelDir;
config.spectralProbeDir = paths.spectralProbeDir;
config.pythonExe = detectTorchPython(paths);
end

function layerCount = inferLayerCountFromModelName(modelName)
tokens = regexp(char(modelName), '(\d+)[_\s-]*layer', 'tokens', 'once');
if isempty(tokens)
    error("Could not infer the number of layers from modelName='%s'. Expected a name like linsolve_model_10_layer.", modelName);
end

layerCount = str2double(tokens{1});
if ~isfinite(layerCount) || layerCount < 1 || floor(layerCount) ~= layerCount
    error("Invalid layer count inferred from modelName='%s'.", modelName);
end
end

function pythonExe = detectTorchPython(paths)
% Prefer an explicit user setting, then the path config, then PATH.
candidates = strings(0, 1);

envPython = string(strtrim(getenv("AUTOSPEC_PYTHON")));
if strlength(envPython) > 0
    candidates(end + 1) = envPython;
end

configuredPython = string(strtrim(paths.pythonExe));
if strlength(configuredPython) > 0
    candidates(end + 1) = configuredPython;
end

candidates(end + 1) = "python3";
candidates(end + 1) = "python";
candidates = unique(candidates, "stable");

for i = 1:numel(candidates)
    candidate = candidates(i);
    cmd = sprintf('%s -c "import torch"', shellQuote(candidate));
    [status, ~] = system(cmd);
    if status == 0
        pythonExe = candidate;
        fprintf("Using Python executable for Torch model: %s\n", pythonExe);
        return;
    end
end

error(["Could not find a Python executable with PyTorch installed. ", ...
    "Set AUTOSPEC_PYTHON or edit autospec_transfer_paths.m so paths.pythonExe ", ...
    "points to a Torch-enabled Python."]);
end

function s = shellQuote(x)
s = ['"' char(string(x)) '"'];
end

function diagonalSpectrumMatrix = buildDiagonalSpectrumMatrix(matrix, baseName)
if norm(matrix' - matrix, "fro") > norm(matrix, "fro") * 1e-12
    error("Problem %s is not symmetric. This Laplacian experiment only supports symmetric matrices.", baseName);
end

diagonalValues = diag(matrix);
if any(diagonalValues <= 0)
    error("Problem %s has nonpositive diagonal entries and cannot be Jacobi-normalized for the spectrum experiment.", baseName);
end

fprintf("WARNING: Computing full eigenspectrum for %s (n=%d). This is very expensive and may take a long time.\n", ...
    baseName, size(matrix, 1));
jacobiScaling = spdiags(1 ./ sqrt(diagonalValues), 0, size(matrix, 1), size(matrix, 2));
normalizedMatrix = full(jacobiScaling * matrix * jacobiScaling);
eigenvalues = sort(svd(normalizedMatrix), "ascend");
eigenvalues = unique(eigenvalues);
fprintf("Diagonal spectrum matrix size after unique eigenvalues: %d\n", numel(eigenvalues));

diagonalSpectrumMatrix = spdiags(eigenvalues, 0, numel(eigenvalues), numel(eigenvalues));
end

function flags = getPreprocessFlags(preconditionerType)
switch lower(string(preconditionerType))
    case "none"
        flags.useIncompleteCholesky = false;
        flags.useDiagonalScaling = false;
    case "jacobi"
        flags.useIncompleteCholesky = false;
        flags.useDiagonalScaling = true;
    case "ichol"
        flags.useIncompleteCholesky = true;
        flags.useDiagonalScaling = false;
    otherwise
        error("Unsupported preconditionerType='%s'. Use 'jacobi', 'ichol', or 'none'.", preconditionerType);
end
end

function scalingFactorMatrix = buildLeftScaling(matrix, flags)
if flags.useIncompleteCholesky
    diagonalScaling = spdiags(sqrt(diag(matrix)), 0, size(matrix, 1), size(matrix, 1));
    matrix = (diagonalScaling \ matrix) / diagonalScaling;
    matrixNormEstimate = eigs(matrix, 1);
    shift = 1e-14;
    maxTries = 20;
    for t = 1:maxTries
        try
            scalingFactorMatrix = ichol(matrix + speye(size(matrix, 1), size(matrix, 2)) * matrixNormEstimate * shift);
            fprintf("ichol succeeded with shift = %.3e\n", shift);
            break;
        catch ME
            fprintf("ichol failed with shift = %.3e: %s\n", shift, ME.message);
            shift = 10 * shift;
        end
    end
    if t == maxTries
        error("ichol failed after %d attempts.", maxTries);
    end
    scalingFactorMatrix = diagonalScaling * scalingFactorMatrix;
elseif flags.useDiagonalScaling
    s = sqrt(diag(matrix));
    scalingFactorMatrix = spdiags(s, 0, length(s), length(s));
else
    scalingFactorMatrix = speye(size(matrix));
end
end

function probeInput = buildSpectralProbeInput(matrixOperator, inverseScaling, matrixSize, numProbeValues, lanczosIterations)
options.n = matrixSize;
options.return_Q = 0;
options.Binv = inverseScaling;
options.generalized = true;
out = lanczos_extremal_ritz(matrixOperator, lanczosIterations, numProbeValues, randn(matrixSize, 1), options);
[~, smallEigenSortIndex] = sort(abs(out.theta_small), "descend");
probeInput(1:numProbeValues) = out.theta_large;
probeInput(numProbeValues + 1:2 * numProbeValues) = out.res_large;
probeInput(2 * numProbeValues + 1:3 * numProbeValues) = out.theta_small(smallEigenSortIndex);
probeInput(3 * numProbeValues + 1:4 * numProbeValues) = out.res_small(smallEigenSortIndex);
probeInput = full(probeInput);
end

function classicalMap = buildChebyshevPreconditioners(matrixOperator, inverseScaling, scalingFactor, lowerEigenEstimate, upperEigenEstimate, config)
classicalMidpoint = (lowerEigenEstimate + upperEigenEstimate) / 2;
spectralRadius = (upperEigenEstimate - lowerEigenEstimate) / 2;

classicalRhos = chebyshevRhos(classicalMidpoint, spectralRadius, config.chebyshevDegree + 1);
recurrenceOp = @(x) scalingFactor * matrixOperator(inverseScaling(x));

classicalMap = @(y) inverseScaling(applyChebyshevRecurrence(recurrenceOp, classicalMidpoint, spectralRadius, classicalRhos, y, config.chebyshevDegree));
end

function rhos = chebyshevRhos(mid, spectralRadius, matrixSize)
sigma = mid / spectralRadius;
rhos = zeros(1, matrixSize);
rhos(1) = 1 / (2 * sigma - 1 / sigma);
for i = 2:matrixSize
    rhos(i) = 1 / (2 * sigma - rhos(i - 1));
end
end

function autospecMap = buildAutospecMap(coefficients, matrixOperator, inverseScaling)
coefficientMatrix = double(coefficients);
autospecMap = @(x) inverseScaling(applyAutospecPolynomial(x, @(t) matrixOperator(inverseScaling(t)), coefficientMatrix, 1));
end

function neumannMap = buildNeumannMap(matrixOperator, inverseScaling, scalingFactor, upperEigenEstimate, degree)
if ~(isfinite(upperEigenEstimate) && upperEigenEstimate > 0)
    error("Neumann scaling must be positive and finite.");
end
recurrenceOp = @(x) scalingFactor * matrixOperator(inverseScaling(x));
neumannMap = @(y) inverseScaling(applyNeumannInverse(recurrenceOp, y, upperEigenEstimate, degree));
end

function solution = applyNeumannInverse(operator, residual, beta, degree)
term = residual / beta;
solution = term;
for k = 1:degree
    term = term - operator(term) / beta;
    solution = solution + term;
end
end

function solution = applyChebyshevRecurrence(operator, midpoint, spectralRadius, rhos, residual, chebyshevDegree)
previousSolution = residual / midpoint;
solution = (2 * rhos(1) / spectralRadius) * (2 * residual - operator(residual) / midpoint);
for k = 2:chebyshevDegree
    correction = (2 / spectralRadius) * (residual - operator(solution));
    nextSolution = rhos(k + 1) * (2 * (midpoint / spectralRadius) * solution - rhos(k) * previousSolution + correction);
    previousSolution = solution;
    solution = nextSolution;
end
end

function diagnostics = computeAndPlotPreconditionedSpectra(matrixOperator, neumannMap, chebyshevMap, autospecMap, matrix, scalingFactor, figuresDir, baseName, seed, probeIter)
methods = {
    "neumann", neumannMap
    "chebyshev_classical", chebyshevMap
    "autospec", autospecMap
};

matrixSize = size(matrix, 1);
operatorEigenvalues = full(diag(matrix)) / scalingFactor;
diagnostics = struct();
for i = 1:size(methods, 1)
    methodName = methods{i, 1};
    preconditionerMap = methods{i, 2};

    preconditionerMatrix = preconditionerMap(speye(matrixSize));
    preconditionedMatrix = matrixOperator(preconditionerMatrix);

    spectrumP = full(diag(preconditionerMatrix));
    spectrumAP = full(diag(preconditionedMatrix));
    spectrumPFromAP = spectrumAP ./ operatorEigenvalues;
    diagnostics.(methodName).spectrumP = spectrumP;
    diagnostics.(methodName).spectrumAP = spectrumAP;
    diagnostics.(methodName).spectrumPFromAP = spectrumPFromAP;
    diagnostics.(methodName).conditionP = spectrumConditionNumber(spectrumPFromAP);
    diagnostics.(methodName).conditionAP = spectrumConditionNumber(spectrumAP);

    fprintf("%-24s cond(P)=%.3e cond(AP)=%.3e\n", ...
        methodName, diagnostics.(methodName).conditionP, diagnostics.(methodName).conditionAP);
end

save(fullfile(figuresDir, sprintf("preconditioned_spectra_seed_%d_probe_%d.mat", seed, probeIter)), ...
    "diagnostics", "baseName", "seed", "probeIter", "scalingFactor", "operatorEigenvalues");
plotSpectrumDiagnosticsLikeOriginal(diagnostics, figuresDir, seed, probeIter);
end

function summaryTable = spectrumDiagnosticsToTable(diagnostics, baseName, seed, probeIter, matrixSize, lowerEigenEstimate, upperEigenEstimate)
methodNames = ["neumann", "chebyshev_classical", "autospec"];
summaryTable = table('Size', [0 9], ...
    'VariableTypes', ["string","string","double","double","double","double","double","double","double"], ...
    'VariableNames', {'baseName','method','seed','probeIter','matrixSize','lowerEigenEstimate','upperEigenEstimate', ...
                      'conditionP','conditionAP'});

for i = 1:numel(methodNames)
    methodName = methodNames(i);
    summaryTable = [summaryTable; {string(baseName), methodName, seed, probeIter, matrixSize, ...
        lowerEigenEstimate, upperEigenEstimate, diagnostics.(methodName).conditionP, diagnostics.(methodName).conditionAP}]; %#ok<AGROW>
end
end

function conditionNumber = spectrumConditionNumber(spectrum)
magnitudes = abs(spectrum(:));
magnitudes = magnitudes(isfinite(magnitudes) & magnitudes > 0);
if isempty(magnitudes)
    conditionNumber = NaN;
else
    conditionNumber = max(magnitudes) / min(magnitudes);
end
end

function plotSpectrumDiagnosticsLikeOriginal(diagnostics, figuresDir, seed, probeIter)
methodNames = ["neumann", "chebyshev_classical", "autospec"];
displayNames = ["Neumann", "Classical Cheb", "AutoSpec"];
markers = ["o", "s", "d"];

apSpectra = cell(numel(methodNames), 1);
for i = 1:numel(methodNames)
    apSpectra{i} = normalizeByMax(real(diagVector(diagnostics.(methodNames(i)).spectrumAP)));
end

figAP = figure("Visible", "off");
axAP = axes(figAP);
hold(axAP, "on");
for i = 1:numel(methodNames)
    plot(axAP, 1:numel(apSpectra{i}), apSpectra{i}, markers(i), "LineWidth", 1.5, "MarkerSize", 6);
end
grid(axAP, "on");
xlabel(axAP, "Index", "Interpreter", "latex");
ylabel(axAP, "Eigenvalue", "Interpreter", "latex");
legend(axAP, displayNames, "Location", "best", "Interpreter", "none");
title(axAP, "Normalized spectrum of AP", "Interpreter", "none");
ylim(axAP, [min(cellfun(@min, apSpectra)), 1.05]);
saveas(figAP, fullfile(figuresDir, sprintf("normalized_AP_spectrum_seed_%d_probe_%d.png", seed, probeIter)));
close(figAP);
end

function v = diagVector(x)
v = x(:);
end

function normalized = normalizeByMax(values)
maxValue = max(abs(values));
if maxValue == 0 || ~isfinite(maxValue)
    normalized = values;
else
    normalized = values / maxValue;
end
end

function y = applyAutospecPolynomial(x, matrix, coefficientMatrix, operatorNorm)
numCoefficients = size(coefficientMatrix, 2);
if ~ismember(numCoefficients, [4 5])
    error("Unsupported coefficient width: %d", numCoefficients);
end

normalizedMatrix = @(t) matrix(t) / operatorNorm;
accumulatorVector = x;
previousVector = x;
currentVector = normalizedMatrix(x);
for i = 1:size(coefficientMatrix, 1)
    c = coefficientMatrix(i, :);
    operatorAppliedVector = normalizedMatrix(currentVector);
    oldCurrentVector = currentVector;
    if numCoefficients == 4
        nextCurrentVector = c(1) * x + c(2) * previousVector + c(3) * currentVector + c(4) * operatorAppliedVector;
        nextAccumulatorVector = accumulatorVector;
    else
        nextCurrentVector = c(1) * accumulatorVector + c(2) * previousVector + c(3) * currentVector + c(4) * operatorAppliedVector;
        nextAccumulatorVector = accumulatorVector + c(5) * currentVector;
    end
    currentVector = nextCurrentVector;
    previousVector = oldCurrentVector;
    accumulatorVector = nextAccumulatorVector;
end
y = currentVector;
end
