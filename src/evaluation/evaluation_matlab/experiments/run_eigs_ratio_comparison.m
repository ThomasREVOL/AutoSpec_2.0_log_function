function expDir = run_eigs_ratio_comparison(outputRootDir, matricesDir, modelName)
%RUN_EIGS_RATIO_COMPARISON Compare eigensolver spectral-gap amplification and eigs convergence.
%
% Edit autospec_transfer_paths.m to change package
% directories or the Python executable. Run from this folder with:
%
%   expDir = run_eigs_ratio_comparison();
%   expDir = run_eigs_ratio_comparison("/path/to/output_data");
%   expDir = run_eigs_ratio_comparison("/path/to/output_data", "/path/to/matrices");

arguments
    outputRootDir (1,1) string = ""
    matricesDir (1,1) string = ""
    modelName (1,1) string = "final_model_eigs"
end

experimentsDir = fileparts(mfilename("fullpath"));
rootDir = fileparts(experimentsDir);
addpath(rootDir);
addpath(experimentsDir);
addpath(fullfile(rootDir, "matlab_helpers"));

paths = autospec_transfer_paths();
config = defaultConfig(paths, outputRootDir, matricesDir, modelName);
addpath(char(config.eigsModelDir));

if ~exist(config.outputRootDir, "dir"), mkdir(config.outputRootDir); end
timestampText = char(datetime("now", "Format", "yyyy-MM-dd_HHmmss"));
expDir = fullfile(config.outputRootDir, "eigs_ratio_comparison_" + string(timestampText) + "_" + config.modelName);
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

globalSummary = table('Size', [0 10], ...
    'VariableTypes', ["string","double","double","double","double","double","double","double","double","double"], ...
    'VariableNames', {'baseName','seed','targetEigenCount','probeIter','matrixSize', ...
                      'ratioAutospec','ratioChebyshev','ratioPower', ...
                      'normalizedAutospecGain','normalizedChebyshevGain'});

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

        matrixFile = resolveMatrixFile(config.matricesDir, baseName);
        clear Problem A;
        loaded = load(matrixFile);
        matrix = matrixFromLoadedStruct(loaded, baseName);
        matrix = sparse(matrix);
        matrixSize = size(matrix, 1);

        transformed = buildEigsOperator(matrix, baseName, config);
        operator = transformed.operator;
        spectrumGrid = computeReferenceSpectrum(operator, matrixSize, config);

        perProbe = cell(1, numel(config.probeIterations));
        for j = 1:numel(config.probeIterations)
            probeIter = config.probeIterations(j);
            rng(seed);

            probe = buildEigsProbe(operator, matrixSize, probeIter, config);
            coefficients = inferEigsCoefficients(probe.input, config);
            coefficients = coefficients(1:config.numAutospecIterations, :);

            bounds = chebyshevBounds(probe.input, transformed.normSafetyFactor, config);
            curves = buildAmplificationCurves(coefficients, spectrumGrid, bounds, config);
            ratios = computeGapRatios(curves, config);

            perProbe{j}.probeIter = probeIter;
            perProbe{j}.probeInput = probe.input;
            perProbe{j}.ritzValues = probe.ritzValues;
            perProbe{j}.ritzResiduals = probe.ritzResiduals;
            perProbe{j}.chebyshevBounds = bounds;
            perProbe{j}.coefficients = coefficients;
            perProbe{j}.ratios = ratios;
            perProbe{j}.curves = curves;

            globalSummary = [globalSummary; {string(baseName), seed, config.targetEigenCount, probeIter, matrixSize, ...
                ratios.autospec, ratios.chebyshev, ratios.power, ...
                ratios.normalizedAutospecGain, ratios.normalizedChebyshevGain}]; %#ok<AGROW>

            fprintf("probe=%4d  ratio(power)=%.3e  ratio(autospec)=%.3e  ratio(cheb)=%.3e\n", ...
                probeIter, ratios.power, ratios.autospec, ratios.chebyshev);
        end

        save(fullfile(resultsDir, sprintf("results_seed_%d.mat", seed)), ...
            "perProbe", "baseName", "seed", "config", "transformed");
        save(fullfile(resultsDir, "summary_all.mat"), "globalSummary");
        writetable(globalSummary, fullfile(resultsDir, "summary_all.csv"));

        plotRatioSummary(perProbe, figuresDir, baseName, seed, config);

        if config.makeConvergencePlots
            convergenceResults = runConvergencePlots( ...
                operator, spectrumGrid, perProbe, figuresDir, baseName, seed, matrixSize, config);
            save(fullfile(resultsDir, sprintf("convergence_seed_%d.mat", seed)), ...
                "convergenceResults", "baseName", "seed", "config");
        end
    end
end

save(fullfile(expDir, "summary_all.mat"), "globalSummary");
writetable(globalSummary, fullfile(expDir, "summary_all.csv"));
fprintf("\nAll done. Saved experiment folder:\n  %s\n", expDir);
end

function config = defaultConfig(paths, outputRootDir, matricesDir, modelName)
config.rootDir = paths.rootDir;
config.modelName = modelName;
config.baseNames = {'thermal1'};
config.seeds = 2;
config.targetEigenCount = 10;
config.subspaceDimensionFactor = 4;
config.gapIndexFactor = 1.5;
config.operatorScale = 1.5;
config.normPadding = 1.1;
config.numAutospecIterations = 20;
config.modelDegree = 20;
config.chebyshevDegree = config.numAutospecIterations + 2;
config.probeIterations = [5 10 15 20 25 30 35 50 70];
config.makeConvergencePlots = true;
config.convergenceProbeIteration = 20;
config.convergenceMaxIterations = 500;
config.convergenceTolerance = 1e-12;
config.convergenceRequestExtraEigenvalues = 5;
config.convergencePlotEigenvalues = 1:config.targetEigenCount;
config.numHeadProbeValues = 10;
config.numTailProbeValues = 94;
config.chebyshevOption = 1;
config.recomputeReferenceSpectrum = false;
config.eigsModelDir = paths.modelDir;
config.eigsModelFile = fullfile(config.eigsModelDir, "checkpoints", config.modelName + ".pth");
config.pythonExe = detectTorchPython(paths);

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
config.squareBaseNames = {'nos5','SiO2','Si87H76','CO','Ga41As41H72','boyd2'};
end

function pythonExe = detectTorchPython(paths)
candidates = strings(0, 1);
envPython = string(strtrim(getenv("AUTOSPEC_PYTHON")));
if strlength(envPython) > 0, candidates(end + 1, 1) = envPython; end
configuredPython = string(strtrim(paths.pythonExe));
if strlength(configuredPython) > 0, candidates(end + 1, 1) = configuredPython; end
matlabPython = matlabPyenvExecutable();
if strlength(matlabPython) > 0, candidates(end + 1, 1) = matlabPython; end
condaCandidates = commonCondaPythonCandidates();
if ~isempty(condaCandidates), candidates = [candidates; condaCandidates(:)]; end
candidates(end + 1, 1) = "python3";
candidates(end + 1, 1) = "python";
candidates = unique(candidates, "stable");

lastOutput = "";
for i = 1:numel(candidates)
    candidate = candidates(i);
    [status, out] = system(sprintf('%s -c "import torch"', shellQuote(candidate)));
    if status == 0
        pythonExe = candidate;
        fprintf("Using Python executable for Torch model: %s\n", pythonExe);
        return;
    end
    lastOutput = string(out);
end

if strlength(configuredPython) > 0 && isfile(configuredPython)
    warning("Torch import check failed inside MATLAB system(), but using configured Python anyway: %s\nLast check output:\n%s", ...
        configuredPython, lastOutput);
    pythonExe = configuredPython;
    return;
end

error("Could not find a Python executable with PyTorch installed. Set AUTOSPEC_PYTHON or paths.pythonExe.\nLast check output:\n%s", lastOutput);
end

function candidates = commonCondaPythonCandidates()
homeDir = string(strtrim(getenv("HOME")));
if strlength(homeDir) == 0
    candidates = strings(0, 1);
    return;
end

envNames = ["nn_cheb", "autospec"];
roots = [
    fullfile(homeDir, "miniconda3")
    fullfile(homeDir, "anaconda3")
    fullfile(homeDir, "miniforge3")
    fullfile(homeDir, "mambaforge")
];

candidates = strings(0, 1);
for r = 1:numel(roots)
    for e = 1:numel(envNames)
        candidate = fullfile(roots(r), "envs", envNames(e), "bin", "python");
        if isfile(candidate)
            candidates(end + 1, 1) = candidate; %#ok<AGROW>
        end
    end
end
end

function pythonExe = matlabPyenvExecutable()
pythonExe = "";
try
    pyConfig = pyenv;
    if strlength(string(pyConfig.Executable)) > 0
        pythonExe = string(pyConfig.Executable);
    end
catch
end
end

function matrixFile = resolveMatrixFile(matricesDir, baseName)
candidates = [
    fullfile(matricesDir, baseName + ".mat")
    fullfile(matricesDir, baseName + "_matrix.mat")
];
for i = 1:numel(candidates)
    if exist(candidates(i), "file")
        matrixFile = candidates(i);
        return;
    end
end
error("Missing matrix for '%s'. Tried %s and %s.", baseName, candidates(1), candidates(2));
end

function matrix = matrixFromLoadedStruct(loaded, baseName)
if isfield(loaded, "Problem") && isfield(loaded.Problem, "A")
    matrix = loaded.Problem.A;
elseif isfield(loaded, "A")
    matrix = loaded.A;
else
    error("Matrix file for '%s' must contain Problem.A or A.", baseName);
end
end

function transformed = buildEigsOperator(matrix, baseName, config)
if ismember(baseName, config.squareBaseNames)
    rawOperator = @(x) matrix * (matrix * x);
else
    rawOperator = @(x) matrix * x;
end

n = size(matrix, 1);
gapIndex = round(config.gapIndexFactor * config.targetEigenCount);
subspaceDimension = max(2 * config.targetEigenCount, config.subspaceDimensionFactor * config.targetEigenCount);
[V,D] = eigs(@(x) rawOperator(x), n, gapIndex + 5, "largestabs", ...
    "IsFunctionSymmetric", false, "SubspaceDimension", subspaceDimension, ...
    "Tolerance", 1e-16, "MaxIterations", 2, "FailureTreatment", "keep");

dominantValue = D(1, 1);
dominantResidual = norm(rawOperator(V(:, 1)) - V(:, 1) * dominantValue);
operatorNorm = config.normPadding * dominantValue;
normUpperBound = config.normPadding * (dominantValue + dominantResidual);

transformed.operator = @(x) (x - rawOperator(x) / operatorNorm) / config.operatorScale;
transformed.operatorNorm = operatorNorm;
transformed.normUpperBound = normUpperBound;
transformed.normSafetyFactor = normUpperBound / operatorNorm;
transformed.isSquared = ismember(baseName, config.squareBaseNames);
end

function spectrumGrid = computeReferenceSpectrum(operator, matrixSize, config)
gapIndex = round(config.gapIndexFactor * config.targetEigenCount);
numValues = min(matrixSize - 2, max(gapIndex + 5, config.targetEigenCount + config.numTailProbeValues));
subspaceDimension = min(matrixSize, max(numValues + 20, 2 * numValues));
[~,D] = eigs(@(x) operator(x), matrixSize, numValues, "largestabs", ...
    "IsFunctionSymmetric", false, "SubspaceDimension", subspaceDimension, ...
    "Tolerance", 1e-14, "MaxIterations", 100, "FailureTreatment", "keep");
spectrumGrid = sort(real(diag(D)), "descend");
end

function probe = buildEigsProbe(operator, matrixSize, probeIter, config)
targetEigenCount = config.targetEigenCount;
gapIndex = round(config.gapIndexFactor * targetEigenCount);
subspaceDimension = max(2 * targetEigenCount, config.subspaceDimensionFactor * targetEigenCount);

[V,D] = eigs(@(x) operator(x), matrixSize, gapIndex + 5, "largestabs", ...
    "IsFunctionSymmetric", false, "SubspaceDimension", subspaceDimension, ...
    "Tolerance", 1e-16, "MaxIterations", probeIter, "FailureTreatment", "keep");

[ritzValues, order] = sort(real(diag(D)), "descend");
V = V(:, order);
ritzResiduals = vecnorm(operator(V) - V .* ritzValues.', 2, 1).';

headIndex = selectProbeIndices(targetEigenCount, config.numHeadProbeValues, targetEigenCount);
tailAvailable = max(1, numel(ritzValues) - targetEigenCount);
tailIndex = targetEigenCount + selectProbeIndices(tailAvailable, config.numTailProbeValues, tailAvailable);
tailIndex = min(tailIndex, numel(ritzValues));

input = zeros(config.numHeadProbeValues + config.numTailProbeValues + ...
              config.numHeadProbeValues + config.numTailProbeValues, 1);
input(1:config.numHeadProbeValues) = ritzValues(headIndex);
input(config.numHeadProbeValues + 1:config.numHeadProbeValues + config.numTailProbeValues) = ...
    sort(ritzValues(tailIndex), "descend");
input(105:114) = ritzResiduals(headIndex);
input(115:208) = ritzResiduals(tailIndex);

probe.input = full(input);
probe.ritzValues = ritzValues;
probe.ritzResiduals = ritzResiduals;
end

function idx = selectProbeIndices(availableCount, requestedCount, anchorCount)
if availableCount <= 0
    idx = ones(requestedCount, 1);
elseif availableCount == requestedCount
    idx = (1:requestedCount).';
elseif availableCount < requestedCount
    idx = round(linspace(1, availableCount, requestedCount)).';
else
    idx = round(linspace(1, anchorCount, requestedCount)).';
end
idx = max(1, min(availableCount, idx));
end

function coefficients = inferEigsCoefficients(probeInput, config)
workDir = fullfile(tempdir, "eigs_coeff_filepipe_" + string(java.util.UUID.randomUUID));
mkdir(workDir);
cleanup = onCleanup(@() safeRmdir(workDir));

inputCsv = fullfile(workDir, "input_eigs.csv");
outputCsv = fullfile(workDir, "coeffs_eigs.csv");
writematrix(double(probeInput(:).'), inputCsv);

modelPy = fullfile(config.eigsModelDir, "autospec_eigs_model.py");
ifacePy = fullfile(config.eigsModelDir, "model_interface_eigs.py");
wrapperPy = fullfile(config.eigsModelDir, "run_obtain_coeffs_eigs.py");
if ~isfile(modelPy) || ~isfile(ifacePy) || ~isfile(wrapperPy)
    error("Missing eigs Python wrapper files in %s.", config.eigsModelDir);
end

cmd = sprintf('"%s" "%s" --checkpoint_path "%s" --input_csv "%s" --output_csv "%s" --degree %d --model_py "%s" --iface_py "%s" --num_approx_eigvals %d --test_k_idx %d --test_l_idx %d', ...
    config.pythonExe, wrapperPy, config.eigsModelFile, inputCsv, outputCsv, config.modelDegree, ...
    modelPy, ifacePy, numel(probeInput) / 2, config.targetEigenCount, round(config.gapIndexFactor * config.targetEigenCount));
[status, out] = system(cmd);
if status ~= 0
    error("Eigs coefficient inference failed.\nCommand:\n%s\n\nOutput:\n%s", cmd, out);
end
coefficients = readmatrix(outputCsv);
end

function bounds = chebyshevBounds(probeInput, normSafetyFactor, config)
switch config.chebyshevOption
    case 1
        bounds.lower = (1 - normSafetyFactor / config.normPadding) / config.operatorScale;
        bounds.upper = probeInput(104);
    case 2
        bounds.lower = 0;
        bounds.upper = probeInput(max(1, round(config.gapIndexFactor * config.targetEigenCount) - 10));
    otherwise
        error("Unsupported chebyshevOption=%d.", config.chebyshevOption);
end
if ~(isfinite(bounds.lower) && isfinite(bounds.upper) && bounds.upper > bounds.lower)
    error("Invalid Chebyshev bounds: lower=%.6e upper=%.6e.", bounds.lower, bounds.upper);
end
end

function curves = buildAmplificationCurves(coefficients, spectrumGrid, bounds, config)
theta = spectrumGrid(:);
if numel(theta) < round(config.gapIndexFactor * config.targetEigenCount) + 1
    error("Reference spectrum is too short for the configured target and gap indices.");
end

autospecScalar = @(t) applyAutospecPolynomial(1, @(z) t .* z, double(coefficients), 1);
autospecScale = autospecScalar(0);
autospecValues = abs(arrayfun(autospecScalar, theta) / autospecScale);

chebyshevScalar = normalizedChebyshevScalar(bounds, config.chebyshevDegree);
chebyshevValues = abs(arrayfun(chebyshevScalar, theta));

powerCoefficients = coefficients;
powerCoefficients(:, 1:3) = 0;
powerCoefficients(:, 4) = 1;
powerScalar = @(t) applyAutospecPolynomial(1, @(z) t .* z, double(powerCoefficients), 1);
powerValues = abs(arrayfun(powerScalar, theta));

curves.theta = theta;
curves.autospec = autospecValues;
curves.chebyshev = chebyshevValues;
curves.power = powerValues;
end

function ratios = computeGapRatios(curves, config)
k = config.targetEigenCount;
gapStart = round(config.gapIndexFactor * k) + 1;
ratios.autospec = curves.autospec(k) / max(curves.autospec(gapStart:end));
ratios.chebyshev = curves.chebyshev(k) / max(curves.chebyshev(gapStart:end));
ratios.power = curves.power(k) / max(curves.power(gapStart:end));
ratios.normalizedAutospecGain = log(ratios.autospec) / log(ratios.power);
ratios.normalizedChebyshevGain = log(ratios.chebyshev) / log(ratios.power);
end

function f = normalizedChebyshevScalar(bounds, degree)
midpoint = (bounds.lower + bounds.upper) / 2;
radius = (bounds.upper - bounds.lower) / 2;
normalizer = chebTScalar(degree, (0 - midpoint) / radius);
raw = @(t) chebTScalar(degree, (t - midpoint) / radius) / normalizer;
scale = raw(0);
f = @(t) raw(t) / scale;
end

function plotRatioSummary(perProbe, figuresDir, baseName, seed, config)
probeIterations = cellfun(@(x) x.probeIter, perProbe);
autospecGain = cellfun(@(x) x.ratios.normalizedAutospecGain, perProbe);
chebyshevGain = cellfun(@(x) x.ratios.normalizedChebyshevGain, perProbe);

fig = figure("Color", "w", "Visible", "off");
hold on; grid on;
plot(probeIterations, autospecGain, "-o", "LineWidth", 2.0, "DisplayName", "AutoSpec");
plot(probeIterations, chebyshevGain, "-s", "LineWidth", 2.0, "DisplayName", "Chebyshev");
xlabel("Lanczos probe iterations");
ylabel("Eigval gap improvement");
legend("Location", "best");
title(sprintf("%s, k=%d, seed=%d", baseName, config.targetEigenCount, seed), "Interpreter", "none");

stem = sprintf("log_ratio_vs_lanczos_%s_k_%d_seed_%d", baseName, config.targetEigenCount, seed);
savefig(fig, fullfile(figuresDir, stem + ".fig"));
exportgraphics(fig, fullfile(figuresDir, stem + ".pdf"), "ContentType", "vector");
close(fig);
end

function convergenceResults = runConvergencePlots(operator, spectrumGrid, perProbe, figuresDir, baseName, seed, matrixSize, config)
if exist("eigs_output_residuals", "file") ~= 2
    error("Convergence plots require eigs_output_residuals.m on the MATLAB path.");
end

probeIterations = cellfun(@(x) x.probeIter, perProbe);
[~, probeIndex] = min(abs(probeIterations - config.convergenceProbeIteration));
probeData = perProbe{probeIndex};
probeIter = probeData.probeIter;

operators = buildConvergenceOperators(operator, probeData.coefficients, probeData.chebyshevBounds, config);
startVector = randn(matrixSize, 1);
startVector = startVector / norm(startVector);
requestedEigenvalues = config.targetEigenCount + config.convergenceRequestExtraEigenvalues;
subspaceDimension = max(2 * requestedEigenvalues, config.subspaceDimensionFactor * config.targetEigenCount);

fprintf("\nConvergence plots: %s, seed %d, probe %d\n", baseName, seed, probeIter);
autospecResult = runEigsWithHistory("eigs_nn_approx", operators.autospec, operator, startVector, ...
    requestedEigenvalues, subspaceDimension, config);
chebyshevResult = runEigsWithHistory("eigs_cheb_approx", operators.chebyshev, operator, startVector, ...
    requestedEigenvalues, subspaceDimension, config);
powerResult = runEigsWithHistory("eigs_uprec_approx", operators.power, operator, startVector, ...
    requestedEigenvalues, subspaceDimension, config);

convergenceResults.probeIter = probeIter;
convergenceResults.autospec = autospecResult;
convergenceResults.chebyshev = chebyshevResult;
convergenceResults.power = powerResult;

plotEigenConvergence( ...
    {powerResult, autospecResult}, ...
    {operators.powerScalar, operators.autospecScalar}, ...
    {"Power iteration", "AutoSpec"}, ...
    spectrumGrid, figuresDir, baseName, seed, probeIter, "nn_baseline", config);

plotEigenConvergence( ...
    {powerResult, autospecResult, chebyshevResult}, ...
    {operators.powerScalar, operators.autospecScalar, operators.chebyshevScalar}, ...
    {"Power iteration", "AutoSpec", "Chebyshev"}, ...
    spectrumGrid, figuresDir, baseName, seed, probeIter, "nn_cheb", config);
end

function operators = buildConvergenceOperators(operator, coefficients, bounds, config)
coefficientMatrix = double(coefficients);

operators.autospec = @(x) applyAutospecPolynomial(x, operator, coefficientMatrix, 1);
operators.autospecScalar = @(t) applyAutospecPolynomial(1, @(z) t .* z, coefficientMatrix, 1);

operators.chebyshev = @(x) applyChebyshevPolynomialOperator(operator, bounds, config.chebyshevDegree, x);
operators.chebyshevScalar = normalizedChebyshevScalar(bounds, config.chebyshevDegree);

powerCoefficients = coefficientMatrix;
powerCoefficients(:, 1:3) = 0;
powerCoefficients(:, 4) = 1;
operators.power = @(x) applyAutospecPolynomial(x, operator, powerCoefficients, 1);
operators.powerScalar = @(t) applyAutospecPolynomial(1, @(z) t .* z, powerCoefficients, 1);
end

function out = runEigsWithHistory(label, eigsOperator, trueOperator, startVector, requestedEigenvalues, subspaceDimension, config)
n = numel(startVector);
[V, D, flag, outputEigs] = eigs_output_residuals( ...
    @(x) eigsOperator(x), n, requestedEigenvalues, "largestabs", ...
    "Tolerance", config.convergenceTolerance, ...
    "MaxIterations", config.convergenceMaxIterations, ...
    "SubspaceDimension", subspaceDimension, ...
    "StartVector", startVector, ...
    "IsFunctionSymmetric", false, ...
    "FailureTreatment", "keep");

V = real(V);
trueEigenvalues = diag(V' * trueOperator(V));
trueResiduals = vecnorm(trueOperator(V) - V .* trueEigenvalues.', 2, 1).';

out.label = char(label);
out.flag = flag;
out.outputEigenvalues = diag(D);
out.trueEigenvalues = trueEigenvalues;
out.trueResiduals = trueResiduals;
out.residualHistory = getOutputField(outputEigs, "res", []);
out.eigenvalueHistory = getOutputField(outputEigs, "eigs", []);
out.isNotConverged = getOutputField(outputEigs, "isNotConverged", []);
out.totalIterations = size(out.eigenvalueHistory, 2);

fprintf("%s: eigs done. flag=%d, history columns=%d\n", ...
    out.label, out.flag, out.totalIterations);
end

function value = getOutputField(s, fieldName, defaultValue)
if isstruct(s) && isfield(s, fieldName)
    value = s.(fieldName);
else
    value = defaultValue;
end
end

function plotEigenConvergence(results, scalarMaps, displayNames, spectrumGrid, figuresDir, baseName, seed, probeIter, comparisonName, config)
for iShow = config.convergencePlotEigenvalues
    fig = figure("Color", "w", "Visible", "off");
    hold on; grid on;
    maxIterations = max(cellfun(@(x) size(x.eigenvalueHistory, 2), results));

    for r = 1:numel(results)
        result = results{r};
        if isempty(result.eigenvalueHistory) || iShow > size(result.eigenvalueHistory, 1)
            warning("Skipping %s convergence curve for eigenvalue %d; no eigs history was recorded.", ...
                result.label, iShow);
            continue;
        end

        eigenvalueHistory = result.eigenvalueHistory(iShow, :);
        eigenvalueHistory = padHistory(eigenvalueHistory, maxIterations);
        referenceEigenvalue = scalarMaps{r}(spectrumGrid(iShow));
        relativeError = abs(eigenvalueHistory - referenceEigenvalue) ./ max(abs(referenceEigenvalue), eps);

        semilogy(1:maxIterations, relativeError, "-", "LineWidth", 2.5, ...
            "DisplayName", displayNames{r});

        firstE10 = find(relativeError < 1e-10, 1, "first");
        firstE8 = find(relativeError < 1e-8, 1, "first");
        fprintf("%-20s %-20s probe=%4d eigenval=%2d its to error 1e-10=%4s its to error 1e-8=%4s\n", ...
            baseName, displayNames{r}, probeIter, iShow, iterationText(firstE10), iterationText(firstE8));
    end

    ax = gca;
    set(ax, "FontName", "Times New Roman", "FontSize", 18, "LineWidth", 1.0, "YScale", "log");
    xlabel("eigs outer iteration", "FontName", "Times New Roman", "FontSize", 22);
    ylabel("Relative error", "FontName", "Times New Roman", "FontSize", 22);
    xlim([1 max(1, maxIterations)]);
    ylim([1e-10 10]);
    legend("Location", "best", "FontName", "Times New Roman", "FontSize", 18);

    stem = sprintf("eigconv_i%d_matrix%s_k%d_seed_%d_probe_%d_%s", ...
        iShow, baseName, config.targetEigenCount, seed, probeIter, comparisonName);
    savefig(fig, fullfile(figuresDir, stem + ".fig"));
    exportgraphics(fig, fullfile(figuresDir, stem + ".pdf"), "ContentType", "vector");
    close(fig);
end
end

function padded = padHistory(history, targetLength)
history = history(:).';
if isempty(history)
    padded = nan(1, targetLength);
elseif numel(history) >= targetLength
    padded = history(1:targetLength);
else
    padded = [history, repmat(history(end), 1, targetLength - numel(history))];
end
end

function text = iterationText(iteration)
if isempty(iteration)
    text = "n/a";
else
    text = string(iteration);
end
end

function y = applyChebyshevPolynomialOperator(operator, bounds, degree, x)
midpoint = (bounds.lower + bounds.upper) / 2;
radius = (bounds.upper - bounds.lower) / 2;
shiftedOperator = @(z) (operator(z) - midpoint * z) / radius;
normalizer = chebTScalar(degree, (0 - midpoint) / radius);
y = chebTApply(shiftedOperator, x, degree) / normalizer;
end

function y = chebTApply(operator, x, degree)
if degree == 0
    y = x;
    return;
elseif degree == 1
    y = operator(x);
    return;
end

t0 = x;
t1 = operator(x);
for j = 1:degree - 1
    t2 = 2 * operator(t1) - t0;
    t0 = t1;
    t1 = t2;
end
y = t1;
end

function y = applyAutospecPolynomial(x, matrix, coefficientMatrix, operatorNorm)
normalizedMatrix = @(t) matrix(t) / operatorNorm;
previousVector = x;
currentVector = normalizedMatrix(x);
for i = 1:size(coefficientMatrix, 1)
    c = coefficientMatrix(i, :);
    operatorAppliedVector = normalizedMatrix(currentVector);
    nextCurrentVector = c(1) * x + c(2) * previousVector + c(3) * currentVector + c(4) * operatorAppliedVector;
    previousVector = currentVector;
    currentVector = nextCurrentVector;
end
y = currentVector;
end

function value = chebTScalar(degree, z)
if degree == 0
    value = 1;
elseif degree == 1
    value = z;
elseif abs(z) <= 1
    value = cos(degree * acos(z));
elseif z > 1
    value = cosh(degree * acosh(z));
else
    value = (-1)^degree * cosh(degree * acosh(-z));
end
end

function s = shellQuote(x)
s = ['"' char(string(x)) '"'];
end

function safeRmdir(pathToRemove)
if isfolder(pathToRemove)
    try
        rmdir(pathToRemove, "s");
    catch
    end
end
end
