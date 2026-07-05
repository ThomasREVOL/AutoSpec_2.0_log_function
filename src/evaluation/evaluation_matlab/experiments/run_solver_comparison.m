function expDir = run_solver_comparison(outputRootDir, matricesDir, modelName)
%RUN_SOLVER_COMPARISON Compare AutoSpec with baseline polynomial preconditioners.
%
% Edit autospec_transfer_paths.m to change package
% directories or the Python executable. Run from this folder with:
%
%   expDir = run_solver_comparison();
%   expDir = run_solver_comparison("/path/to/output_data");
%   expDir = run_solver_comparison("/path/to/output_data", "/path/to/test_matrices");

arguments
    outputRootDir (1,1) string = ""
    matricesDir (1,1) string = ""
    modelName (1,1) string = "linsolve_model_10_layer"
end

experimentsDir = fileparts(mfilename("fullpath"));
rootDir = fileparts(experimentsDir);
addpath(rootDir);
addpath(experimentsDir);
paths = autospec_transfer_paths();
config = defaultConfig(paths, outputRootDir, matricesDir, modelName);

addpath(char(config.modelDir));
addpath(char(config.spectralProbeDir));

if ~exist(config.outputRootDir, "dir"), mkdir(config.outputRootDir); end
timestampText = char(datetime("now", "Format", "yyyy-MM-dd_HHmmss"));
expDir = fullfile(config.outputRootDir, "solver_comparison_" + string(timestampText) + "_" + config.modelName);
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

globalSummary = table('Size', [0 21], ...
    'VariableTypes', ["string","double","double","double","double","double", ...
                      "double","double","double","double","double","double", ...
                      "double","double","double","double","double","double", ...
                      "double","double","double"], ...
    'VariableNames', {'baseName','seed','probeIter','matrixSize','lowerEigenEstimate','upperEigenEstimate', ...
                      'buildRuntimeNeumann','buildRuntimeChebyshev','buildRuntimeAutospec', ...
                      'solveRuntimeUnaccelerated','iterationsUnaccelerated','finalTrueUnaccelerated', ...
                      'solveRuntimeNeumann','iterationsNeumann','finalTrueNeumann', ...
                      'solveRuntimeChebyshev','iterationsChebyshev','finalTrueChebyshev', ...
                      'solveRuntimeAutospec','iterationsAutospec','finalTrueAutospec'});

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
        if ~exist(resultsDir, "dir"), mkdir(resultsDir); end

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

        matrix = sparse(Problem.A);
        matrixSize = size(matrix, 1);
        matrixOperator = @(x) matrix * x;

        if norm(matrix' - matrix, "fro") > norm(matrix, "fro") * 1e-12
            error("Problem %s is not symmetric. This transfer experiment only supports symmetric matrices.", baseName);
        end

        preprocessFlags = getPreprocessFlags(config.preconditionerType);
        scalingFactorMatrix = buildLeftScaling(matrix, preprocessFlags);
        inversePreconditioner = @(x) ((scalingFactorMatrix \ x)' / scalingFactorMatrix)';

        b = randn(matrixSize, 1);
        b = b / norm(b);

        unacceleratedMap = @(y) inversePreconditioner(y);
        unacceleratedResult = runRestartedSolver( ...
            "unaccelerated", unacceleratedMap, matrixOperator, b, ...
            config.tol, config.restartFactor, config.maxTotalIter);

        perProblem = cell(1, numel(config.lanczosIterations));
        for j = 1:numel(config.lanczosIterations)
            probeIter = config.lanczosIterations(j);
            rng(seed);
            
            acceleratorOptions = { ...
            "ModelDir", config.modelDir, ...
            "PythonExe", config.pythonExe, ...
            "M", inversePreconditioner, ...
            "LanczosIterations", probeIter, ...
            "NumProbeValues", config.numProbeValues, ...
            "Degree", config.degree, ...
            "RandomSeed", seed};
            buildTimer = tic;
            [neumannMap, neumannInfo] = build_polynomial_accelerator( ...
                matrix, acceleratorOptions{:}, "Method", "neumann");
            neumannInfo.buildRuntimeSeconds = toc(buildTimer);

            buildTimer = tic;
            [classicalChebyshevMap, chebyshevInfo] = build_polynomial_accelerator( ...
                matrix, acceleratorOptions{:}, "Method", "chebyshev");
            chebyshevInfo.buildRuntimeSeconds = toc(buildTimer);

            buildTimer = tic;
            [autospecMap, autospecInfo] = build_polynomial_accelerator( ...
                matrix, acceleratorOptions{:}, "Method", "autospec", "ModelName", config.modelName);
            autospecInfo.buildRuntimeSeconds = toc(buildTimer);

            lowerEigenEstimate = autospecInfo.lowerEigenEstimate;
            upperEigenEstimate = autospecInfo.upperEigenEstimate;

            neumannResult = runRestartedSolver( ...
                "neumann", neumannMap, matrixOperator, b, ...
                config.tol, config.restartFactor, ceil(config.maxTotalIter / 2));

            classicalChebyshevResult = runRestartedSolver( ...
                "chebyshev_classical", classicalChebyshevMap, matrixOperator, b, ...
                config.tol, config.restartFactor, ceil(config.maxTotalIter / 2));
            
            autospecResult = runRestartedSolver( ...
                "autospec", autospecMap, matrixOperator, b, ...
                config.tol, config.restartFactor, ceil(config.maxTotalIter / 2));

            fprintf("\n==================== Summary (%s, seed %d, probe %d) ====================\n", ...
                baseName, seed, probeIter);
            printSummary(unacceleratedResult);
            printSummary(neumannResult);
            printSummary(classicalChebyshevResult);
            printSummary(autospecResult);
            fprintf("%-24s build=%.3fs solve=%.3fs\n", "unaccelerated", 0, unacceleratedResult.solveRuntimeSeconds);
            fprintf("%-24s build=%.3fs solve=%.3fs\n", "neumann", neumannInfo.buildRuntimeSeconds, neumannResult.solveRuntimeSeconds);
            fprintf("%-24s build=%.3fs solve=%.3fs\n", "chebyshev_classical", chebyshevInfo.buildRuntimeSeconds, classicalChebyshevResult.solveRuntimeSeconds);
            fprintf("%-24s build=%.3fs solve=%.3fs\n", "autospec", autospecInfo.buildRuntimeSeconds, autospecResult.solveRuntimeSeconds);

            perProblem{j}.matrixSize = matrixSize;
            perProblem{j}.lowerEigenEstimate = lowerEigenEstimate;
            perProblem{j}.upperEigenEstimate = upperEigenEstimate;
            perProblem{j}.probeIter = probeIter;
            perProblem{j}.neumannInfo = neumannInfo;
            perProblem{j}.chebyshevInfo = chebyshevInfo;
            perProblem{j}.autospecInfo = autospecInfo;
            perProblem{j}.unacceleratedResult = unacceleratedResult;
            perProblem{j}.unpreconditionedResult = unacceleratedResult;
            perProblem{j}.neumannResult = neumannResult;
            perProblem{j}.classicalChebyshevResult = classicalChebyshevResult;
            perProblem{j}.autospecResult = autospecResult;

            globalSummary = [globalSummary; {string(baseName), seed, probeIter, matrixSize, lowerEigenEstimate, upperEigenEstimate, ...
                neumannInfo.buildRuntimeSeconds, chebyshevInfo.buildRuntimeSeconds, autospecInfo.buildRuntimeSeconds, ...
                unacceleratedResult.solveRuntimeSeconds, unacceleratedResult.totalIterations, finalTrue(unacceleratedResult), ...
                neumannResult.solveRuntimeSeconds, neumannResult.totalIterations, finalTrue(neumannResult), ...
                classicalChebyshevResult.solveRuntimeSeconds, classicalChebyshevResult.totalIterations, finalTrue(classicalChebyshevResult), ...
                autospecResult.solveRuntimeSeconds, autospecResult.totalIterations, finalTrue(autospecResult)}]; %#ok<AGROW>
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

function config = defaultConfig(paths, outputRootDir, matricesDir, modelName)
config.rootDir = paths.rootDir;
config.modelName = modelName;
config.baseNames = {'laplacian','thermal1','parabolic_fem'};

config.seeds = 50;
config.maxTotalIter = 15000;
config.tol = 1e-14;
config.restartFactor = 1e-8;
config.numAutospecIterations = inferLayerCountFromModelName(config.modelName);
config.numProbeValues = 20;
config.degree = config.numAutospecIterations + 1;
config.lanczosIterations = 200;
%config.preconditionerType = "ichol"; %"jacobi" "ichol" "none"
config.preconditionerType = "jacobi"; %"jacobi" "ichol" "none"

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
    error("Could not infer the number of layers from modelName='%s'. Expected a name like linsolve_model_15_layer.", modelName);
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
    scalingFactorMatrix = speye(size(matrix, 1), size(matrix, 2));
end
end

function out = runRestartedSolver(label, mapToSolution, matrixOperator, b, tol, restartFactor, maxTotalIter)
rhsNorm = norm(b);

x = mapToSolution(zeros(size(b)));
trueResidual = b - matrixOperator(x);
relativeTrueResidual = norm(trueResidual) / rhsNorm;

totalIterations = 0;
iterationBudgetCount = 0;
residualHistory = [];
trueResidualHistory = [];

fprintf("%s: start relres(true)=%.4e\n", label, relativeTrueResidual);
lastFlag = 1;
solveTimer = tic;
while iterationBudgetCount < maxTotalIter && relativeTrueResidual > tol
    finalReductionNeeded = tol / relativeTrueResidual;
    pcgTolerance = min(1, max(restartFactor, finalReductionNeeded));
    maxInnerIterations = maxTotalIter - totalIterations;
    innerRhs = trueResidual;
    
    [correction, flag, ~, iter, residualVector] = pcg(@(t) matrixOperator(t), innerRhs, pcgTolerance, maxInnerIterations, mapToSolution);
    
    %[correction, flag, ~, iter, residualVector] = gmres(@(t) matrixOperator(t), innerRhs, 500, pcgTolerance, maxInnerIterations, mapToSolution);
    %iter = (iter(1)-1)*500+iter(2);
    if ~isempty(residualVector)
        residualHistory = [residualHistory; residualVector(:)]; %#ok<AGROW>
    end

    totalIterations = totalIterations + iter;
    iterationBudgetCount = iterationBudgetCount + max(iter, 50);

    solutionUpdate = correction;
    x = x + solutionUpdate;
    trueResidual = trueResidual - matrixOperator(solutionUpdate);
    relativeTrueResidual = norm(trueResidual) / rhsNorm;

    if isempty(residualHistory)
        residualHistory = relativeTrueResidual;
    else
        residualHistory(end) = relativeTrueResidual;
    end
    trueResidualHistory = [trueResidualHistory; relativeTrueResidual]; %#ok<AGROW>
    lastFlag = flag;

    fprintf("%s: it=%4d, flag=%d, relres(true)=%.4e\n", ...
        label, totalIterations, flag, relativeTrueResidual);
    
end
solveRuntimeSeconds = toc(solveTimer);
fprintf("%s: solve runtime %.3f seconds\n", label, solveRuntimeSeconds);

out.label = char(label);
out.totalIterations = totalIterations;
out.flag = lastFlag;
out.residualHistory = residualHistory;
out.trueResidualHistory = trueResidualHistory;
out.solveRuntimeSeconds = solveRuntimeSeconds;
end

function printSummary(out)
fprintf("%-24s its=%4d flag=%d final(true)=%.3e\n", ...
    out.label, out.totalIterations, out.flag, finalTrue(out));
end

function val = finalTrue(out)
if isempty(out.trueResidualHistory)
    val = NaN;
else
    val = out.trueResidualHistory(end);
end
end
