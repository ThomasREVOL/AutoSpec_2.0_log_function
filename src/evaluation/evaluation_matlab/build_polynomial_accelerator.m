function [P, info] = build_polynomial_accelerator(matrixOrOperator, options)
%BUILD_POLYNOMIAL_ACCELERATOR Build a polynomial accelerator operator.
%
%   [P, info] = build_polynomial_accelerator(A)
%   [P, info] = build_polynomial_accelerator(A, Method="chebyshev")
%   [P, info] = build_polynomial_accelerator(Afun, MatrixSize=n)
%
% Inputs
%   matrixOrOperator:
%       Sparse/dense square matrix A, or a function handle Afun(x)=A*x.
%
% Name-value options
%   Method:
%       "autospec"  - learned AutoSpec polynomial preconditioner.
%       "chebyshev" - classical Chebyshev polynomial preconditioner.
%       "neumann"   - truncated Neumann inverse polynomial.
%   MatrixSize:
%       Required only when matrixOrOperator is a function handle.
%   LanczosIterations:
%       Number of Lanczos iterations used for spectral probing.
%   Degree:
%       Polynomial degree for Chebyshev and Neumann. AutoSpec uses Degree-1
%       network iterations so it matches checkpoints named like
%       linsolve_model_10_layer when Degree=11.
%   M:
%       Optional inverse first-level preconditioner. Matrices are applied as
%       y = M*x. Function handles are expected to apply the inverse
%       preconditioner directly, e.g. y = M(x).
%
% Output
%   P:
%       Function handle. Apply as z = P(r), where r is a residual vector.
%   info:
%       Struct containing the spectral probe, interval estimates, model
%       coefficients when Method="autospec", and the preconditioned operator
%       info.AP = @(x) A(P(x)).

arguments
    matrixOrOperator
    options.Method (1,1) string {mustBeMember(options.Method, ["autospec","chebyshev","neumann"])} = "autospec"
    options.MatrixSize (1,1) double = NaN
    options.LanczosIterations (1,1) double = 200
    options.NumProbeValues (1,1) double = 20
    options.ModelName (1,1) string = "linsolve_model_10_layer"
    options.ModelDir (1,1) string = ""
    options.PythonExe (1,1) string = ""
    options.M = []
    options.Degree (1,1) double = NaN
    options.BackboneInputDim (1,1) double = 5
    options.EigsDim (1,1) double = 20
    options.ApproxInference (1,1) logical = true
    options.RandomSeed (1,1) double = 50
    options.SymmetryTolerance (1,1) double = 1e-12
end

paths = configureEvaluationPaths(options.ModelDir, options.PythonExe);
[matrixOperator, matrixSize] = prepareOperator(matrixOrOperator, options);
[firstLevelSolve, hasFirstLevelPreconditioner] = prepareFirstLevelPreconditioner(options.M, matrixSize);
buildTimer = tic;

if isnan(options.Degree)
    degree = inferLayerCountFromModelName(options.ModelName) + 1;
else
    degree = options.Degree;
end

if ~isfinite(degree) || floor(degree) ~= degree || degree < 1
    error("Degree must be a positive integer.");
end
autospecDegree = degree - 1;
if autospecDegree < 1
    error("AutoSpec requires Degree >= 2 because it uses Degree-1 network iterations.");
end
numAutospecIterations = autospecDegree;

rng(options.RandomSeed);
probeTimer = tic;
probeInput = abs(buildSpectralProbeInput( ...
    matrixOperator, firstLevelSolve, hasFirstLevelPreconditioner, ...
    matrixSize, options.NumProbeValues, options.LanczosIterations));
probeRuntimeSeconds = toc(probeTimer);

scalingFactor = probeInput(1);
scaledMatrixOperator = @(x) matrixOperator(x) / scalingFactor;
scaledProbeInput = probeInput ./ scalingFactor;
lowerEigenEstimate = scaledProbeInput(options.NumProbeValues * 3) * scalingFactor;
upperEigenEstimate = scaledProbeInput(1) * scalingFactor;

info = struct();
info.method = options.Method;
info.matrixSize = matrixSize;
info.probeInput = probeInput;
info.scaledProbeInput = scaledProbeInput;
info.scalingFactor = scalingFactor;
info.lowerEigenEstimate = lowerEigenEstimate;
info.upperEigenEstimate = upperEigenEstimate;
info.degree = degree;
info.chebyshevDegree = degree;
info.neumannDegree = degree;
info.autospecDegree = autospecDegree;
info.modelName = options.ModelName;
info.modelDir = paths.modelDir;
info.pythonExe = paths.pythonExe;
info.probeRuntimeSeconds = probeRuntimeSeconds;
info.coefficientInferenceRuntimeSeconds = 0;
info.mapConstructionRuntimeSeconds = 0;

switch options.Method
    case "autospec"
        coefficientTimer = tic;
        coefficients = infer_autospec_coefficients_from_probe( ...
            scaledProbeInput(1:options.NumProbeValues * 4), paths.modelDir, paths.pythonExe, ...
            modelName=options.ModelName, degree=autospecDegree, ...
            backboneInputDim=options.BackboneInputDim, eigsDim=options.EigsDim, ...
            approxInference=options.ApproxInference);
        info.coefficientInferenceRuntimeSeconds = toc(coefficientTimer);
        coefficients = coefficients(1:numAutospecIterations, :);
        mapTimer = tic;
        P = buildAutospecMap(coefficients, scaledMatrixOperator, firstLevelSolve);
        info.mapConstructionRuntimeSeconds = toc(mapTimer);
        info.autospecCoefficients = coefficients;
        info.numCoeffs = size(coefficients, 2);

    case "chebyshev"
        mapTimer = tic;
        P = buildChebyshevMap( ...
            scaledMatrixOperator, firstLevelSolve, scalingFactor, ...
            lowerEigenEstimate, upperEigenEstimate, degree);
        info.mapConstructionRuntimeSeconds = toc(mapTimer);

    case "neumann"
        mapTimer = tic;
        P = buildNeumannMap( ...
            scaledMatrixOperator, firstLevelSolve, scalingFactor, ...
            upperEigenEstimate, degree);
        info.mapConstructionRuntimeSeconds = toc(mapTimer);
end

info.P = P;
info.AP = @(x) matrixOperator(P(x));
info.hasFirstLevelPreconditioner = hasFirstLevelPreconditioner;
info.totalBuildRuntimeSeconds = toc(buildTimer);
end

function paths = configureEvaluationPaths(modelDir, pythonExe)
thisDir = fileparts(mfilename("fullpath"));

if isfile(fullfile(thisDir, "autospec_transfer_paths.m"))
    addpath(thisDir);
    transferPaths = autospec_transfer_paths();
    addpath(char(transferPaths.matlabHelpersDir));
    addpath(char(transferPaths.modelDir));
else
    transferPaths = struct();
    transferPaths.modelDir = fullfile(thisDir, "pytorch_model");
    transferPaths.pythonExe = "python3";
    addpath(fullfile(thisDir, "matlab_helpers"));
    addpath(char(transferPaths.modelDir));
end

if strlength(modelDir) == 0
    paths.modelDir = transferPaths.modelDir;
else
    paths.modelDir = modelDir;
end

if strlength(pythonExe) == 0
    paths.pythonExe = transferPaths.pythonExe;
else
    paths.pythonExe = pythonExe;
end
end

function [matrixOperator, matrixSize] = prepareOperator(matrixOrOperator, options)
if isa(matrixOrOperator, 'function_handle')
    if isnan(options.MatrixSize)
        error("MatrixSize is required when matrixOrOperator is a function handle.");
    end
    matrixSize = options.MatrixSize;
    matrixOperator = matrixOrOperator;
    return;
end

matrix = sparse(matrixOrOperator);
if size(matrix, 1) ~= size(matrix, 2)
    error("Input matrix must be square.");
end
if norm(matrix' - matrix, "fro") > norm(matrix, "fro") * options.SymmetryTolerance
    error("Input matrix must be symmetric.");
end

matrixSize = size(matrix, 1);
matrixOperator = @(x) matrix * x;
end

function [firstLevelSolve, hasFirstLevelPreconditioner] = prepareFirstLevelPreconditioner(M, matrixSize)
hasFirstLevelPreconditioner = ~isempty(M);

if ~hasFirstLevelPreconditioner
    firstLevelSolve = @(x) x;
    return;
end

validatePreconditionerSize(M, matrixSize);

firstLevelSolve = @(x) applyInversePreconditioner(M, x);
end

function validatePreconditionerSize(preconditioner, matrixSize)
if isa(preconditioner, 'function_handle')
    return;
end
if ~ismatrix(preconditioner) || size(preconditioner, 1) ~= matrixSize || size(preconditioner, 2) ~= matrixSize
    error("M must be a square matrix of size MatrixSize, or a function handle.");
end
end

function y = applyInversePreconditioner(M, x)
if isa(M, 'function_handle')
    y = M(x);
else
    y = M * x;
end
end

function probeInput = buildSpectralProbeInput(matrixOperator, firstLevelSolve, hasFirstLevelPreconditioner, matrixSize, numProbeValues, lanczosIterations)
probeOptions.n = matrixSize;
probeOptions.return_Q = 0;
if hasFirstLevelPreconditioner
    probeOptions.Binv = firstLevelSolve;
    probeOptions.generalized = true;
end
out = lanczos_extremal_ritz(matrixOperator, lanczosIterations, numProbeValues, randn(matrixSize, 1), probeOptions);
[~, smallEigenSortIndex] = sort(abs(out.theta_small), "descend");
probeInput(1:numProbeValues) = out.theta_large;
probeInput(numProbeValues + 1:2 * numProbeValues) = out.res_large;
probeInput(2 * numProbeValues + 1:3 * numProbeValues) = out.theta_small(smallEigenSortIndex);
probeInput(3 * numProbeValues + 1:4 * numProbeValues) = out.res_small(smallEigenSortIndex);
probeInput = full(probeInput);
end

function layerCount = inferLayerCountFromModelName(modelName)
tokens = regexp(char(modelName), '(\d+)[_\s-]*layer', 'tokens', 'once');
if isempty(tokens)
    error("Could not infer the number of layers from ModelName='%s'. Expected a name like linsolve_model_10_layer.", modelName);
end
layerCount = str2double(tokens{1});
end

function chebyshevMap = buildChebyshevMap(matrixOperator, firstLevelSolve, scalingFactor, lowerEigenEstimate, upperEigenEstimate, chebyshevDegree)
midpoint = (lowerEigenEstimate + upperEigenEstimate) / 2;
spectralRadius = (upperEigenEstimate - lowerEigenEstimate) / 2;
rhos = chebyshevRhos(midpoint, spectralRadius, chebyshevDegree + 1);
recurrenceOp = @(x) scalingFactor * matrixOperator(firstLevelSolve(x));
chebyshevMap = @(y) firstLevelSolve(applyChebyshevRecurrence(recurrenceOp, midpoint, spectralRadius, rhos, y, chebyshevDegree));
end

function rhos = chebyshevRhos(midpoint, spectralRadius, matrixSize)
sigma = midpoint / spectralRadius;
rhos = zeros(1, matrixSize);
rhos(1) = 1 / (2 * sigma - 1 / sigma);
for i = 2:matrixSize
    rhos(i) = 1 / (2 * sigma - rhos(i - 1));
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

function autospecMap = buildAutospecMap(coefficients, matrixOperator, firstLevelSolve)
coefficientMatrix = double(coefficients);
autospecMap = @(x) firstLevelSolve(applyAutospecPolynomial(x, @(t) matrixOperator(firstLevelSolve(t)), coefficientMatrix, 1));
end

function neumannMap = buildNeumannMap(matrixOperator, firstLevelSolve, scalingFactor, upperEigenEstimate, degree)
if ~(isfinite(upperEigenEstimate) && upperEigenEstimate > 0)
    error("Neumann scaling must be positive and finite.");
end
recurrenceOp = @(x) scalingFactor * matrixOperator(firstLevelSolve(x));
neumannMap = @(y) firstLevelSolve(applyNeumannInverse(recurrenceOp, y, upperEigenEstimate, degree));
end

function solution = applyNeumannInverse(operator, residual, beta, degree)
term = residual / beta;
solution = term;
for k = 1:degree
    term = term - operator(term) / beta;
    solution = solution + term;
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
