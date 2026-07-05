function coefficients = infer_autospec_coefficients_from_probe(probeInput, modelDir, pythonExe, options)
%INFER_AUTOSPEC_COEFFICIENTS_FROM_PROBE Infer AutoSpec coefficients from spectral probe data.
%
% This is the self-contained transfer wrapper for:
%   linsolve_model_15_layer.pth

arguments
    probeInput (:,:) double
    modelDir (1,1) string
    pythonExe (1,1) string = "python3"

    options.modelName (1,1) string = "linsolve_model_15_layer"
    options.degree (1,1) double = 15
    options.numCoeffs (1,1) double = 4
    options.backboneInputDim (1,1) double = 5
    options.eigsDim (1,1) double = 20
    options.approxInference (1,1) logical = true
end

checkpointPath = fullfile(modelDir, "checkpoints", options.modelName + ".pth");
modelSourcePath = fullfile(modelDir, "autospec_model.py");
inferenceScript = fullfile(modelDir, "infer_autospec_coefficients.py");

assert(isfile(checkpointPath), "Model checkpoint not found: " + checkpointPath);
assert(isfile(modelSourcePath), "Missing model source: " + modelSourcePath);
assert(isfile(inferenceScript), "Missing inference script: " + inferenceScript);

if strlength(strtrim(pythonExe)) == 0
    pythonExe = "python3";
end

probeRow = double(probeInput(:).');
expectedLen = 4 * options.eigsDim;
if numel(probeRow) ~= expectedLen
    warning("Input length is %d, expected %d for AutoSpec.", numel(probeRow), expectedLen);
end

workDir = fullfile(tempdir, "autospec_coeffs_" + string(java.util.UUID.randomUUID));
mkdir(workDir);
cleanupTempDir = onCleanup(@() safeRmdir(workDir));

tempModelPath = fullfile(workDir, "autospec_model.py");
copyfile(modelSourcePath, tempModelPath);
patchModelToCpu(tempModelPath);

inputCsvPath = fullfile(workDir, "input.csv");
outputCsvPath = fullfile(workDir, "coeffs.csv");

writematrix(probeRow, inputCsvPath);

command = sprintf('%s %s --checkpoint_path %s --input_csv %s --output_csv %s --degree %d --num_coeffs %d --num_layers %d --backbone_input_dim %d --eigs_dim %d --approx_inference %d --model_py %s', ...
    shellQuote(pythonExe), shellQuote(inferenceScript), shellQuote(checkpointPath), ...
    shellQuote(inputCsvPath), shellQuote(outputCsvPath), options.degree, options.numCoeffs, options.degree, ...
    options.backboneInputDim, options.eigsDim, double(options.approxInference), shellQuote(tempModelPath));

[status, commandOutput] = system(command);
if status ~= 0
    error("Python coefficient inference failed.\nCommand:\n%s\n\nOutput:\n%s", command, commandOutput);
end

coefficients = readmatrix(outputCsvPath);
end

function patchModelToCpu(tempModelPath)
fileText = fileread(tempModelPath);
patchedText = regexprep(fileText, 'device\s*=\s*torch\.device\("mps".*?else\s*"cpu"\)', ...
    'device = torch.device("cpu")', 'once');
if strcmp(fileText, patchedText)
    patchedText = regexprep(fileText, 'device\s*=\s*torch\.device\([^\n\r]*\)', ...
        'device = torch.device("cpu")', 'once');
end
fileId = fopen(tempModelPath, "w");
if fileId < 0, error("Cannot patch model file: %s", tempModelPath); end
cleanupFile = onCleanup(@() fclose(fileId));
fwrite(fileId, patchedText);
end

function s = shellQuote(x)
s = ['"' char(string(x)) '"'];
end

function safeRmdir(d)
if isfolder(d)
    try
        rmdir(d, "s");
    catch
    end
end
end
