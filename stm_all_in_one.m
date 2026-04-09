function stm_all_in_one(dataDir)
%STM_ALL_IN_ONE 支持张量机（STM）轴承故障诊断单文件版本
% 用法：
%   stm_all_in_one                    % 默认在当前目录/数据集目录找 .mat
%   stm_all_in_one('D:\your\dataset')
%
% 功能覆盖：
% 1) 张量降噪预处理；2) 时频张量特征；3) 支持张量机设计；4) 算法开发；5) 实验验证

clc; close all;
rng(42);

if nargin < 1 || strlength(string(dataDir)) == 0
    dataDir = fullfile(pwd, '数据集');
end
if ~isfolder(dataDir)
    warning('未找到目录: %s，改为当前目录。', dataDir);
    dataDir = pwd;
end

cfg = struct();
cfg.windowLength   = 2048;   % 每个样本切片长度
cfg.samplesPerFile = 24;     % 每个 mat 文件切多少个样本
cfg.freqBins       = 48;     % 时频图频率维
cfg.timeBins       = 48;     % 时频图时间维
cfg.rankF          = 12;     % 频率模态降维
cfg.rankT          = 12;     % 时间模态降维
cfg.trainRatio     = 0.70;   % 训练比例

fprintf('>>> 扫描目录: %s\n', dataDir);
caseTable = build_dataset_table(dataDir);

fprintf('>>> 构建样本（切片 + 去噪 + 时频张量）...\n');
[X, y, labelNames] = load_case_signals(caseTable, cfg);
fprintf('>>> 样本数: %d，张量尺寸: [%d x %d]\n', size(X,3), size(X,1), size(X,2));

% 分层划分
cv = cvpartition(y, 'HoldOut', 1 - cfg.trainRatio);
idxTrain = training(cv);
idxTest  = test(cv);

Xtr = X(:,:,idxTrain);
ytr = y(idxTrain);
Xte = X(:,:,idxTest);
yte = y(idxTest);

fprintf('>>> 训练集: %d，测试集: %d\n', sum(idxTrain), sum(idxTest));

% 训练+预测
model = train_stm_cp_svm(Xtr, ytr, cfg);
yhat  = predict_stm_cp_svm(model, Xte);

% 评估
metrics = evaluate_model(yte, yhat, labelNames, true);
disp(metrics);

% 可视化示例时频张量
figure('Name', 'Example Time-Frequency Tensor Slice', 'Color', 'w');
imagesc(X(:,:,1));
axis tight; xlabel('Time bins'); ylabel('Freq bins');
colormap turbo; colorbar;
title(sprintf('Class = %s', string(labelNames(y(1)))));

end

%% ==================== 子函数区（单文件集成） ====================
function T = build_dataset_table(dataDir)
files = dir(fullfile(dataDir, '*.mat'));
if isempty(files)
    error('在目录 %s 下未找到 .mat 文件。', dataDir);
end

names = {files.name}';
fulls = fullfile(dataDir, names);
labels = strings(numel(names),1);

for i = 1:numel(names)
    labels(i) = parse_label_from_filename(names{i});
end

T = table(names, fulls, labels, 'VariableNames', {'name','path','label'});
if any(labels == "Unknown")
    warning('存在无法识别标签的文件，后续将跳过。');
end
end

function lab = parse_label_from_filename(fname)
fn = upper(fname);
if contains(fn, 'NORMAL')
    lab = "Normal";
elseif startsWith(fn, 'B')
    lab = "B";
elseif startsWith(fn, 'IR')
    lab = "IR";
elseif startsWith(fn, 'OR')
    lab = "OR";
else
    lab = "Unknown";
end
end

function [X, y, labelNames] = load_case_signals(caseTable, cfg)
valid = caseTable.label ~= "Unknown";
caseTable = caseTable(valid,:);
if isempty(caseTable)
    error('没有可用样本，请检查文件命名。');
end

labelNames = categories(categorical(caseTable.label));
allTensors = cell(0,1);
allLabels  = strings(0,1);

for i = 1:height(caseTable)
    raw = local_read_signal(caseTable.path{i});
    if numel(raw) < cfg.windowLength
        continue;
    end

    maxStart = numel(raw) - cfg.windowLength + 1;
    if cfg.samplesPerFile <= 1
        starts = max(1, floor(maxStart/2));
    else
        starts = round(linspace(1, maxStart, cfg.samplesPerFile));
    end

    for s = starts
        seg = raw(s:s+cfg.windowLength-1);
        seg = preprocess_wavelet(seg);
        T = build_tfr_tensor(seg, cfg.freqBins, cfg.timeBins);
        allTensors{end+1,1} = T; %#ok<AGROW>
        allLabels(end+1,1) = caseTable.label(i); %#ok<AGROW>
    end
end

n = numel(allTensors);
if n == 0
    error('未提取到样本，请检查 windowLength 与信号长度。');
end

X = zeros(cfg.freqBins, cfg.timeBins, n, 'single');
for i = 1:n
    X(:,:,i) = single(allTensors{i});
end

y = grp2idx(categorical(allLabels, labelNames));
y = y(:);
end

function x = local_read_signal(matPath)
S = load(matPath);
fn = fieldnames(S);

bestLen = 0;
bestVec = [];
for i = 1:numel(fn)
    v = S.(fn{i});
    if isnumeric(v)
        v = v(:);
        if numel(v) > bestLen
            bestLen = numel(v);
            bestVec = v;
        end
    end
end

if isempty(bestVec)
    error('文件 %s 未找到数值向量信号。', matPath);
end
x = double(bestVec(:));
end

function y = preprocess_wavelet(x)
x = double(x(:));
if exist('wdenoise', 'file') == 2
    y = wdenoise(x, 4, 'DenoisingMethod', 'Bayes', 'ThresholdRule', 'Soft');
else
    y = smoothdata(x, 'movmean', 9);
end

mu = mean(y);
sd = std(y);
if sd < eps, sd = 1; end
y = (y - mu) / sd;
end

function T = build_tfr_tensor(x, freqBins, timeBins)
x = double(x(:));
if exist('cwt', 'file') == 2
    cfs = cwt(x, 'amor');
    M = abs(cfs);
else
    win = hamming(256, 'periodic');
    [s,~,~] = spectrogram(x, win, 192, 256, 1);
    M = abs(s);
end

M = log1p(M);
T = imresize(M, [freqBins, timeBins], 'bilinear');

mn = min(T(:));
mx = max(T(:));
if mx > mn
    T = (T - mn) ./ (mx - mn);
else
    T = zeros(size(T));
end
end

function [Z, U, V] = tensor_pca_project(X, rankF, rankT)
[F, T, N] = size(X);
Cf = zeros(F, F);
Ct = zeros(T, T);

for i = 1:N
    Xi = double(X(:,:,i));
    Cf = Cf + Xi * Xi';
    Ct = Ct + Xi' * Xi;
end
Cf = Cf / N;
Ct = Ct / N;

[Uf, Sf] = eig((Cf + Cf')/2);
[Ut, St] = eig((Ct + Ct')/2);
[~, idxF] = sort(diag(Sf), 'descend');
[~, idxT] = sort(diag(St), 'descend');

rankF = min(rankF, F);
rankT = min(rankT, T);
U = Uf(:, idxF(1:rankF));
V = Ut(:, idxT(1:rankT));

Z = zeros(rankF, rankT, N);
for i = 1:N
    Xi = double(X(:,:,i));
    Z(:,:,i) = U' * Xi * V;
end
end

function model = train_stm_cp_svm(Xtr, ytr, cfg)
[Ztr, U, V] = tensor_pca_project(Xtr, cfg.rankF, cfg.rankT);

N = size(Ztr, 3);
D = size(Ztr,1) * size(Ztr,2);
Ftr = zeros(N, D);
for i = 1:N
    Ftr(i,:) = reshape(Ztr(:,:,i), 1, []);
end

mu = mean(Ftr, 1);
sd = std(Ftr, [], 1);
sd(sd < 1e-12) = 1;
Ftrn = (Ftr - mu) ./ sd;

tpl = templateSVM('KernelFunction', 'linear', 'Standardize', false, 'BoxConstraint', 1.0);
clf = fitcecoc(Ftrn, ytr, 'Learners', tpl, 'Coding', 'onevsall');

model = struct('U', U, 'V', V, 'mu', mu, 'sd', sd, 'clf', clf);
end

function yhat = predict_stm_cp_svm(model, Xte)
N = size(Xte,3);
D = size(model.U,2) * size(model.V,2);
Fte = zeros(N, D);

for i = 1:N
    Xi = double(Xte(:,:,i));
    Zi = model.U' * Xi * model.V;
    Fte(i,:) = reshape(Zi, 1, []);
end

Ften = (Fte - model.mu) ./ model.sd;
yhat = predict(model.clf, Ften);
end

function metrics = evaluate_model(ytrue, ypred, labelNames, drawFig)
if nargin < 4, drawFig = false; end

C = confusionmat(ytrue, ypred);
acc = sum(diag(C)) / sum(C(:));

K = size(C,1);
F1 = zeros(K,1);
for k = 1:K
    tp = C(k,k);
    fp = sum(C(:,k)) - tp;
    fn = sum(C(k,:)) - tp;
    p = tp / max(tp + fp, eps);
    r = tp / max(tp + fn, eps);
    F1(k) = 2*p*r / max(p+r, eps);
end

metrics = struct();
metrics.Accuracy = acc;
metrics.MacroF1 = mean(F1);
metrics.ConfusionMatrix = C;
metrics.PerClassF1 = table(string(labelNames(:)), F1, 'VariableNames', {'Class','F1'});

if drawFig
    figure('Name', 'Confusion Matrix', 'Color', 'w');
    cm = confusionchart(C, labelNames);
    cm.Title = sprintf('Accuracy = %.2f%%, Macro-F1 = %.3f', 100*acc, mean(F1));
    cm.RowSummary = 'row-normalized';
    cm.ColumnSummary = 'column-normalized';
end
end
