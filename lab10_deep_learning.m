%% Лабораторна робота №10. Глибинне навчання: розпізнавання емоцій на обличчях
% Порівняння донавченої мережі GoogLeNet (transfer learning) і власної згорткової мережі.
% Класи: Smile (усмішка), Distress (стрес/засмученість), Surprise (здивування).

clear; clc; close all;
set(0, 'DefaultFigureVisible', 'off');
rng(19);

baseDir = fileparts(mfilename('fullpath'));
if isempty(baseDir), baseDir = pwd; end
figDir = fullfile(baseDir, 'figures');
if ~exist(figDir, 'dir'), mkdir(figDir); end
outFile = fullfile(baseDir, 'output.txt');
if exist(outFile, 'file'), delete(outFile); end
diary(outFile);

%% 1. Завантаження зображень
My_Pict = fullfile(baseDir, 'My_Pict');
imds = imageDatastore(My_Pict, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% Переведення всіх кольорових зображень у відтінки сірого (колір не має бути ознакою класу)
nConv = 0;
for i = 1:numel(imds.Files)
    I = imread(imds.Files{i});
    if size(I, 3) == 3
        imwrite(rgb2gray(I), imds.Files{i});
        nConv = nConv + 1;
    end
end
fprintf('Перетворено у відтінки сірого: %d з %d зображень\n', nConv, numel(imds.Files));
imds = imageDatastore(My_Pict, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

disp('Кількість зображень у кожному класі:');
disp(countEachLabel(imds));
classNames = categories(imds.Labels);
nClasses = numel(classNames);

% Рисунок 1: по одному зображенню з кожного класу
fig1 = figure('Position', [100 100 900 320]);
for k = 1:nClasses
    idx = find(imds.Labels == classNames{k}, 1);
    subplot(1, nClasses, k);
    imshow(readimage(imds, idx));
    title(classNames{k});
end
sgtitle('Категорії зображень');
exportgraphics(fig1, fullfile(figDir, 'fig1_categories.png'), 'Resolution', 150);

% Рисунок 2: по 8 прикладів з кожного класу
fig2 = figure('Position', [100 100 1200 480]);
tiledlayout(nClasses, 8, 'TileSpacing', 'compact', 'Padding', 'compact');
for k = 1:nClasses
    idxs = find(imds.Labels == classNames{k}, 8);
    for j = 1:8
        nexttile;
        imshow(readimage(imds, idxs(j)));
        if j == 1, title(classNames{k}); end
    end
end
sgtitle('Приклади зображень кожного класу');
exportgraphics(fig2, fullfile(figDir, 'fig2_examples.png'), 'Resolution', 150);

%% 2. Поділ на навчальну та тестову вибірки
[TrainingImages, TestImages] = splitEachLabel(imds, 35, 'randomize');
fprintf('\nНавчальна вибірка: %d зображень, тестова: %d зображень\n', ...
    numel(TrainingImages.Files), numel(TestImages.Files));
disp('Навчальна вибірка:'); disp(countEachLabel(TrainingImages));
disp('Тестова вибірка:');   disp(countEachLabel(TestImages));

%% 3. Попередньо навчена мережа GoogLeNet
net_G = imagePretrainedNetwork('googlenet', 'NumClasses', nClasses);
inSizeG = net_G.Layers(1).InputSize;
fprintf('\nGoogLeNet: кількість шарів = %d, розмір входу = %s\n', ...
    numel(net_G.Layers), mat2str(inSizeG));

augmenter = imageDataAugmenter('RandXReflection', true);
train_G = augmentedImageDatastore(inSizeG(1:2), TrainingImages, ...
    'ColorPreprocessing', 'gray2rgb', 'DataAugmentation', augmenter);
test_G = augmentedImageDatastore(inSizeG(1:2), TestImages, 'ColorPreprocessing', 'gray2rgb');

fig3 = figure('Position', [100 100 900 1000]);
plot(net_G);
title('Граф мережі GoogLeNet');
exportgraphics(fig3, fullfile(figDir, 'fig3_googlenet_graph.png'), 'Resolution', 150);

disp('Останні 4 шари GoogLeNet після заміни класифікатора:');
disp(net_G.Layers(end-3:end));

%% 4. Власна згорткова мережа
layers_my = [
    imageInputLayer([227 227 3])
    convolution2dLayer(5, 20)
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    convolution2dLayer(3, 32, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2, 'Stride', 2)
    convolution2dLayer(3, 64, 'Padding', 'same')
    batchNormalizationLayer
    reluLayer
    globalAveragePooling2dLayer
    dropoutLayer(0.3)
    fullyConnectedLayer(nClasses)
    softmaxLayer];
net_my = dlnetwork(layers_my);
fprintf('\nВласна мережа: кількість шарів = %d\n', numel(net_my.Layers));
disp(net_my.Layers);

fig4 = figure('Position', [100 100 500 800]);
plot(net_my);
title('Граф власної згорткової мережі');
exportgraphics(fig4, fullfile(figDir, 'fig4_my_net_graph.png'), 'Resolution', 150);

train_my = augmentedImageDatastore([227 227], TrainingImages, ...
    'ColorPreprocessing', 'gray2rgb', 'DataAugmentation', augmenter);
test_my = augmentedImageDatastore([227 227], TestImages, 'ColorPreprocessing', 'gray2rgb');

%% 5. Параметри навчання
opts_G = trainingOptions('sgdm', ...
    'InitialLearnRate', 0.001, 'MaxEpochs', 10, 'MiniBatchSize', 5, ...
    'Shuffle', 'every-epoch', 'Metrics', 'accuracy', ...
    'Verbose', true, 'VerboseFrequency', 10, 'Plots', 'none');
opts_my = trainingOptions('sgdm', ...
    'InitialLearnRate', 0.01, 'MaxEpochs', 30, 'MiniBatchSize', 5, ...
    'Shuffle', 'every-epoch', 'Metrics', 'accuracy', ...
    'Verbose', true, 'VerboseFrequency', 50, 'Plots', 'none');

%% 6. Навчання мереж
disp(' '); disp('=== Навчання GoogLeNet (transfer learning) ===');
tic;
[Net_G, info_G] = trainnet(train_G, net_G, 'crossentropy', opts_G);
time_G = toc;
fprintf('Час навчання GoogLeNet: %.1f с\n', time_G);

disp(' '); disp('=== Навчання власної мережі ===');
tic;
[Net_my, info_my] = trainnet(train_my, net_my, 'crossentropy', opts_my);
time_my = toc;
fprintf('Час навчання власної мережі: %.1f с\n', time_my);

plotHistory(info_G.TrainingHistory, 'Навчання GoogLeNet', fullfile(figDir, 'fig5_training_googlenet.png'));
plotHistory(info_my.TrainingHistory, 'Навчання власної мережі', fullfile(figDir, 'fig6_training_my.png'));
writetable(info_G.TrainingHistory, fullfile(baseDir, 'training_googlenet.csv'));
writetable(info_my.TrainingHistory, fullfile(baseDir, 'training_my.csv'));

%% 7. Тестування
trueLabels = TestImages.Labels;
pred_G  = scores2label(minibatchpredict(Net_G, test_G), classNames);
pred_my = scores2label(minibatchpredict(Net_my, test_my), classNames);
pred_G = pred_G(:); pred_my = pred_my(:);
accuracy_G  = mean(pred_G == trueLabels);
accuracy_my = mean(pred_my == trueLabels);
fprintf('\nТочність GoogLeNet на тестовій вибірці: %.2f%%\n', 100*accuracy_G);
fprintf('Точність власної мережі на тестовій вибірці: %.2f%%\n', 100*accuracy_my);

results = table([accuracy_G; accuracy_my], [time_G; time_my], ...
    [numel(Net_G.Layers); numel(Net_my.Layers)], ...
    'VariableNames', {'Accuracy', 'TrainTime_s', 'Layers'}, ...
    'RowNames', {'GoogLeNet', 'MyCNN'});
disp(results);
writetable(results, fullfile(baseDir, 'results.csv'), 'WriteRowNames', true);

% Рисунок 7: матриці помилок
fig7 = figure('Position', [100 100 1100 450]);
subplot(1, 2, 1);
confusionchart(trueLabels, pred_G, 'Title', sprintf('GoogLeNet, точність %.1f%%', 100*accuracy_G));
subplot(1, 2, 2);
confusionchart(trueLabels, pred_my, 'Title', sprintf('Власна CNN, точність %.1f%%', 100*accuracy_my));
exportgraphics(fig7, fullfile(figDir, 'fig7_confusion.png'), 'Resolution', 150);

% Рисунок 8: 12 випадкових тестових зображень з прогнозом GoogLeNet
fig8 = figure('Position', [100 100 1100 800]);
sel = randperm(numel(TestImages.Files), 12);
for j = 1:12
    subplot(3, 4, j);
    imshow(readimage(TestImages, sel(j)));
    ok = pred_G(sel(j)) == trueLabels(sel(j));
    if ok, c = [0 0.6 0]; else, c = [0.85 0 0]; end
    title(sprintf('Прогноз: %s\nІстина: %s', string(pred_G(sel(j))), string(trueLabels(sel(j)))), ...
        'Color', c, 'FontSize', 9);
end
sgtitle('Прогнози GoogLeNet на тестових зображеннях');
exportgraphics(fig8, fullfile(figDir, 'fig8_predictions.png'), 'Resolution', 150);

diary off;

%% Допоміжна функція: графіки точності та втрат
function plotHistory(h, ttl, fname)
    f = figure('Position', [100 100 900 600]);
    subplot(2, 1, 1);
    % назва стовпця точності залежить від версії MATLAB
    vn = h.Properties.VariableNames;
    accVar = vn{find(contains(vn, 'ccuracy', 'IgnoreCase', true), 1)};
    plot(h.Iteration, h.(accVar), 'b-');
    grid on; xlabel('Ітерація'); ylabel('Точність, %');
    title([ttl ': точність']);
    subplot(2, 1, 2);
    lossVar = vn{find(contains(vn, 'Loss', 'IgnoreCase', true), 1)};
    plot(h.Iteration, h.(lossVar), 'r-');
    grid on; xlabel('Ітерація'); ylabel('Втрати');
    title([ttl ': функція втрат']);
    exportgraphics(f, fname, 'Resolution', 150);
end
