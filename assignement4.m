%% Load data
load("data_assignment_5.mat");

%% Training sizes to test
train_sizes = [250, 1000, 10000, 16540];

% Preallocate result matrix
% rows = training sizes, columns = time points
meanR_all = zeros(length(train_sizes), size(eeg_train, 3));

%% Loop over each training size
for i = 1:length(train_sizes)

    N = train_sizes(i);   % number of training images to use
    fprintf("\nTraining with %d images...\n", N);

    % -------------------------------------------------------------
    % SUBSAMPLE TRAINING DATA
    % -------------------------------------------------------------
    eeg_sub = eeg_train(1:N, :, :);    % N x channels x time
    dnn_sub = dnn_train(1:N, :);       % N x features

    % -------------------------------------------------------------
    % TRAIN ENCODING MODELS
    % -------------------------------------------------------------
    [numTrials, numChannels, numTime] = size(eeg_sub);
    numFeatures = size(dnn_sub, 2);

    W = zeros(numFeatures, numChannels, numTime);
    b = zeros(numChannels, numTime);

    totalModels = numChannels * numTime;
    modelCount = 0;

    for ch = 1:numChannels
        for t = 1:numTime

            y = eeg_sub(:, ch, t);  % responses for this channel/time

            mdl = fitlm(dnn_sub, y);

            W(:, ch, t) = mdl.Coefficients.Estimate(2:end);
            b(ch, t)    = mdl.Coefficients.Estimate(1);

            modelCount = modelCount + 1;
            fprintf("\rTraining models: %d / %d", modelCount, totalModels);

        end
    end

    % -------------------------------------------------------------
    % PREDICT TEST EEG
    % -------------------------------------------------------------
    numTest = size(dnn_test, 1);
    eeg_test_pred = zeros(numTest, numChannels, numTime);

    for ch = 1:numChannels
        for t = 1:numTime
            eeg_test_pred(:, ch, t) = dnn_test * W(:, ch, t) + b(ch, t);
        end
    end

    % -------------------------------------------------------------
    % COMPUTE PREDICTION ACCURACY (CORRELATION)
    % -------------------------------------------------------------
    R = zeros(numChannels, numTime);

    for ch = 1:numChannels
        for t = 1:numTime
            real_vec = squeeze(eeg_test(:, ch, t));
            pred_vec = squeeze(eeg_test_pred(:, ch, t));
            R(ch, t) = corr(real_vec, pred_vec);
        end
    end

    % Store mean across channels
    meanR_all(i, :) = mean(R, 1);

end

%% -------------------------------------------------------------
%  PLOT RESULTS
% --------------------------------------------------------------
figure; hold on;

colors = lines(length(train_sizes));

for i = 1:length(train_sizes)
    plot(times, meanR_all(i, :), 'LineWidth', 2, 'Color', colors(i,:));
end

xlabel("Time (s)");
ylabel("Mean Pearson Correlation");
title("Effect of Training Set Size on Encoding Accuracy");
legend("250 images", "1000 images", "10000 images", "16540 images");
grid on;
set(gca, "FontSize", 16);