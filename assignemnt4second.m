%% Load the data
load("data_assignment_5.mat");

%% Feature counts to test
feature_counts = [25, 50, 75, 100];

% Preallocate result matrix
meanR_feat = zeros(length(feature_counts), size(eeg_train, 3));

%% Loop over each DNN feature count
for i = 1:length(feature_counts)

    F = feature_counts(i);
    fprintf("\nTraining with %d DNN features...\n", F);

    % -------------------------------------------------------------
    % SUBSET DNN FEATURES
    % -------------------------------------------------------------
    dnn_sub_train = dnn_train(:, 1:F);
    dnn_sub_test  = dnn_test(:, 1:F);

    % -------------------------------------------------------------
    % TRAIN ENCODING MODELS
    % -------------------------------------------------------------
    [numTrials, numChannels, numTime] = size(eeg_train);
    numFeatures = F;

    W = zeros(numFeatures, numChannels, numTime);
    b = zeros(numChannels, numTime);

    totalModels = numChannels * numTime;
    modelCount = 0;

    for ch = 1:numChannels
        for t = 1:numTime

            y = eeg_train(:, ch, t);

            mdl = fitlm(dnn_sub_train, y);

            W(:, ch, t) = mdl.Coefficients.Estimate(2:end);
            b(ch, t)    = mdl.Coefficients.Estimate(1);

            modelCount = modelCount + 1;
            fprintf("\rTraining models: %d / %d", modelCount, totalModels);
        end
    end

    % -------------------------------------------------------------
    % PREDICT TEST EEG
    % -------------------------------------------------------------
    numTest = size(dnn_sub_test, 1);
    eeg_test_pred = zeros(numTest, numChannels, numTime);

    for ch = 1:numChannels
        for t = 1:numTime
            eeg_test_pred(:, ch, t) = dnn_sub_test * W(:, ch, t) + b(ch, t);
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
    meanR_feat(i, :) = mean(R, 1);

end

%% -------------------------------------------------------------
%  PLOT RESULTS
% -------------------------------------------------------------
figure; hold on;

colors = lines(length(feature_counts));

for i = 1:length(feature_counts)
    plot(times, meanR_feat(i, :), 'LineWidth', 2, 'Color', colors(i,:));
end

xlabel("Time (s)");
ylabel("Mean Pearson Correlation");
title("Effect of Number of DNN Features on Encoding Accuracy");
legend("25 features", "50 features", "75 features", "100 features");
grid on;
set(gca, "FontSize", 16);