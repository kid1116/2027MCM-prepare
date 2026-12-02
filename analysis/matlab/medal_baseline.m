%% Read the cleaned delegation-by-edition table
scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(fileparts(scriptFolder));
inputFile = fullfile(projectFolder, 'output', 'data_analysis', 'delegation_edition_1992_2024.csv');
panel = readtable(inputFile, 'TextType', 'string');
assert(height(unique(panel(:, {'Year', 'NOC'}))) == height(panel), 'Duplicate Year/NOC key.');
assert(all(panel.Gold + panel.Silver + panel.Bronze == panel.Total), 'Inconsistent medal count.');

%% Predict Paris using only the previous edition
paris = panel(panel.Year == 2024, :);
tokyo = panel(panel.Year == 2020, :);
[appearedInTokyo, tokyoRow] = ismember(paris.NOC, tokyo.NOC);
parisExample = table(paris.NOC, paris.Gold, paris.Total, ...
    zeros(height(paris), 1), zeros(height(paris), 1), ...
    'VariableNames', {'NOC', 'ActualGold', 'ActualTotal', 'PredictedGold', 'PredictedTotal'});
parisExample.PredictedGold(appearedInTokyo) = tokyo.Gold(tokyoRow(appearedInTokyo));
parisExample.PredictedTotal(appearedInTokyo) = tokyo.Total(tokyoRow(appearedInTokyo));
disp('Example: Paris predictions using Tokyo counts');
disp(parisExample(ismember(parisExample.NOC, ["BAN", "CHN", "FRA", "USA"]), :));

%% Compare a one-edition baseline with fixed three- and five-edition windows
targetYears = [2016, 2020, 2024];
windowLengths = [1, 3, 5];
decay = 0.65;
scores = table('Size', [numel(targetYears) * numel(windowLengths), 6], ...
    'VariableTypes', repmat({'double'}, 1, 6), ...
    'VariableNames', {'Year', 'Window', 'Delegations', 'GoldMAE', 'TotalMAE', 'TotalMAE10Plus'});

row = 0;
for targetYear = targetYears
    actual = panel(panel.Year == targetYear, :);
    for window = windowLengths
        row = row + 1;
        predicted = predictMedals(panel, actual.NOC, targetYear, window, decay);
        goldError = abs(predicted(:, 1) - actual.Gold);
        totalError = abs(predicted(:, 2) - actual.Total);
        tenPlus = actual.Total >= 10;
        scores{row, :} = [targetYear, window, height(actual), mean(goldError), ...
            mean(totalError), mean(totalError(tenPlus))];
    end
end
disp('Backtest by target edition and historical window');
disp(scores);
averageScores = groupsummary(scores, 'Window', 'mean', {'GoldMAE', 'TotalMAE', 'TotalMAE10Plus'});
disp('Mean errors across the three target editions');
disp(averageScores);

%% Apply the one-edition benchmark to the last observed roster for 2028
benchmark2028 = table(paris.NOC, paris.Gold, paris.Total, ...
    'VariableNames', {'NOC', 'Gold2028', 'Total2028'});
benchmark2028 = sortrows(benchmark2028, {'Gold2028', 'Total2028', 'NOC'}, ...
    {'descend', 'descend', 'ascend'});
disp('2028 persistence benchmark, first ten rows');
disp(head(benchmark2028, 10));

outputFolder = fullfile(projectFolder, 'output', 'matlab');
if ~isfolder(outputFolder)
    mkdir(outputFolder);
end
writetable(scores, fullfile(outputFolder, 'backtest_history_windows.csv'));
writetable(benchmark2028, fullfile(outputFolder, 'medal_benchmark_2028.csv'));

function predicted = predictMedals(panel, nocs, targetYear, window, decay)
    weightedMedals = zeros(numel(nocs), 2);
    sumWeights = zeros(numel(nocs), 1);
    for lag = 1:window
        past = panel(panel.Year == targetYear - 4 * lag, :);
        [present, match] = ismember(nocs, past.NOC);
        weight = decay ^ (lag - 1);
        weightedMedals(present, :) = weightedMedals(present, :) + ...
            weight .* [past.Gold(match(present)), past.Total(match(present))];
        sumWeights(present) = sumWeights(present) + weight;
    end
    predicted = weightedMedals ./ max(sumWeights, realmin);
end
