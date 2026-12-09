%% V0 和 V1 上届成绩基准与近三届加权
% 运行前，将清洗后的代表团数据读入工作区变量 T。
% T 包含 Year、NOC、Gold、Total、Host 和 Programme_events。

targetYears = [2004:4:2024].';
weights = [1, 0.65, 0.65^2];
mae = zeros(numel(targetYears), 4);
hostNOC = strings(numel(targetYears), 1);
hostValues = zeros(numel(targetYears), 6);

for i = 1:numel(targetYears)
    targetYear = targetYears(i);
    previousYears = targetYear - 4 * (1:3);
    actual = T(T.Year == targetYear, :);

    predV0 = zeros(height(actual), 2);
    weightedMedals = zeros(height(actual), 2);
    usedWeight = zeros(height(actual), 1);

    % 按代表团代码对齐往届成绩。只将实际参赛的届次计入权重。
    for k = 1:numel(previousYears)
        past = T(T.Year == previousYears(k), :);
        [present, row] = ismember(actual.NOC, past.NOC);
        counts = past{row(present), {'Gold', 'Total'}};

        if k == 1
            predV0(present, :) = counts;
        end

        weightedMedals(present, :) = weightedMedals(present, :) + weights(k) * counts;
        usedWeight(present) = usedWeight(present) + weights(k);
    end

    predV1 = zeros(height(actual), 2);
    hasHistory = usedWeight > 0;
    predV1(hasHistory, :) = weightedMedals(hasHistory, :) ./ usedWeight(hasHistory);

    observed = actual{:, {'Gold', 'Total'}};
    isHost = ismember(lower(string(actual.Host)), ["true", "1"]);

    % 依次记录实际、V0 和 V1 的金牌数与总奖牌数。
    hostNOC(i) = actual.NOC(isHost);
    hostValues(i, :) = [observed(isHost, :), ...
        predV0(isHost, :), predV1(isHost, :)];
    mae(i, :) = [mean(abs(predV0 - observed), 1), ...
        mean(abs(predV1 - observed), 1)];
end

%% 东道主的总奖牌预测误差
hostCheck = table(targetYears, hostNOC, ...
    hostValues(:, 2), hostValues(:, 4), hostValues(:, 6), ...
    'VariableNames', {'Year', 'Host', 'ActualTotal', 'PredV0', 'PredV1'});

% 有符号误差为实际值减预测值，正值表示低估。
hostCheck.ErrorV0 = hostCheck.ActualTotal - hostCheck.PredV0;
hostCheck.ErrorV1 = hostCheck.ActualTotal - hostCheck.PredV1;
disp(hostCheck)

%% V2 基于历届回测的主场修正
% 仅用目标届次之前的主办案例估计系数。有历史案例时取比值的中位数。
hostCheck.HostFactor = ones(height(hostCheck), 1);

for i = 1:height(hostCheck)
    year = hostCheck.Year(i);
    earlier = hostCheck.Year < year & hostCheck.PredV1 > 0;

    if any(earlier)
        ratios = hostCheck.ActualTotal(earlier) ./ hostCheck.PredV1(earlier);
        hostCheck.HostFactor(i) = median(ratios);
    end
end

hostCheck.PredV2 = hostCheck.PredV1 .* hostCheck.HostFactor;
hostCheck.ErrorV2 = hostCheck.ActualTotal - hostCheck.PredV2;

disp(hostCheck(hostCheck.Year >= 2016, ...
    {'Year', 'Host', 'ActualTotal', 'PredV1', 'HostFactor', 'PredV2', 'ErrorV2'}))

%% V0 和 V1 回测误差汇总
comparison = array2table([targetYears, mae], 'VariableNames', ...
    {'Year', 'GoldV0', 'TotalV0', 'GoldV1', 'TotalV1'});
disp(comparison)

mean(mae, 1)

%% V3 按全场总奖牌池分配
poolYears = [2016; 2020; 2024];
poolResults = zeros(numel(poolYears), 5);

for i = 1:numel(poolYears)
    year = poolYears(i);
    previousYears = year - 4 * (1:3);

    history = T(ismember(T.Year, previousYears), :);
    nocs = unique(history.NOC);

    weightedTotal = zeros(numel(nocs), 1);
    usedWeight = zeros(numel(nocs), 1);
    events = zeros(3, 1);

    % 小项数在同一届的每行重复，每届只取一次。
    for k = 1:numel(previousYears)
        past = history(history.Year == previousYears(k), :);
        [present, row] = ismember(nocs, past.NOC);

        weightedTotal(present) = weightedTotal(present) + ...
            weights(k) * past.Total(row(present));
        usedWeight(present) = usedWeight(present) + weights(k);
        events(k) = past.Programme_events(1);
    end

    % V2 在近三届加权的基础上修正东道主预测。
    predV2 = weightedTotal ./ usedWeight;
    hostRow = hostCheck.Year == year;
    isHost = nocs == hostCheck.Host(hostRow);
    predV2(isHost) = predV2(isHost) * hostCheck.HostFactor(hostRow);

    % 用上届小项数和近三届的每小项奖牌数估计奖牌池，再按份额分配。
    medalsPerEvent = sum(history.Total) / sum(events);
    medalPool = round(events(1) * medalsPerEvent);
    predV3 = medalPool * predV2 / sum(predV2);

    % 两版均在目标届次的实际参赛代表团上计算误差。
    actual = T(T.Year == year, :);
    [found, row] = ismember(actual.NOC, nocs);
    scored = zeros(height(actual), 2);
    scored(found, :) = [predV2(row(found)), predV3(row(found))];
    errors = mean(abs(scored - actual.Total), 1);

    poolResults(i, :) = [sum(predV2), medalPool, sum(predV3), errors];
end

%% V2 和 V3 总奖牌回测对比
poolCheck = array2table([poolYears, poolResults], 'VariableNames', ...
    {'Year', 'SumV2', 'MedalPool', 'SumV3', 'MAE_V2', 'MAE_V3'});
disp(poolCheck)
