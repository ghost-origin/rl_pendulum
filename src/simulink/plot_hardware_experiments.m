%% plot_hardware_experiments.m
% Standalone MATLAB plotting & quantitative analysis script for all three
% real-hardware pendulum runs:
%   1. LQR-ResSAC              (data/LQR-ResSAC/ControlLog_LQR_ResSAC.mat)
%   2. Legacy Pure SAC (v1)    (data/SAC/ControlLog_PureSAC.mat)
%   3. Pure SAC Sim2Real v2    (data/SAC_Sim2Real_v2/ControlLog_PureSAC_Sim2Real_v2.mat)
%
% Note: Because Start.mexw64 triggers Control_Loop_10ms on a 10 ms hardware
% multimedia timer, real physical time is t = (0 : size(M,2)-1) * 0.01 s.

function plot_hardware_experiments()
    thisDir   = fileparts(mfilename('fullpath'));
    repoDir   = fileparts(fileparts(thisDir));
    dataDir   = fullfile(repoDir, 'data');
    assetsDir = fullfile(repoDir, 'assets');
    v2Assets  = fullfile(assetsDir, 'sac_sim2real_v2');
    if ~isfolder(v2Assets), mkdir(v2Assets); end

    set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
    set(0, 'DefaultTextFontName', 'Microsoft YaHei');

    % 1. Load all three real-hardware logs
    v2  = load_hw_log(fullfile(dataDir, 'SAC_Sim2Real_v2', 'ControlLog_PureSAC_Sim2Real_v2.mat'));
    v1  = load_hw_log(fullfile(dataDir, 'SAC',             'ControlLog_PureSAC.mat'));
    lqr = load_hw_log(fullfile(dataDir, 'LQR-ResSAC',      'ControlLog_LQR_ResSAC.mat'));

    % Print verified real-hardware summary table & export CSV
    allRuns = {v1, v2, lqr};
    names   = {'PureSAC_v1_Legacy', 'PureSAC_Sim2Real_v2', 'LQR_ResSAC'};
    rows = {};
    fprintf('\n=== Real-Hardware Quantitative Summary (dt = 0.01 s) ===\n');
    fprintf('%-20s | %7s | %8s | %8s | %7s | %7s | %7s | %7s | %8s | %8s\n', ...
        'Controller', 'Dur(s)', 'th_rms', 'th_max', 'x_mean', 'x_std', 'x_max', 'u_std', 'u_max', 'L_take');
    for i = 1:3
        r = allRuns{i};
        fprintf('%-20s | %6.2fs | %6.4fr | %6.4fr | %5.1fmm | %5.1fmm | %5.1fmm | %7.3f | %6.2f | %6.2fmm\n', ...
            names{i}, r.dur, r.th_rms, r.th_max, r.x_mean_mm, r.x_std_mm, r.x_max_mm, r.u_std, r.u_max, r.L_take_mm);
        rows(end+1, :) = {names{i}, r.dur, r.th_rms, rad2deg(r.th_rms), r.th_max, rad2deg(r.th_max), ...
            r.x_mean_mm, r.x_std_mm, r.x_max_mm, r.u_std, r.u_max, r.L_take_mm, r.L_ss_mm}; %#ok<AGROW>
    end
    if lqr.has_decomp
        fprintf('LQR-ResSAC decomposition (steady): u_base_rms=%.3f (max=%.2f), u_res_rms=%.3f (max=%.2f), res_share=%.1f%%\n', ...
            lqr.ub_rms, lqr.ub_max, lqr.ur_rms, lqr.ur_max, 100*lqr.ur_rms/(lqr.ub_rms + lqr.ur_rms));
    end
    T = cell2table(rows, 'VariableNames', {'controller','dur_s','th_rms_rad','th_rms_deg','th_max_rad','th_max_deg', ...
        'x_mean_mm','x_std_mm','x_max_mm','u_std','u_max','L_take_mm','L_ss_mm'});
    writetable(T, fullfile(dataDir, 'hardware_metrics_summary.csv'));

    % 2. Figure 1: Pure SAC Sim2Real v2 full real-hardware balance curve
    plot_single_sac_v2(v2, fullfile(v2Assets, 'real_hardware_pure_sac_v2.png'));

    % 3. Figure 2: Legacy Pure SAC (v1) vs Pure SAC Sim2Real v2 real-hardware comparison
    plot_v1_vs_v2(v1, v2, fullfile(v2Assets, 'real_hardware_sac_v1_vs_v2.png'));

    % 4. Figure 3: LQR-ResSAC full real-hardware balance & decomposition curve
    plot_single_lqr_ressac(lqr, fullfile(assetsDir, 'real_hardware_lqr_ressac.png'));

    % 5. Figure 4: Real-hardware head-to-head LQR-ResSAC vs Pure SAC Sim2Real v2
    plot_lqr_vs_v2(lqr, v2, fullfile(assetsDir, 'real_hardware_lqr_ressac_vs_pure_sac_v2.png'));

    fprintf('=== All 4 MATLAB hardware figures exported successfully! ===\n');
end

function r = load_hw_log(matPath)
    S = load(matPath);
    fn = fieldnames(S);
    M = S.(fn{1});
    N = size(M, 2);
    r.t     = (0:N-1) * 0.01;
    r.x     = M(2, :);
    r.xd    = M(3, :);
    r.theta = M(4, :);
    r.thd   = M(5, :);
    r.u     = M(6, :);
    r.L_hat = M(7, :);
    r.has_decomp = (size(M, 1) >= 9);
    if r.has_decomp
        r.u_base = M(8, :);
        r.u_res  = M(9, :);
    end

    % Locate longest active balance segment (|theta| <= 0.25 and |u| > 0)
    act = (abs(r.theta) <= 0.25) & (abs(r.u) > 1e-6);
    d = diff([0, act, 0]);
    st = find(d == 1);
    ed = find(d == -1) - 1;
    [~, idxMax] = max(ed - st + 1);
    r.i0 = st(idxMax);
    r.i1 = ed(idxMax);
    r.seg = r.i0:r.i1;
    r.dur = numel(r.seg) * 0.01;
    r.t0  = r.t(r.i0);

    % Steady-state window (skip first 1.0 s if long run, else skip first 1/3)
    skip = min(100, floor(numel(r.seg) / 3));
    r.ss = (r.i0 + skip):r.i1;

    r.th_rms    = sqrt(mean(r.theta(r.ss).^2));
    r.th_max    = max(abs(r.theta(r.ss)));
    r.x_mean_mm = mean(r.x(r.ss)) * 1000.0;
    r.x_std_mm  = std(r.x(r.ss)) * 1000.0;
    r.x_max_mm  = max(abs(r.x(r.ss))) * 1000.0;
    r.u_std     = std(r.u(r.ss));
    r.u_max     = max(abs(r.u(r.seg)));
    r.L_take_mm = r.L_hat(r.i0) * 1000.0;
    r.L_ss_mm   = median(r.L_hat(r.ss)) * 1000.0;
    if r.has_decomp
        r.ub_rms = sqrt(mean(r.u_base(r.ss).^2));
        r.ub_max = max(abs(r.u_base(r.seg)));
        r.ur_rms = sqrt(mean(r.u_res(r.ss).^2));
        r.ur_max = max(abs(r.u_res(r.seg)));
    end
end

function plot_single_sac_v2(v2, outPath)
    fig = figure('Visible', 'off', 'Color', 'w', 'Position', [80, 60, 1080, 780]);
    t_win = max(1, v2.i0 - 150):v2.i1;
    tr = v2.t(t_win) - v2.t0;

    tl = tiledlayout(4, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl, sprintf('Pure SAC Sim2Real v2 实机闭环稳摆测试 (持续 %.2f s, u_{std}=%.3f m/s^2)', v2.dur, v2.u_std), ...
        'FontSize', 13, 'FontWeight', 'bold');

    ax1 = nexttile; hold on; grid on;
    xregion(min(tr), 0, 'FaceColor', [0.92 0.92 0.92], 'FaceAlpha', 0.65, 'EdgeColor', 'none');
    plot(tr, rad2deg(v2.theta(t_win)), 'Color', [0.05 0.45 0.78], 'LineWidth', 1.4);
    yline(0, 'k:', 'LineWidth', 0.9, 'HandleVisibility', 'off');
    yline(rad2deg(0.25), 'r--', 'LineWidth', 0.9, 'HandleVisibility', 'off');
    yline(-rad2deg(0.25), 'r--', 'LineWidth', 0.9, 'HandleVisibility', 'off');
    ylabel('摆角 \theta (deg)');
    ylim([-18, 18]);
    legend({'手扶保护区 |\theta|>0.25', sprintf('实测摆角 (稳态 RMS %.2f^\\circ)', rad2deg(v2.th_rms))}, 'Location', 'northeast');

    ax2 = nexttile; hold on; grid on;
    xregion(min(tr), 0, 'FaceColor', [0.92 0.92 0.92], 'FaceAlpha', 0.65, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(tr, v2.x(t_win)*1000, 'Color', [0.10 0.60 0.32], 'LineWidth', 1.4);
    yline(0, 'k:', 'LineWidth', 0.9, 'HandleVisibility', 'off');
    ylabel('小车位移 x (mm)');
    legend({sprintf('x = %.1f \\pm %.1f mm (峰值 %.1f mm)', v2.x_mean_mm, v2.x_std_mm, v2.x_max_mm)}, 'Location', 'northeast');

    ax3 = nexttile; hold on; grid on;
    xregion(min(tr), 0, 'FaceColor', [0.92 0.92 0.92], 'FaceAlpha', 0.65, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(tr, v2.u(t_win), 'Color', [0.85 0.33 0.10], 'LineWidth', 1.2);
    yline(0, 'k:', 'LineWidth', 0.9, 'HandleVisibility', 'off');
    ylabel('控制加速度 u (m/s^2)');
    ylim([-10, 10]);
    legend({sprintf('8-D 纯 SAC 输出 (峰值 %.2f, 稳态 \\sigma_u=%.3f m/s^2)', v2.u_max, v2.u_std)}, 'Location', 'northeast');

    ax4 = nexttile; hold on; grid on;
    xregion(min(tr), 0, 'FaceColor', [0.92 0.92 0.92], 'FaceAlpha', 0.65, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(tr, v2.L_hat(t_win)*1000, 'Color', [0.49 0.18 0.56], 'LineWidth', 1.4);
    yline(75.0, 'k--', 'LineWidth', 0.9);
    ylabel('辨识杆长 L_{hat} (mm)');
    xlabel('接管后相对时间 t - t_0 (s)');
    legend({sprintf('IBP-RLS 接管初值 %.2f mm (无手扶污染)', v2.L_take_mm), '先验中值 75.0 mm'}, 'Location', 'southeast');

    linkaxes([ax1, ax2, ax3, ax4], 'x');
    xlim([min(tr), max(tr)]);
    exportgraphics(fig, outPath, 'Resolution', 220);
    close(fig);
end

function plot_v1_vs_v2(v1, v2, outPath)
    fig = figure('Visible', 'off', 'Color', 'w', 'Position', [80, 60, 1120, 740]);
    tl = tiledlayout(3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl, sprintf('实物对比: 旧版纯 SAC (%.2f s 极限环失稳) vs Pure SAC Sim2Real v2 (%.2f s 持续平滑稳摆)', v1.dur, v2.dur), ...
        'FontSize', 12.5, 'FontWeight', 'bold');

    % Left column: Legacy Pure SAC v1 around takeover (-0.5 s to +1.2 s)
    w1 = max(1, v1.i0 - 50):min(numel(v1.t), v1.i1 + 50);
    t1 = v1.t(w1) - v1.t0;
    % Right column: Pure SAC Sim2Real v2 (-0.5 s to +min(12.0, v2.dur) s)
    w2 = max(1, v2.i0 - 50):min(v2.i1, v2.i0 + 1200);
    t2 = v2.t(w2) - v2.t0;

    nexttile(1); hold on; grid on;
    plot(t1, rad2deg(v1.theta(w1)), 'Color', [0.82 0.15 0.15], 'LineWidth', 1.4);
    yline(rad2deg(0.25), 'k--', 'HandleVisibility', 'off'); yline(-rad2deg(0.25), 'k--', 'HandleVisibility', 'off');
    title(sprintf('旧版纯 SAC 实测 (稳摆 %.2f s 触发保护)', v1.dur));
    ylabel('摆角 \theta (deg)'); ylim([-22, 22]); xlim([min(t1), max(t1)]);

    nexttile(2); hold on; grid on;
    plot(t2, rad2deg(v2.theta(w2)), 'Color', [0.05 0.45 0.78], 'LineWidth', 1.4);
    yline(rad2deg(0.25), 'k--', 'HandleVisibility', 'off'); yline(-rad2deg(0.25), 'k--', 'HandleVisibility', 'off');
    title(sprintf('Pure SAC Sim2Real v2 实测 (持续稳摆 %.2f s)', v2.dur));
    ylabel('摆角 \theta (deg)'); ylim([-22, 22]); xlim([min(t2), max(t2)]);

    nexttile(3); hold on; grid on;
    plot(t1, v1.u(w1), 'Color', [0.82 0.15 0.15], 'LineWidth', 1.3);
    ylabel('控制加速度 u (m/s^2)'); ylim([-16, 16]); xlim([min(t1), max(t1)]);
    legend({sprintf('8 Hz 剧烈抖振 \\sigma_u=%.2f', v1.u_std)}, 'Location', 'northeast');

    nexttile(4); hold on; grid on;
    plot(t2, v2.u(w2), 'Color', [0.85 0.33 0.10], 'LineWidth', 1.3);
    ylabel('控制加速度 u (m/s^2)'); ylim([-16, 16]); xlim([min(t2), max(t2)]);
    legend({sprintf('平滑控制 \\sigma_u=%.3f (降幅 %.1fx)', v2.u_std, v1.u_std / v2.u_std)}, 'Location', 'northeast');

    nexttile(5); hold on; grid on;
    plot(t1, v1.L_hat(w1)*1000, 'Color', [0.49 0.18 0.56], 'LineWidth', 1.4);
    yline(75.0, 'k--', 'HandleVisibility', 'off');
    ylabel('L_{hat} (mm)'); xlabel('接管后相对时间 t - t_0 (s)');
    ylim([40, 210]); xlim([min(t1), max(t1)]);
    legend({sprintf('接管被手扶污染至 %.1f mm', v1.L_take_mm)}, 'Location', 'southeast');

    nexttile(6); hold on; grid on;
    plot(t2, v2.L_hat(w2)*1000, 'Color', [0.49 0.18 0.56], 'LineWidth', 1.4);
    yline(75.0, 'k--', 'HandleVisibility', 'off');
    ylabel('L_{hat} (mm)'); xlabel('接管后相对时间 t - t_0 (s)');
    ylim([40, 210]); xlim([min(t2), max(t2)]);
    legend({sprintf('保护区清零, 接管初值 %.2f mm', v2.L_take_mm)}, 'Location', 'southeast');

    exportgraphics(fig, outPath, 'Resolution', 220);
    close(fig);
end

function plot_single_lqr_ressac(lqr, outPath)
    fig = figure('Visible', 'off', 'Color', 'w', 'Position', [80, 60, 1080, 780]);
    t_win = max(1, lqr.i0 - 150):lqr.i1;
    tr = lqr.t(t_win) - lqr.t0;

    tl = tiledlayout(4, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl, sprintf('LQR-ResSAC 实机闭环稳摆测试 (持续 %.2f s, 摆角 RMS %.2f^\\circ, 位移 %.1f \\pm %.1f mm)', ...
        lqr.dur, rad2deg(lqr.th_rms), lqr.x_mean_mm, lqr.x_std_mm), 'FontSize', 12.5, 'FontWeight', 'bold');

    ax1 = nexttile; hold on; grid on;
    xregion(min(tr), 0, 'FaceColor', [0.92 0.92 0.92], 'FaceAlpha', 0.65, 'EdgeColor', 'none');
    plot(tr, rad2deg(lqr.theta(t_win)), 'Color', [0.05 0.45 0.78], 'LineWidth', 1.3);
    yline(0, 'k:', 'HandleVisibility', 'off'); ylabel('摆角 \theta (deg)'); ylim([-16, 16]);
    legend({'手扶抬杆阶段', sprintf('实测摆角 (稳态 RMS %.2f^\\circ)', rad2deg(lqr.th_rms))}, 'Location', 'northeast');

    ax2 = nexttile; hold on; grid on;
    xregion(min(tr), 0, 'FaceColor', [0.92 0.92 0.92], 'FaceAlpha', 0.65, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(tr, lqr.x(t_win)*1000, 'Color', [0.10 0.60 0.32], 'LineWidth', 1.3);
    yline(0, 'k:', 'HandleVisibility', 'off'); ylabel('小车位移 x (mm)');
    legend({sprintf('x = %.1f \\pm %.1f mm (峰值 %.1f mm)', lqr.x_mean_mm, lqr.x_std_mm, lqr.x_max_mm)}, 'Location', 'northeast');

    ax3 = nexttile; hold on; grid on;
    xregion(min(tr), 0, 'FaceColor', [0.92 0.92 0.92], 'FaceAlpha', 0.65, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(tr, lqr.u(t_win), 'Color', [0.20 0.20 0.20], 'LineWidth', 1.0);
    if lqr.has_decomp
        plot(tr, lqr.u_base(t_win), 'Color', [0.00 0.55 0.85], 'LineWidth', 1.0);
        plot(tr, lqr.u_res(t_win),  'Color', [0.88 0.30 0.12], 'LineWidth', 1.2);
        legend({'总加速度 u', sprintf('LQR 基底 u_{base} (RMS %.2f)', lqr.ub_rms), ...
            sprintf('残差 u_{res} (RMS %.2f)', lqr.ur_rms)}, 'Location', 'northeast', 'NumColumns', 3);
    end
    yline(0, 'k:', 'HandleVisibility', 'off'); ylabel('控制量分解 (m/s^2)'); ylim([-16, 16]);

    ax4 = nexttile; hold on; grid on;
    xregion(min(tr), 0, 'FaceColor', [0.92 0.92 0.92], 'FaceAlpha', 0.65, 'EdgeColor', 'none', 'HandleVisibility', 'off');
    plot(tr, lqr.L_hat(t_win)*1000, 'Color', [0.49 0.18 0.56], 'LineWidth', 1.4);
    yline(lqr.L_ss_mm, 'k--');
    ylabel('辨识杆长 L_{hat} (mm)'); xlabel('接管后相对时间 t - t_0 (s)');
    legend({'在线 IBP-RLS 辨识', sprintf('稳态中位值 %.2f mm', lqr.L_ss_mm)}, 'Location', 'northeast');

    linkaxes([ax1, ax2, ax3, ax4], 'x');
    xlim([min(tr), max(tr)]);
    exportgraphics(fig, outPath, 'Resolution', 220);
    close(fig);
end

function plot_lqr_vs_v2(lqr, v2, outPath)
    fig = figure('Visible', 'off', 'Color', 'w', 'Position', [80, 60, 1080, 740]);
    Tmax = min(lqr.dur, v2.dur);
    n1 = min(numel(lqr.seg), round(Tmax / 0.01));
    n2 = min(numel(v2.seg),  round(Tmax / 0.01));
    t1 = (0:n1-1) * 0.01;
    t2 = (0:n2-1) * 0.01;
    s1 = lqr.i0:(lqr.i0 + n1 - 1);
    s2 = v2.i0:(v2.i0 + n2 - 1);

    tl = tiledlayout(3, 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl, sprintf('实机同台对比 (接管后前 %.1f s): LQR-ResSAC vs Pure SAC Sim2Real v2', Tmax), ...
        'FontSize', 13, 'FontWeight', 'bold');

    ax1 = nexttile; hold on; grid on;
    plot(t1, rad2deg(lqr.theta(s1)), 'Color', [0.05 0.45 0.78], 'LineWidth', 1.2);
    plot(t2, rad2deg(v2.theta(s2)),  'Color', [0.85 0.33 0.10], 'LineWidth', 1.3);
    yline(0, 'k:'); ylabel('摆角 \theta (deg)'); ylim([-8, 8]);
    legend({sprintf('LQR-ResSAC (RMS %.2f^\\circ)', rad2deg(lqr.th_rms)), ...
            sprintf('Pure SAC Sim2Real v2 (RMS %.2f^\\circ)', rad2deg(v2.th_rms))}, 'Location', 'northeast');

    ax2 = nexttile; hold on; grid on;
    plot(t1, lqr.x(s1)*1000, 'Color', [0.05 0.45 0.78], 'LineWidth', 1.2);
    plot(t2, v2.x(s2)*1000,  'Color', [0.85 0.33 0.10], 'LineWidth', 1.3);
    yline(0, 'k:'); ylabel('小车位移 x (mm)');
    legend({sprintf('LQR-ResSAC (%.1f \\pm %.1f mm, 峰值 %.1f mm)', lqr.x_mean_mm, lqr.x_std_mm, lqr.x_max_mm), ...
            sprintf('Pure SAC v2 (%.1f \\pm %.1f mm, 峰值 %.1f mm)', v2.x_mean_mm, v2.x_std_mm, v2.x_max_mm)}, 'Location', 'northeast');

    ax3 = nexttile; hold on; grid on;
    plot(t1, lqr.u(s1), 'Color', [0.05 0.45 0.78], 'LineWidth', 1.0);
    plot(t2, v2.u(s2),  'Color', [0.85 0.33 0.10], 'LineWidth', 1.3);
    yline(0, 'k:', 'HandleVisibility', 'off'); ylabel('控制加速度 u (m/s^2)'); xlabel('接管后时间 (s)'); ylim([-16, 16]);
    legend({sprintf('LQR-ResSAC (\\sigma_u=%.3f, 峰值 %.2f)', lqr.u_std, lqr.u_max), ...
            sprintf('Pure SAC v2 (\\sigma_u=%.3f, 峰值 %.2f, 柔顺 %.1fx)', v2.u_std, v2.u_max, lqr.u_std / v2.u_std)}, 'Location', 'northeast');

    linkaxes([ax1, ax2, ax3], 'x');
    xlim([0, Tmax]);
    exportgraphics(fig, outPath, 'Resolution', 220);
    close(fig);
end
