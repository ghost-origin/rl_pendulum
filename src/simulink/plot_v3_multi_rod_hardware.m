%% plot_v3_multi_rod_hardware.m
% Plot representative 2026-12-04 real-hardware runs of Pure SAC Sim2Real v3:
%   - Rod 4 steady (163111):      23.68 s, th_rms = 0.44 deg, u_std = 0.22 m/s^2
%   - Rod 4 disturbance (163338): 26.10 s, recovers from manual pushes
%   - Rod 3 steady (162547):      32.65 s, th_rms = 1.00 deg, L_hat = 89.1 mm
%   - Rod 2 catch->steady (163012): 26.25 s, initial 10.9 Hz adjust then steady
%   - Rod 1 diagnostic (163149):  0.64 s, Leff = 44.9 mm (OOD < 50 mm) + 12.5 Hz

function plot_v3_multi_rod_hardware()
    thisDir  = fileparts(mfilename('fullpath'));
    repoDir  = fileparts(fileparts(thisDir));
    runsDir  = fullfile(repoDir, 'data', 'SAC_Sim2Real_v3', 'runs');
    outImg   = fullfile(repoDir, 'assets', 'sac_sim2real_v3', 'real_hardware_v3_multi_rod.png');

    set(0, 'DefaultAxesFontName', 'Microsoft YaHei');
    set(0, 'DefaultTextFontName', 'Microsoft YaHei');

    r4 = load_seg(fullfile(runsDir, 'ControlLog_PureSAC_Sim2Real_v3_20261204_163111.mat'));
    r3 = load_seg(fullfile(runsDir, 'ControlLog_PureSAC_Sim2Real_v3_20261204_162547.mat'));
    r2 = load_seg(fullfile(runsDir, 'ControlLog_PureSAC_Sim2Real_v3_20261204_163012.mat'));
    r1 = load_seg(fullfile(runsDir, 'ControlLog_PureSAC_Sim2Real_v3_20261204_163149.mat'));

    fig = figure('Visible', 'off', 'Color', 'w', 'Position', [60, 40, 1180, 820]);
    tl = tiledlayout(4, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(tl, 'Pure SAC Sim2Real v3 前海格致实物多杆实测总览 (2026-12-04 换箱后稳定记录)', ...
        'FontSize', 13, 'FontWeight', 'bold');

    % Left column: 3 balanced rods (Rod 4, Rod 3, Rod 2) over first 20 s
    Tshow = 20.0;
    plot_col_balanced(1, r4, r3, r2, Tshow);

    % Right column: Rod 1 diagnostic (0.64 s OOD 44.9 mm + 12.5 Hz) & Rod 4 disturbance recovery (163338)
    r4d = load_seg(fullfile(runsDir, 'ControlLog_PureSAC_Sim2Real_v3_20261204_163338.mat'));
    plot_col_diag(r1, r4d);

    exportgraphics(fig, outImg, 'Resolution', 220);
    close(fig);
    fprintf('Saved v3 multi-rod hardware figure: %s\n', outImg);
end

function plot_col_balanced(~, r4, r3, r2, Tshow)
    cols = {[0.82 0.18 0.18], [0.10 0.60 0.30], [0.08 0.45 0.80]};
    runs = {r4, r3, r2};
    lbls = { ...
        sprintf('4号长杆 (%.1fs, RMS %.2f^\\circ, \\sigma_u=%.2f)', r4.dur, rad2deg(r4.th_rms), r4.su_std), ...
        sprintf('3号长杆 (%.1fs, RMS %.2f^\\circ, \\sigma_u=%.2f)', r3.dur, rad2deg(r3.th_rms), r3.su_std), ...
        sprintf('2号短杆 (%.1fs, RMS %.2f^\\circ, \\sigma_u=%.2f)', r2.dur, rad2deg(r2.th_rms), r2.su_std) ...
    };

    ax1 = nexttile(1); hold on; grid on;
    for k = 1:3
        m = runs{k}.tr <= Tshow;
        plot(runs{k}.tr(m), rad2deg(runs{k}.th(m)), 'Color', cols{k}, 'LineWidth', 1.2, 'DisplayName', lbls{k});
    end
    yline(0, 'k:', 'HandleVisibility', 'off');
    title('2/3/4 号杆连续稳摆对比 (接管后前 20 s)');
    ylabel('摆角 \theta (deg)'); ylim([-12, 12]); xlim([0, Tshow]);
    legend('Location', 'northeast', 'FontSize', 7.5);

    ax2 = nexttile(3); hold on; grid on;
    for k = 1:3
        m = runs{k}.tr <= Tshow;
        plot(runs{k}.tr(m), runs{k}.x(m)*1000, 'Color', cols{k}, 'LineWidth', 1.2);
    end
    yline(0, 'k:', 'HandleVisibility', 'off');
    ylabel('小车位移 x (mm)'); xlim([0, Tshow]);

    ax3 = nexttile(5); hold on; grid on;
    for k = 1:3
        m = runs{k}.tr <= Tshow;
        plot(runs{k}.tr(m), runs{k}.u(m), 'Color', cols{k}, 'LineWidth', 1.0);
    end
    yline(0, 'k:', 'HandleVisibility', 'off');
    ylabel('控制加速度 u (m/s^2)'); ylim([-10, 10]); xlim([0, Tshow]);

    ax4 = nexttile(7); hold on; grid on;
    for k = 1:3
        m = runs{k}.tr <= Tshow;
        plot(runs{k}.tr(m), runs{k}.L(m)*1000, 'Color', cols{k}, 'LineWidth', 1.3);
    end
    ylabel('防漂移 L_{hat} (mm)'); xlabel('接管后时间 t (s)');
    ylim([40, 140]); xlim([0, Tshow]);
    legend({'4号杆锁存 126.7 mm', '3号杆锁存 89.1 mm', '2号杆锁存 55.6 mm'}, 'Location', 'east', 'FontSize', 7.5);
    linkaxes([ax1, ax2, ax3, ax4], 'x');
end

function plot_col_diag(r1, r4d)
    % Top two right panels: 4号杆人为扰动恢复 (26.10 s)
    nexttile(2); hold on; grid on;
    plot(r4d.tr, rad2deg(r4d.th), 'Color', [0.82 0.18 0.18], 'LineWidth', 1.2);
    yline(0, 'k:', 'HandleVisibility', 'off');
    title(sprintf('4号长杆人为扰动恢复实测 (持续 %.2f s, RMS %.2f^\\circ)', r4d.dur, rad2deg(r4d.th_rms)));
    ylabel('摆角 \theta (deg)'); ylim([-10, 10]); xlim([0, r4d.dur]);

    nexttile(4); hold on; grid on;
    plot(r4d.tr, r4d.u, 'Color', [0.85 0.35 0.10], 'LineWidth', 1.1);
    yline(0, 'k:', 'HandleVisibility', 'off');
    ylabel('扰动恢复 u (m/s^2)'); ylim([-7, 7]); xlim([0, r4d.dur]);
    legend({sprintf('u_{max}=%.2f, \\sigma_u=%.2f m/s^2', r4d.u_max, r4d.su_std)}, 'Location', 'northeast', 'FontSize', 8);

    % Bottom two right panels: 1号最短杆 12.5 Hz 诊断 (0.64 s)
    nexttile(6); hold on; grid on;
    plot(r1.tr, rad2deg(r1.th), 'Color', [0.08 0.45 0.80], 'LineWidth', 1.4);
    yyaxis right;
    plot(r1.tr, r1.u, 'Color', [0.85 0.25 0.10], 'LineWidth', 1.2);
    ylabel('加速度 u (m/s^2)'); ylim([-11, 11]);
    yyaxis left;
    ylabel('摆角 \theta (deg)'); ylim([-16, 16]);
    title(sprintf('1号最短杆失稳诊断 (%.2f s, 12.5 Hz 高频共振)', r1.dur));
    xlim([0, r1.dur]);

    nexttile(8); hold on; grid on;
    plot(r1.tr, r1.L*1000, 'Color', [0.49 0.18 0.56], 'LineWidth', 1.5);
    yline(50.0, 'r--', 'LineWidth', 1.0);
    yline(45.5, 'k:', 'LineWidth', 1.0);
    ylabel('L_{hat} (mm)'); xlabel('接管后时间 t (s)');
    ylim([40, 82]); xlim([0, r1.dur]);
    legend({'实测 IBP-RLS (0.10s 触底 45.5mm)', 'v3 训练下限 50.0 mm', '硬下限 45.5 mm'}, 'Location', 'northeast', 'FontSize', 7.5);
end

function r = load_seg(p)
    S = load(p); M = S.sac_v3_log;
    x = M(2,:); th = M(4,:); u = M(6,:); L = M(7,:);
    act = (abs(th) <= 0.25) & (abs(u) > 1e-6);
    df = diff([0, act, 0]); st = find(df == 1); ed = find(df == -1) - 1;
    [~, im] = max(ed - st + 1);
    seg = st(im):ed(im);
    r.tr = (0:numel(seg)-1) * 0.01;
    r.x = x(seg); r.th = th(seg); r.u = u(seg); r.L = L(seg);
    r.dur = numel(seg) * 0.01;
    ss = min(numel(seg), max(1, min(100, floor(numel(seg)/3)))):numel(seg);
    r.th_rms = sqrt(mean(r.th(ss).^2));
    r.su_std = std(r.u(ss));
    r.u_max  = max(abs(r.u));
end
