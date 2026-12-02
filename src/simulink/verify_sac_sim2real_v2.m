%% verify_sac_sim2real_v2.m
% Offline MATLAB closed-loop verification of rl_controller_pure_sac_sim2real_v2.m
% on real-bench belt/friction/stiffness dynamics across Rods 1~4, including
% explicit verification of |theta| > 0.25 hand-lift protection-zone IBP-RLS reset.

function verify_sac_sim2real_v2()
    thisDir   = fileparts(mfilename('fullpath'));
    repoDir   = fileparts(fileparts(thisDir));
    v2Dir     = fullfile(thisDir, 'Pendulum_PureSAC_Sim2Real_v2');
    dataV2Dir = fullfile(repoDir, 'data', 'SAC_Sim2Real_v2');
    if ~isfolder(dataV2Dir), mkdir(dataV2Dir); end

    addpath(v2Dir);

    rods = [0.057, 0.065, 0.089, 0.110];
    rodNames = {'Rod1_57mm', 'Rod2_65mm', 'Rod3_89mm', 'Rod4_110mm'};

    % Two real-bench regimes:
    %   1. Real-bench nominal + simulated hand-lift entry (theta: 0.45 -> 0.18 rad)
    %   2. Real-bench harsh (30 ms delay, slower servo lag, 1.30x gain, larger deadzone/bias)
    regimes = { ...
        struct('name', 'real_nom_handlift', 'delay', 2, 'alpha', 0.70, 'gain', 1.20, ...
               'fc', 0.25, 'bx', 1.0, 'udz', 0.15, 'krod', 1.00, 'bth', 0.01, 'ubias', 0.05, 'handlift', true), ...
        struct('name', 'real_harsh_30ms',   'delay', 3, 'alpha', 0.58, 'gain', 1.30, ...
               'fc', 0.40, 'bx', 1.5, 'udz', 0.25, 'krod', 0.95, 'bth', 0.02, 'ubias', 0.12, 'handlift', false) ...
    };

    rows = {};
    results = struct();
    fprintf('=== MATLAB Offline Verification: rl_controller_pure_sac_sim2real_v2 ===\n');
    fprintf('%-12s | %-18s | %-4s | %7s | %7s | %8s | %6s | %9s | %9s\n', ...
        'Rod', 'Regime', 'Pass', 'max_x', 'ss_x', 'th_rms', 'u_std', 'L_take_mm', 'L_end_mm');

    all_nom_pass = true;
    for ri = 1:numel(regimes)
        rg = regimes{ri};
        for k = 1:numel(rods)
            L = rods(k);
            res = sim_one_v2(L, rg);
            results.(sprintf('%s_%s', rodNames{k}, rg.name)) = res;
            if ri == 1 && ~res.ok
                all_nom_pass = false;
            end
            fprintf('%-12s | %-18s | %-4d | %5.1fmm | %5.1fmm | %6.4fr | %6.3f | %7.2fmm | %7.2fmm\n', ...
                rodNames{k}, rg.name, res.ok, res.max_x_mm, res.ss_x_mm, res.th_rms, res.u_std, res.L_takeover_mm, res.L_end_mm);
            rows(end+1, :) = {rodNames{k}, L*1000, rg.name, double(res.ok), ...
                res.max_x_mm, res.ss_x_mm, res.th_rms, res.u_std, res.L_takeover_mm, res.L_end_mm}; %#ok<AGROW>
        end
    end

    T = cell2table(rows, 'VariableNames', ...
        {'rod', 'L_mm', 'regime', 'pass', 'max_x_mm', 'ss_x_mm', 'th_rms_rad', 'u_std', 'L_takeover_mm', 'L_end_mm'});
    writetable(T, fullfile(dataV2Dir, 'offline_matlab_verify_v2.csv'));
    save(fullfile(dataV2Dir, 'offline_matlab_verify_v2.mat'), 'results', 'T');
    fprintf('Saved verification outputs to %s\n', dataV2Dir);

    assert(all_nom_pass, 'One or more rods failed real-bench nominal hand-lift verification!');
end

function res = sim_one_v2(L, rg)
    clear rl_controller_pure_sac_sim2real_v2;
    dt = 0.01;
    h = dt / 5.0;
    qx = 0.09424776 / 4000.0;
    qth = 2.0 * pi / 4000.0;

    % Optional 20-tick simulated hand-lift in |theta| > 0.25 with strong external hand torque
    if rg.handlift
        for j = 1:20
            th_h = 0.50 - 0.011 * j; % stays > 0.25 rad
            thd_h = -1.1;
            [acc_h, Lhat_h] = rl_controller_pure_sac_sim2real_v2(0.0, 0.0, th_h, thd_h, 0.0);
            assert(abs(acc_h) < 1e-12, 'Protection zone must output acc = 0!');
            assert(abs(Lhat_h - 0.075) < 1e-6, 'Protection zone must keep L_hat = 75.0 mm!');
        end
    end

    s = [0.0; 0.0; 0.18; 0.0];
    prev_xq = round(s(1) / qx) * qx;
    prev_thq = round(s(3) / qth) * qth;
    xd_m = 0.0;
    thd_m = 0.0;
    u_act = 0.0;
    u_hist = [0.0, 0.0, 0.0];

    N = 400;
    x_tr = zeros(1, N); th_tr = zeros(1, N); u_tr = zeros(1, N); L_tr = zeros(1, N);
    ok = true;
    n_run = 0;

    for step = 1:N
        [acc, Lhat] = rl_controller_pure_sac_sim2real_v2(prev_xq, xd_m, prev_thq, thd_m, 0.0);
        if rg.delay == 1
            u_del = u_hist(3);
        elseif rg.delay == 2
            u_del = u_hist(2);
        else
            u_del = u_hist(1);
        end
        u_hist = [u_hist(2), u_hist(3), acc];
        u_act = (1.0 - rg.alpha) * u_act + rg.alpha * u_del;

        for sub = 1:5
            k1 = deriv_v2(s, u_act, L, rg);
            k2 = deriv_v2(s + 0.5*h*k1, u_act, L, rg);
            k3 = deriv_v2(s + 0.5*h*k2, u_act, L, rg);
            k4 = deriv_v2(s + h*k3, u_act, L, rg);
            s = s + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4);
        end

        xq = round(s(1) / qx) * qx;
        thq = round(s(3) / qth) * qth;
        xd_m = (xq - prev_xq) / dt;
        thd_m = (thq - prev_thq) / dt;
        prev_xq = xq; prev_thq = thq;

        n_run = step;
        x_tr(step) = s(1); th_tr(step) = s(3); u_tr(step) = acc; L_tr(step) = Lhat;
        if abs(s(3)) > 0.45 || abs(s(1)) > 0.22
            ok = false;
            break;
        end
    end

    x_tr = x_tr(1:n_run); th_tr = th_tr(1:n_run); u_tr = u_tr(1:n_run); L_tr = L_tr(1:n_run);
    tail = max(1, n_run - 99):n_run;
    res = struct( ...
        'ok', ok, ...
        'steps', n_run, ...
        'max_x_mm', max(abs(x_tr)) * 1000.0, ...
        'ss_x_mm', max(abs(x_tr(tail))) * 1000.0, ...
        'th_rms', sqrt(mean(th_tr(tail).^2)), ...
        'u_std', std(u_tr(tail)), ...
        'L_takeover_mm', L_tr(1) * 1000.0, ...
        'L_end_mm', L_tr(end) * 1000.0, ...
        'x', x_tr, 'theta', th_tr, 'u', u_tr, 'L_hat', L_tr ...
    );
end

function ds = deriv_v2(s, u_app, L, rg)
    xd = s(2); th = s(3); thd = s(4);
    if abs(u_app) > rg.udz
        u_dz_out = sign(u_app) * (abs(u_app) - rg.udz);
    else
        u_dz_out = 0.0;
    end
    stribeck = rg.fc * (1.0 + 0.25 * exp(-((xd / 0.03)^2))) * tanh(xd / 0.02);
    u_eff = min(max(rg.gain * u_dz_out, -15.0), 15.0) - stribeck - rg.bx * xd + rg.ubias;
    c = (0.75 * rg.krod) / L;
    thdd = c * (9.81 * sin(th) + u_eff * cos(th)) - rg.bth * thd;
    ds = [xd; u_eff; thd; thdd];
end
