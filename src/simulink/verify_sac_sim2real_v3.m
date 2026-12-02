%% verify_sac_sim2real_v3.m
% Offline MATLAB closed-loop verification of rl_controller_pure_sac_sim2real_v3.m
% over a 5.0 s horizon across Rods 1~4, verifying:
%   1. |theta|>0.25 protection-zone reset (L_take = 75.00 mm)
%   2. Drift-immune IBP-RLS (no drift toward 200 mm even under friction + quantization)
%   3. High cart damping & tight centering on both short and long rods.

function verify_sac_sim2real_v3()
    thisDir   = fileparts(mfilename('fullpath'));
    repoDir   = fileparts(fileparts(thisDir));
    v3Dir     = fullfile(thisDir, 'Pendulum_PureSAC_Sim2Real_v3');
    dataV3Dir = fullfile(repoDir, 'data', 'SAC_Sim2Real_v3');
    if exist(dataV3Dir, 'dir') ~= 7, mkdir(dataV3Dir); end
    addpath(v3Dir);

    rods = [0.057, 0.065, 0.089, 0.110];
    rodNames = {'Rod1_57mm', 'Rod2_65mm', 'Rod3_89mm', 'Rod4_110mm'};
    regimes = { ...
        struct('name', 'real_nom_handlift', 'delay', 2, 'alpha', 0.70, 'gain', 1.20, ...
               'fc', 0.25, 'bx', 1.0, 'udz', 0.15, 'krod', 1.00, 'bth', 0.01, 'ubias', 0.05, 'handlift', true), ...
        struct('name', 'real_harsh_30ms',   'delay', 3, 'alpha', 0.58, 'gain', 1.30, ...
               'fc', 0.40, 'bx', 1.5, 'udz', 0.25, 'krod', 0.95, 'bth', 0.02, 'ubias', 0.12, 'handlift', false) ...
    };

    rows = {};
    results = struct();
    fprintf('=== MATLAB Offline Verification (5.0 s): rl_controller_pure_sac_sim2real_v3 ===\n');
    fprintf('%-12s | %-18s | %-4s | %7s | %7s | %8s | %7s | %7s | %9s\n', ...
        'Rod', 'Regime', 'Pass', 'max_x', 'ss_x', 'th_rms', 'early_u', 'ss_u', 'L_end_mm');

    all_nom_pass = true;
    for ri = 1:numel(regimes)
        rg = regimes{ri};
        for k = 1:numel(rods)
            L = rods(k);
            res = sim_one_v3(L, rg);
            results.(sprintf('%s_%s', rodNames{k}, rg.name)) = res;
            if ri == 1 && ~res.ok, all_nom_pass = false; end
            fprintf('%-12s | %-18s | %-4d | %5.1fmm | %5.1fmm | %6.4fr | %7.3f | %7.3f | %7.2fmm\n', ...
                rodNames{k}, rg.name, res.ok, res.max_x_mm, res.ss_x_mm, res.th_rms, res.early_u_std, res.ss_u_std, res.L_end_mm);
            rows(end+1, :) = {rodNames{k}, L*1000, rg.name, double(res.ok), ...
                res.max_x_mm, res.ss_x_mm, res.th_rms, res.early_u_std, res.ss_u_std, res.L_takeover_mm, res.L_end_mm}; %#ok<AGROW>
        end
    end

    T = cell2table(rows, 'VariableNames', ...
        {'rod','L_mm','regime','pass','max_x_mm','ss_x_mm','th_rms_rad','early_u_std','ss_u_std','L_takeover_mm','L_end_mm'});
    writetable(T, fullfile(dataV3Dir, 'offline_matlab_verify_v3.csv'));
    save(fullfile(dataV3Dir, 'offline_matlab_verify_v3.mat'), 'results', 'T');
    assert(all_nom_pass, 'One or more rods failed v3 real-bench nominal hand-lift verification!');
end

function res = sim_one_v3(L, rg)
    clear rl_controller_pure_sac_sim2real_v3;
    dt = 0.01; h = dt / 5.0;
    qx = 0.09424776 / 4000.0; qth = 2.0 * pi / 4000.0;

    if rg.handlift
        for j = 1:20
            [acc_h, Lhat_h] = rl_controller_pure_sac_sim2real_v3(0.0, 0.0, 0.50 - 0.011*j, -1.1, 0.0);
            assert(abs(acc_h) < 1e-12 && abs(Lhat_h - 0.075) < 1e-6);
        end
    end

    s = [0.0; 0.0; 0.18; 0.0];
    prev_xq = round(s(1)/qx)*qx; prev_thq = round(s(3)/qth)*qth;
    xd_m = 0.0; thd_m = 0.0; u_act = 0.0; u_hist = [0.0, 0.0, 0.0];

    N = 500;
    x_tr = zeros(1, N); th_tr = zeros(1, N); u_tr = zeros(1, N); L_tr = zeros(1, N);
    ok = true; n_run = 0;

    for step = 1:N
        [acc, Lhat] = rl_controller_pure_sac_sim2real_v3(prev_xq, xd_m, prev_thq, thd_m, 0.0);
        if rg.delay == 1, u_del = u_hist(3); elseif rg.delay == 2, u_del = u_hist(2); else, u_del = u_hist(1); end
        u_hist = [u_hist(2), u_hist(3), acc];
        u_act = (1.0 - rg.alpha) * u_act + rg.alpha * u_del;

        for sub = 1:5
            k1 = deriv_v3(s, u_act, L, rg);
            k2 = deriv_v3(s + 0.5*h*k1, u_act, L, rg);
            k3 = deriv_v3(s + 0.5*h*k2, u_act, L, rg);
            k4 = deriv_v3(s + h*k3, u_act, L, rg);
            s = s + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4);
        end

        xq = round(s(1)/qx)*qx; thq = round(s(3)/qth)*qth;
        xd_m = (xq - prev_xq)/dt; thd_m = (thq - prev_thq)/dt;
        prev_xq = xq; prev_thq = thq;

        n_run = step;
        x_tr(step) = s(1); th_tr(step) = s(3); u_tr(step) = acc; L_tr(step) = Lhat;
        if abs(s(3)) > 0.45 || abs(s(1)) > 0.22
            ok = false; break;
        end
    end

    x_tr = x_tr(1:n_run); th_tr = th_tr(1:n_run); u_tr = u_tr(1:n_run); L_tr = L_tr(1:n_run);
    tail = max(1, n_run - 149):n_run;
    early = 1:min(50, n_run);
    res = struct('ok', ok, 'steps', n_run, 'max_x_mm', max(abs(x_tr))*1000, 'ss_x_mm', max(abs(x_tr(tail)))*1000, ...
        'th_rms', sqrt(mean(th_tr(tail).^2)), 'early_u_std', std(u_tr(early)), 'ss_u_std', std(u_tr(tail)), ...
        'L_takeover_mm', L_tr(1)*1000, 'L_end_mm', L_tr(end)*1000, 'x', x_tr, 'theta', th_tr, 'u', u_tr, 'L_hat', L_tr);
end

function ds = deriv_v3(s, u_app, L, rg)
    xd = s(2); th = s(3); thd = s(4);
    u_dz_out = sign(u_app) * max(abs(u_app) - rg.udz, 0.0);
    stribeck = rg.fc * (1.0 + 0.25 * exp(-((xd / 0.03)^2))) * tanh(xd / 0.02);
    u_eff = min(max(rg.gain * u_dz_out, -15.0), 15.0) - stribeck - rg.bx * xd + rg.ubias;
    c = (0.75 * rg.krod) / L;
    ds = [xd; u_eff; thd; c * (9.81 * sin(th) + u_eff * cos(th)) - rg.bth * thd];
end
