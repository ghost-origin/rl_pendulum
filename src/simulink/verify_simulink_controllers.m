%% verify_simulink_controllers.m
% Offline MATLAB closed-loop verification of both exported zero-toolbox Simulink
% MATLAB Functions (rl_controller_pure_sac.m & rl_controller_lqr_ressac.m)
% across Rods 1~4, saving recorded control trajectories into:
%   - rl_pendulum_demo/data/SAC/offline_verify_pure_sac.mat  (+ rod1..4 CSVs)
%   - rl_pendulum_demo/data/LQR-ResSAC/offline_verify_lqr_ressac.mat (+ rod1..4 CSVs)

function verify_simulink_controllers()
    thisDir = fileparts(mfilename('fullpath'));
    repoDir = fileparts(fileparts(thisDir));
    dataSacDir    = fullfile(repoDir, 'data', 'SAC');
    dataResSacDir = fullfile(repoDir, 'data', 'LQR-ResSAC');
    if ~isfolder(dataSacDir), mkdir(dataSacDir); end
    if ~isfolder(dataResSacDir), mkdir(dataResSacDir); end

    addpath(fullfile(thisDir, 'Pendulum_PureSAC'));
    addpath(fullfile(thisDir, 'Pendulum_LQR_ResSAC'));

    rods = [0.057, 0.065, 0.089, 0.110];
    names = {'Rod 1 (57mm)', 'Rod 2 (65mm)', 'Rod 3 (89mm)', 'Rod 4 (110mm)'};
    tags  = {'rod1_57mm', 'rod2_65mm', 'rod3_89mm', 'rod4_110mm'};

    fprintf('=== MATLAB Offline Verification: rl_controller_pure_sac ===\n');
    sac_records = struct();
    for i = 1:numel(rods)
        clear rl_controller_pure_sac;
        [ok, maxX, ssX, ssTh, Lhat, rec] = sim_one(@rl_controller_pure_sac, rods(i), 0.18, 0.25, 1, 1.0, false);
        fprintf('  %-14s | Pass=%d | max_x=%5.1fmm | ss_x=%5.1fmm | ss_th=%.4frad | L_hat=%5.2fmm (err=%.2fmm)\n', ...
            names{i}, ok, maxX*1000, ssX*1000, ssTh, Lhat*1000, abs(Lhat-rods(i))*1000);
        assert(ok, 'Pure SAC failed on %s', names{i});
        sac_records.(tags{i}) = rec;
        write_csv(fullfile(dataSacDir, sprintf('offline_pure_sac_%s_nom.csv', tags{i})), rec, false);
    end
    save(fullfile(dataSacDir, 'offline_verify_pure_sac.mat'), 'sac_records');

    fprintf('\n=== MATLAB Offline Verification: rl_controller_lqr_ressac (Nominal 10ms) ===\n');
    ressac_nom = struct();
    for i = 1:numel(rods)
        clear rl_controller_lqr_ressac;
        [ok, maxX, ssX, ssTh, Lhat, rec] = sim_one(@rl_controller_lqr_ressac, rods(i), 0.18, 0.25, 1, 1.0, true);
        fprintf('  %-14s | Pass=%d | max_x=%5.1fmm | ss_x=%5.1fmm | ss_th=%.4frad | L_hat=%5.2fmm (err=%.2fmm)\n', ...
            names{i}, ok, maxX*1000, ssX*1000, ssTh, Lhat*1000, abs(Lhat-rods(i))*1000);
        assert(ok, 'LQR-ResSAC failed nominal on %s', names{i});
        ressac_nom.(tags{i}) = rec;
        write_csv(fullfile(dataResSacDir, sprintf('offline_lqr_ressac_%s_nom.csv', tags{i})), rec, true);
    end

    fprintf('\n=== MATLAB Offline Verification: rl_controller_lqr_ressac (Harsh 20ms+fc0.40+g0.90) ===\n');
    ressac_harsh = struct();
    for i = 1:numel(rods)
        clear rl_controller_lqr_ressac;
        [ok, maxX, ssX, ssTh, Lhat, rec] = sim_one(@rl_controller_lqr_ressac, rods(i), 0.18, 0.40, 2, 0.90, true);
        fprintf('  %-14s | Pass=%d | max_x=%5.1fmm | ss_x=%5.1fmm | ss_th=%.4frad | L_hat=%5.2fmm (err=%.2fmm)\n', ...
            names{i}, ok, maxX*1000, ssX*1000, ssTh, Lhat*1000, abs(Lhat-rods(i))*1000);
        assert(ok, 'LQR-ResSAC failed harsh on %s', names{i});
        ressac_harsh.(tags{i}) = rec;
        write_csv(fullfile(dataResSacDir, sprintf('offline_lqr_ressac_%s_harsh.csv', tags{i})), rec, true);
    end
    save(fullfile(dataResSacDir, 'offline_verify_lqr_ressac.mat'), 'ressac_nom', 'ressac_harsh');

    fprintf('\nSaved offline verification data to:\n  %s\n  %s\n', dataSacDir, dataResSacDir);
    fprintf('ALL MATLAB SIMULINK CONTROLLERS PASSED 100%%!\n');
end

function write_csv(csvPath, rec, hasDecomp)
    if hasDecomp
        T = table(rec.t(:), rec.x(:), rec.xd(:), rec.theta(:), rec.thetad(:), ...
            rec.acc(:), rec.L_hat(:), rec.u_base(:), rec.u_res(:), ...
            'VariableNames', {'t_s','x_m','xd_mps','theta_rad','thetad_radps','acc_mps2','L_hat_m','u_base_mps2','u_res_mps2'});
    else
        T = table(rec.t(:), rec.x(:), rec.xd(:), rec.theta(:), rec.thetad(:), ...
            rec.acc(:), rec.L_hat(:), ...
            'VariableNames', {'t_s','x_m','xd_mps','theta_rad','thetad_radps','acc_mps2','L_hat_m'});
    end
    writetable(T, csvPath);
end

function [ok, maxX, ssX, ssTh, Lhat, rec] = sim_one(ctrlFn, L, th0, fc, dly, gain, hasDecomp)
    dt = 0.01; sub = 5; h = dt / sub; g = 9.81; a_max = 15.0;
    qx = 0.09424776 / 4000.0; qth = 2.0 * pi / 4000.0;
    s = [0.0; 0.0; th0; 0.0];
    prev_xq = round(s(1)/qx)*qx;
    prev_thq = round(s(3)/qth)*qth;
    xq = prev_xq; thq = prev_thq; xd_m = 0.0; thd_m = 0.0;
    u_hist = [0.0, 0.0];
    N = 400;
    t_arr = zeros(1, N); xs = zeros(1, N); xds = zeros(1, N);
    ths = zeros(1, N); thds = zeros(1, N); accs = zeros(1, N);
    Lhs = zeros(1, N); ubs = zeros(1, N); urs = zeros(1, N);
    ok = true; Lhat = 0.075; lastK = N;

    for k = 1:N
        if hasDecomp
            [acc, Lhat, ub, ur] = ctrlFn(xq, xd_m, thq, thd_m, 0.0);
        else
            [acc, Lhat] = ctrlFn(xq, xd_m, thq, thd_m, 0.0);
            ub = 0.0; ur = 0.0;
        end
        if dly == 1
            u_app = u_hist(2);
        else
            u_app = u_hist(1);
        end
        u_hist(1) = u_hist(2);
        u_hist(2) = acc;

        for j = 1:sub
            k1 = deriv(s, u_app, L, fc, gain, g, a_max);
            k2 = deriv(s + 0.5*h*k1, u_app, L, fc, gain, g, a_max);
            k3 = deriv(s + 0.5*h*k2, u_app, L, fc, gain, g, a_max);
            k4 = deriv(s + h*k3, u_app, L, fc, gain, g, a_max);
            s = s + (h/6.0)*(k1 + 2*k2 + 2*k3 + k4);
        end
        xq = round(s(1)/qx)*qx;
        thq = round(s(3)/qth)*qth;
        xd_m = (xq - prev_xq) / dt;
        thd_m = (thq - prev_thq) / dt;
        prev_xq = xq; prev_thq = thq;

        t_arr(k) = k * dt;
        xs(k) = s(1); xds(k) = s(2); ths(k) = s(3); thds(k) = s(4);
        accs(k) = acc; Lhs(k) = Lhat; ubs(k) = ub; urs(k) = ur;
        if abs(s(3)) > 0.45 || abs(s(1)) > 0.22
            ok = false; lastK = k; break;
        end
    end
    rec = struct( ...
        't', t_arr(1:lastK), 'x', xs(1:lastK), 'xd', xds(1:lastK), ...
        'theta', ths(1:lastK), 'thetad', thds(1:lastK), ...
        'acc', accs(1:lastK), 'L_hat', Lhs(1:lastK), ...
        'u_base', ubs(1:lastK), 'u_res', urs(1:lastK) ...
    );
    maxX = max(abs(rec.x));
    tail = max(1, numel(rec.x)-99):numel(rec.x);
    ssX = max(abs(rec.x(tail)));
    ssTh = max(abs(rec.theta(tail)));
end

function ds = deriv(s, u_app, L, fc, gain, g, a_max)
    u_eff = min(max(gain * u_app, -a_max), a_max) - fc * tanh(s(2) / 0.02);
    c = 0.75 / L;
    ds = [s(2); u_eff; s(4); c * (g * sin(s(3)) + u_eff * cos(s(3)))];
end
