%% verify_simulink_controllers.m
% Offline MATLAB closed-loop verification of both exported zero-toolbox Simulink
% MATLAB Functions (rl_controller_pure_sac.m & rl_controller_lqr_ressac.m)
% against the 10 ms RK4 nonlinear pendulum plant with 4000-ppr encoder quantization,
% 1-step UDP delay, and 0.25 m/s^2 Coulomb friction across Rods 1~4.

function verify_simulink_controllers()
    thisDir = fileparts(mfilename('fullpath'));
    addpath(fullfile(thisDir, 'Pendulum_PureSAC'));
    addpath(fullfile(thisDir, 'Pendulum_LQR_ResSAC'));

    rods = [0.057, 0.065, 0.089, 0.110];
    names = {'Rod 1 (57mm)', 'Rod 2 (65mm)', 'Rod 3 (89mm)', 'Rod 4 (110mm)'};

    fprintf('=== MATLAB Offline Verification: rl_controller_pure_sac ===\n');
    for i = 1:numel(rods)
        clear rl_controller_pure_sac;
        [ok, maxX, ssX, ssTh, Lhat] = sim_one(@rl_controller_pure_sac, rods(i), 0.18, 0.25, 1, 1.0, false);
        fprintf('  %-14s | Pass=%d | max_x=%5.1fmm | ss_x=%5.1fmm | ss_th=%.4frad | L_hat=%5.2fmm (err=%.2fmm)\n', ...
            names{i}, ok, maxX*1000, ssX*1000, ssTh, Lhat*1000, abs(Lhat-rods(i))*1000);
        assert(ok, 'Pure SAC failed on %s', names{i});
    end

    fprintf('\n=== MATLAB Offline Verification: rl_controller_lqr_ressac (Nominal 10ms) ===\n');
    for i = 1:numel(rods)
        clear rl_controller_lqr_ressac;
        [ok, maxX, ssX, ssTh, Lhat] = sim_one(@rl_controller_lqr_ressac, rods(i), 0.18, 0.25, 1, 1.0, true);
        fprintf('  %-14s | Pass=%d | max_x=%5.1fmm | ss_x=%5.1fmm | ss_th=%.4frad | L_hat=%5.2fmm (err=%.2fmm)\n', ...
            names{i}, ok, maxX*1000, ssX*1000, ssTh, Lhat*1000, abs(Lhat-rods(i))*1000);
        assert(ok, 'LQR-ResSAC failed nominal on %s', names{i});
    end

    fprintf('\n=== MATLAB Offline Verification: rl_controller_lqr_ressac (Harsh 20ms+fc0.40+g0.90) ===\n');
    for i = 1:numel(rods)
        clear rl_controller_lqr_ressac;
        [ok, maxX, ssX, ssTh, Lhat] = sim_one(@rl_controller_lqr_ressac, rods(i), 0.18, 0.40, 2, 0.90, true);
        fprintf('  %-14s | Pass=%d | max_x=%5.1fmm | ss_x=%5.1fmm | ss_th=%.4frad | L_hat=%5.2fmm (err=%.2fmm)\n', ...
            names{i}, ok, maxX*1000, ssX*1000, ssTh, Lhat*1000, abs(Lhat-rods(i))*1000);
        assert(ok, 'LQR-ResSAC failed harsh on %s', names{i});
    end

    fprintf('\nALL MATLAB SIMULINK CONTROLLERS PASSED 100%%!\n');
end

function [ok, maxX, ssX, ssTh, Lhat] = sim_one(ctrlFn, L, th0, fc, dly, gain, hasDecomp)
    dt = 0.01; sub = 5; h = dt / sub; g = 9.81; a_max = 15.0;
    qx = 0.09424776 / 4000.0; qth = 2.0 * pi / 4000.0;
    s = [0.0; 0.0; th0; 0.0];
    prev_xq = round(s(1)/qx)*qx;
    prev_thq = round(s(3)/qth)*qth;
    xq = prev_xq; thq = prev_thq; xd_m = 0.0; thd_m = 0.0;
    u_hist = [0.0, 0.0];
    N = 400;
    xs = zeros(1, N); ths = zeros(1, N);
    ok = true; Lhat = 0.075;

    for k = 1:N
        if hasDecomp
            [acc, Lhat, ~, ~] = ctrlFn(xq, xd_m, thq, thd_m, 0.0);
        else
            [acc, Lhat] = ctrlFn(xq, xd_m, thq, thd_m, 0.0);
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

        xs(k) = s(1); ths(k) = s(3);
        if abs(s(3)) > 0.45 || abs(s(1)) > 0.22
            ok = false;
            xs = xs(1:k); ths = ths(1:k);
            break;
        end
    end
    maxX = max(abs(xs));
    tail = max(1, numel(xs)-99):numel(xs);
    ssX = max(abs(xs(tail)));
    ssTh = max(abs(ths(tail)));
end

function ds = deriv(s, u_app, L, fc, gain, g, a_max)
    u_eff = min(max(gain * u_app, -a_max), a_max) - fc * tanh(s(2) / 0.02);
    c = 0.75 / L;
    ds = [s(2); u_eff; s(4); c * (g * sin(s(3)) + u_eff * cos(s(3)))];
end
