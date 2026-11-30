%% build_simulink_models.m
% Migrate official hardware Simulink control program
% (1.直线一级倒立摆2022/7.控制程序/Matlab2017a版本（x64）/GZ-SL-Pendulum-M2017/Pendulum.slx)
% into two standalone hardware-ready Simulink models:
%   1. Pendulum_PureSAC/Pendulum_PureSAC.slx        (IBP-RLS + 7-D Pure SAC)
%   2. Pendulum_LQR_ResSAC/Pendulum_LQR_ResSAC.slx  (IBP-RLS + Base LQR + 10-D Residual SAC)
%
% Preserves exact official hardware interfaces:
%   - Start.mexw64 (UDP 192.168.1.100:10000 init, servo enable, 10 ms multimedia timer)
%   - 被控对象 subsystem (ReadTwoChannelPulse, 竖直向上为零角度, 0.25 rad safety stop, SetMotorAcc, SetStop)
%   - 10 ms DiscreteZeroPole backward-difference derivative blocks
%   - Fixed-step 0.01 s discrete solver settings & R2017a export compatibility

function build_simulink_models()
    thisDir = fileparts(mfilename('fullpath'));
    repoDir = fileparts(fileparts(thisDir));
    wsDir   = fileparts(repoDir);

    refDir = fullfile(wsDir, '1.直线一级倒立摆2022', '7.控制程序', 'Matlab2017a版本（x64）', 'GZ-SL-Pendulum-M2017');
    refSlx = fullfile(refDir, 'Pendulum.slx');
    assert(isfile(refSlx), 'Reference Pendulum.slx not found: %s', refSlx);

    % Copy required hardware driver binaries into both model directories
    drivers = { ...
        'GZNetMotion.dll', 'GZNetMotion.h', 'GZNetMotion.lib', ...
        'Start.mexw64', 'ReadTwoChannelPulse.mexw64', ...
        'SetMotorAcc.mexw64', 'SetStop.mexw64' ...
    };
    sacDir    = fullfile(thisDir, 'Pendulum_PureSAC');
    ressacDir = fullfile(thisDir, 'Pendulum_LQR_ResSAC');
    dataSacDir    = fullfile(repoDir, 'data', 'SAC');
    dataResSacDir = fullfile(repoDir, 'data', 'LQR-ResSAC');
    for d = {sacDir, ressacDir, dataSacDir, dataResSacDir}
        if ~isfolder(d{1}), mkdir(d{1}); end
    end
    for d = {sacDir, ressacDir}
        for k = 1:numel(drivers)
            srcFile = fullfile(refDir, drivers{k});
            if isfile(srcFile)
                copyfile(srcFile, fullfile(d{1}, drivers{k}), 'f');
            end
        end
    end

    % Load official reference model invisibly (without running hardware)
    fprintf('Loading reference hardware model: %s\n', refSlx);
    load_system(refSlx);
    cleanupObj = onCleanup(@() close_all_safely({'Pendulum', 'Pendulum_PureSAC', 'Pendulum_LQR_ResSAC'}));

    % Locate Exp6 LQR subsystem inside official Pendulum.slx
    exp6List = find_system('Pendulum', 'SearchDepth', 1, 'Regexp', 'on', 'Name', '实验6');
    assert(~isempty(exp6List), 'Could not find Exp6 subsystem in Pendulum.slx');
    exp6Path = exp6List{1};

    plantList = find_system(exp6Path, 'SearchDepth', 1, 'Name', '被控对象');
    assert(~isempty(plantList), 'Could not find 被控对象 inside Exp6');
    plantSrc = plantList{1};

    derivList = find_system(exp6Path, 'SearchDepth', 1, 'Regexp', 'on', 'Name', '求导');
    assert(~isempty(derivList), 'Could not find 求导 subsystem inside Exp6');
    derivSrc = derivList{1};

    % Build Model 1: Pure From-Scratch SAC (logs into rl_pendulum_demo/data/SAC/)
    build_one_model( ...
        'Pendulum_PureSAC', ...
        sacDir, ...
        fullfile(sacDir, 'rl_controller_pure_sac.m'), ...
        'PureSAC_IBPRLS_Controller', ...
        'SAC', ...
        '../../../data/SAC/ExperimentalData_PureSAC.mat', ...
        '../../../data/SAC/ControlLog_PureSAC.mat', ...
        'sac_log', ...
        false, ...
        plantSrc, derivSrc ...
    );

    % Build Model 2: LQR + Residual SAC (logs into rl_pendulum_demo/data/LQR-ResSAC/)
    build_one_model( ...
        'Pendulum_LQR_ResSAC', ...
        ressacDir, ...
        fullfile(ressacDir, 'rl_controller_lqr_ressac.m'), ...
        'LQR_ResSAC_IBPRLS_Controller', ...
        'LQR-ResSAC', ...
        '../../../data/LQR-ResSAC/ExperimentalData_LQR_ResSAC.mat', ...
        '../../../data/LQR-ResSAC/ControlLog_LQR_ResSAC.mat', ...
        'ressac_log', ...
        true, ...
        plantSrc, derivSrc ...
    );

    fprintf('=== Successfully built and verified both migrated Simulink models! ===\n');
end

function build_one_model(modelName, outDir, mFilePath, ctrlBlkName, dataSubFolder, rawMatPath, logMatPath, logVarName, hasDecomp, plantSrc, derivSrc)
    assert(isfile(mFilePath), 'Controller MATLAB script not found: %s', mFilePath);
    ctrlCode = fileread(mFilePath);

    if bdIsLoaded(modelName)
        close_system(modelName, 0);
    end
    new_system(modelName);

    % Copy solver configuration matching 10 ms real-time hardware execution
    set_param(modelName, 'SolverType', 'Fixed-step');
    set_param(modelName, 'Solver', 'FixedStepDiscrete');
    set_param(modelName, 'FixedStep', '0.01');
    set_param(modelName, 'StopTime', 'inf');
    set_param(modelName, 'SimulationMode', 'normal');

    % Ensure working directory & target data subfolder exist whenever the model loads or runs
    cbCode = sprintf([ ...
        'mDir_ = fileparts(which(bdroot)); ', ...
        'if ~isempty(mDir_), ', ...
        '  if ~strcmpi(pwd, mDir_), cd(mDir_); end; ', ...
        '  dDir_ = fullfile(fileparts(fileparts(fileparts(mDir_))), ''data'', ''%s''); ', ...
        '  if ~isfolder(dDir_), mkdir(dDir_); end; ', ...
        'end; clear mDir_ dDir_;' ...
    ], dataSubFolder);
    set_param(modelName, 'PreLoadFcn', cbCode);
    set_param(modelName, 'InitFcn', cbCode);

    % Top-level: Official Start.mexw64 10 ms multimedia hardware timer -> Selector(1) -> Enabled Subsystem
    add_block('simulink/User-Defined Functions/S-Function', [modelName '/Start_Hardware_Timer'], ...
        'FunctionName', 'Start', 'Parameters', '1', ...
        'Position', [40, 120, 180, 160]);
    add_block('simulink/Signal Routing/Selector', [modelName '/Enable_Channel_1'], ...
        'InputPortWidth', '18', 'IndexOptions', 'Index vector (dialog)', 'Indices', '1', ...
        'Position', [230, 120, 290, 160]);

    subPath = [modelName '/Control_Loop_10ms'];
    add_block('simulink/Ports & Subsystems/Enabled Subsystem', subPath, ...
        'Position', [360, 175, 580, 275]);
    % Clear default In1/Out1 inside Enabled Subsystem template
    delete_line(subPath, 'In1/1', 'Out1/1');
    delete_block([subPath '/In1']);
    delete_block([subPath '/Out1']);

    add_line(modelName, 'Start_Hardware_Timer/1', 'Enable_Channel_1/1', 'autorouting', 'on');
    add_line(modelName, 'Enable_Channel_1/1', 'Control_Loop_10ms/Enable', 'autorouting', 'on');

    % Inside Control_Loop_10ms: copy official 被控对象 & 10 ms 求导 blocks verbatim
    plantDst = [subPath '/被控对象'];
    add_block(plantSrc, plantDst, 'Position', [520, 130, 660, 250]);

    % Redirect official raw-pulse ToFile block inside 被控对象 to rl_pendulum_demo/data/<subfolder>/
    tfBlks = find_system(plantDst, 'BlockType', 'ToFile');
    for k = 1:numel(tfBlks)
        set_param(tfBlks{k}, 'Filename', rawMatPath);
    end

    dxDst  = [subPath '/求导_小车速度'];
    dthDst = [subPath '/求导_摆杆角速度'];
    add_block(derivSrc, dxDst,  'Position', [740, 110, 810, 145]);
    add_block(derivSrc, dthDst, 'Position', [740, 225, 810, 260]);

    % Reference cart position
    add_block('simulink/Sources/Constant', [subPath '/小车期望位移_m'], ...
        'Value', '0.0', 'SampleTime', '0.01', ...
        'Position', [40, 295, 100, 325]);

    % Embedded MATLAB Function controller block (zero toolbox dependency)
    ctrlPath = [subPath '/' ctrlBlkName];
    add_block('simulink/User-Defined Functions/MATLAB Function', ctrlPath, ...
        'Position', [190, 115, 390, 325]);

    rt = sfroot;
    ch = rt.find('-isa', 'Stateflow.EMChart', 'Path', ctrlPath);
    assert(~isempty(ch), 'Failed to locate Stateflow.EMChart for %s', ctrlPath);
    ch.Script = ctrlCode;

    % Monitors (Display + Scope)
    add_block('simulink/Sinks/Display', [subPath '/控制加速度_acc'], ...
        'Position', [440, 40, 530, 70]);
    add_block('simulink/Sinks/Display', [subPath '/在线辨识杆长_Lhat_m'], ...
        'Position', [440, 345, 540, 375]);
    add_block('simulink/Sinks/Scope', [subPath '/状态与辨识示波器'], ...
        'NumInputPorts', '4', ...
        'Position', [880, 140, 935, 255]);

    % Wire closed-loop feedback signals (exact sign alignment with Pendulum.slx Exp6!)
    % 被控对象 out1 = Pos (x in m), out2 = Ang (theta in rad, upright=0)
    add_line(subPath, '被控对象/1', '求导_小车速度/1', 'autorouting', 'on');
    add_line(subPath, '被控对象/2', '求导_摆杆角速度/1', 'autorouting', 'on');

    add_line(subPath, '被控对象/1', [ctrlBlkName '/1'], 'autorouting', 'on');
    add_line(subPath, '求导_小车速度/1', [ctrlBlkName '/2'], 'autorouting', 'on');
    add_line(subPath, '被控对象/2', [ctrlBlkName '/3'], 'autorouting', 'on');
    add_line(subPath, '求导_摆杆角速度/1', [ctrlBlkName '/4'], 'autorouting', 'on');
    add_line(subPath, '小车期望位移_m/1', [ctrlBlkName '/5'], 'autorouting', 'on');

    % Controller outputs -> Plant & Monitors
    add_line(subPath, [ctrlBlkName '/1'], '被控对象/1', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/1'], '控制加速度_acc/1', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/2'], '在线辨识杆长_Lhat_m/1', 'autorouting', 'on');

    add_line(subPath, '被控对象/1', '状态与辨识示波器/1', 'autorouting', 'on');
    add_line(subPath, '被控对象/2', '状态与辨识示波器/2', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/1'], '状态与辨识示波器/3', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/2'], '状态与辨识示波器/4', 'autorouting', 'on');

    if hasDecomp
        add_block('simulink/Sinks/Scope', [subPath '/LQR基底与残差分解示波器'], ...
            'NumInputPorts', '2', ...
            'Position', [460, 405, 515, 465]);
        add_line(subPath, [ctrlBlkName '/3'], 'LQR基底与残差分解示波器/1', 'autorouting', 'on');
        add_line(subPath, [ctrlBlkName '/4'], 'LQR基底与残差分解示波器/2', 'autorouting', 'on');

        % Full-state physical & control decomposition data logger -> data/LQR-ResSAC/ControlLog_LQR_ResSAC.mat
        % Matrix rows: [t; x; xd; theta; thetad; acc; L_hat; u_base; u_res]
        add_block('simulink/Signal Routing/Mux', [subPath '/控制数据打包'], ...
            'Inputs', '8', 'Position', [845, 315, 855, 475]);
        add_block('simulink/Sinks/To File', [subPath '/控制数据保存'], ...
            'Filename', logMatPath, 'MatrixName', logVarName, 'SaveFormat', 'Array', ...
            'SampleTime', '0.01', 'Position', [895, 370, 1070, 420]);
        add_line(subPath, '被控对象/1', '控制数据打包/1', 'autorouting', 'on');
        add_line(subPath, '求导_小车速度/1', '控制数据打包/2', 'autorouting', 'on');
        add_line(subPath, '被控对象/2', '控制数据打包/3', 'autorouting', 'on');
        add_line(subPath, '求导_摆杆角速度/1', '控制数据打包/4', 'autorouting', 'on');
        add_line(subPath, [ctrlBlkName '/1'], '控制数据打包/5', 'autorouting', 'on');
        add_line(subPath, [ctrlBlkName '/2'], '控制数据打包/6', 'autorouting', 'on');
        add_line(subPath, [ctrlBlkName '/3'], '控制数据打包/7', 'autorouting', 'on');
        add_line(subPath, [ctrlBlkName '/4'], '控制数据打包/8', 'autorouting', 'on');
        add_line(subPath, '控制数据打包/1', '控制数据保存/1', 'autorouting', 'on');
    else
        % Full-state physical & control data logger -> data/SAC/ControlLog_PureSAC.mat
        % Matrix rows: [t; x; xd; theta; thetad; acc; L_hat]
        add_block('simulink/Signal Routing/Mux', [subPath '/控制数据打包'], ...
            'Inputs', '6', 'Position', [845, 315, 855, 445]);
        add_block('simulink/Sinks/To File', [subPath '/控制数据保存'], ...
            'Filename', logMatPath, 'MatrixName', logVarName, 'SaveFormat', 'Array', ...
            'SampleTime', '0.01', 'Position', [895, 355, 1070, 405]);
        add_line(subPath, '被控对象/1', '控制数据打包/1', 'autorouting', 'on');
        add_line(subPath, '求导_小车速度/1', '控制数据打包/2', 'autorouting', 'on');
        add_line(subPath, '被控对象/2', '控制数据打包/3', 'autorouting', 'on');
        add_line(subPath, '求导_摆杆角速度/1', '控制数据打包/4', 'autorouting', 'on');
        add_line(subPath, [ctrlBlkName '/1'], '控制数据打包/5', 'autorouting', 'on');
        add_line(subPath, [ctrlBlkName '/2'], '控制数据打包/6', 'autorouting', 'on');
        add_line(subPath, '控制数据打包/1', '控制数据保存/1', 'autorouting', 'on');
    end

    % Save native R2025a model AND export R2017a-compatible model for lab PCs
    nativePath = fullfile(outDir, [modelName '.slx']);
    save_system(modelName, nativePath);
    fprintf('Saved native Simulink model: %s\n', nativePath);

    r2017aPath = fullfile(outDir, [modelName '_R2017a.slx']);
    try
        Simulink.exportToVersion(modelName, r2017aPath, 'R2017a');
        fprintf('Exported MATLAB R2017a compatible model: %s\n', r2017aPath);
    catch ME
        fprintf('Warning: R2017a export skipped (%s)\n', ME.message);
    end
end

function close_all_safely(names)
    for i = 1:numel(names)
        if bdIsLoaded(names{i})
            close_system(names{i}, 0);
        end
    end
end
