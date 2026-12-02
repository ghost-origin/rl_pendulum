%% build_sac_sim2real_v2_model.m
% Standalone builder for Pendulum_PureSAC_Sim2Real_v2.slx (+ _R2017a.slx).
% Migrates official hardware interfaces from Pendulum.slx while preserving
% ALL legacy Simulink projects, checkpoints, and data folders untouched.

function build_sac_sim2real_v2_model()
    thisDir = fileparts(mfilename('fullpath'));
    repoDir = fileparts(fileparts(thisDir));
    wsDir   = fileparts(repoDir);

    refDir = fullfile(wsDir, '1.直线一级倒立摆2022', '7.控制程序', 'Matlab2017a版本（x64）', 'GZ-SL-Pendulum-M2017');
    refSlx = fullfile(refDir, 'Pendulum.slx');
    assert(isfile(refSlx), 'Reference Pendulum.slx not found: %s', refSlx);

    v2Dir     = fullfile(thisDir, 'Pendulum_PureSAC_Sim2Real_v2');
    dataV2Dir = fullfile(repoDir, 'data', 'SAC_Sim2Real_v2');
    if ~isfolder(v2Dir), mkdir(v2Dir); end
    if ~isfolder(dataV2Dir), mkdir(dataV2Dir); end

    % Copy required hardware driver binaries strictly into Pendulum_PureSAC_Sim2Real_v2
    drivers = { ...
        'GZNetMotion.dll', 'GZNetMotion.h', 'GZNetMotion.lib', ...
        'Start.mexw64', 'ReadTwoChannelPulse.mexw64', ...
        'SetMotorAcc.mexw64', 'SetStop.mexw64' ...
    };
    for k = 1:numel(drivers)
        srcFile = fullfile(refDir, drivers{k});
        if isfile(srcFile)
            copyfile(srcFile, fullfile(v2Dir, drivers{k}), 'f');
        end
    end

    mFilePath = fullfile(v2Dir, 'rl_controller_pure_sac_sim2real_v2.m');
    assert(isfile(mFilePath), 'v2 controller MATLAB script not found: %s', mFilePath);
    ctrlCode = fileread(mFilePath);

    modelName = 'Pendulum_PureSAC_Sim2Real_v2';
    ctrlBlkName = 'PureSAC_Sim2Real_v2_Controller';

    fprintf('Loading reference hardware model: %s\n', refSlx);
    load_system(refSlx);
    cleanupObj = onCleanup(@() close_all_safely({'Pendulum', modelName}));

    exp6List = find_system('Pendulum', 'SearchDepth', 1, 'Regexp', 'on', 'Name', '实验6');
    assert(~isempty(exp6List), 'Could not find Exp6 subsystem in Pendulum.slx');
    exp6Path = exp6List{1};

    plantSrc = find_system(exp6Path, 'SearchDepth', 1, 'Name', '被控对象');
    assert(~isempty(plantSrc), 'Could not find 被控对象 inside Exp6');
    plantSrc = plantSrc{1};

    derivSrc = find_system(exp6Path, 'SearchDepth', 1, 'Regexp', 'on', 'Name', '求导');
    assert(~isempty(derivSrc), 'Could not find 求导 subsystem inside Exp6');
    derivSrc = derivSrc{1};

    if bdIsLoaded(modelName)
        close_system(modelName, 0);
    end
    new_system(modelName);

    set_param(modelName, 'SolverType', 'Fixed-step');
    set_param(modelName, 'Solver', 'FixedStepDiscrete');
    set_param(modelName, 'FixedStep', '0.01');
    set_param(modelName, 'StopTime', 'inf');
    set_param(modelName, 'SimulationMode', 'normal');

    cbCode = [ ...
        'mDir_ = fileparts(which(bdroot)); ', ...
        'if ~isempty(mDir_), ', ...
        '  if ~strcmpi(pwd, mDir_), cd(mDir_); end; ', ...
        '  dDir_ = fullfile(fileparts(fileparts(fileparts(mDir_))), ''data'', ''SAC_Sim2Real_v2''); ', ...
        '  if exist(dDir_, ''dir'') ~= 7, mkdir(dDir_); end; ', ...
        'end; clear mDir_ dDir_;' ...
    ];
    stopCbCode = [ ...
        'mDir_ = fileparts(which(bdroot)); ', ...
        'if ~isempty(mDir_), ', ...
        '  dDir_ = fullfile(fileparts(fileparts(fileparts(mDir_))), ''data'', ''SAC_Sim2Real_v2''); ', ...
        '  rDir_ = fullfile(dDir_, ''runs''); ', ...
        '  if exist(rDir_, ''dir'') ~= 7, mkdir(rDir_); end; ', ...
        '  ts_ = datestr(now, ''yyyymmdd_HHMMSS''); ', ...
        '  f1_ = fullfile(dDir_, ''ControlLog_PureSAC_Sim2Real_v2.mat''); ', ...
        '  f2_ = fullfile(dDir_, ''ExperimentalData_PureSAC_Sim2Real_v2.mat''); ', ...
        '  if exist(f1_, ''file'') == 2, copyfile(f1_, fullfile(rDir_, [''ControlLog_PureSAC_Sim2Real_v2_'' ts_ ''.mat''])); end; ', ...
        '  if exist(f2_, ''file'') == 2, copyfile(f2_, fullfile(rDir_, [''ExperimentalData_PureSAC_Sim2Real_v2_'' ts_ ''.mat''])); end; ', ...
        'end; clear mDir_ dDir_ rDir_ ts_ f1_ f2_;' ...
    ];
    set_param(modelName, 'PreLoadFcn', cbCode);
    set_param(modelName, 'InitFcn', cbCode);
    set_param(modelName, 'StopFcn', stopCbCode);

    % Top-level 10 ms real-time hardware timer
    add_block('simulink/User-Defined Functions/S-Function', [modelName '/Start_Hardware_Timer'], ...
        'FunctionName', 'Start', 'Parameters', '1', ...
        'Position', [40, 120, 180, 160]);
    add_block('simulink/Signal Routing/Selector', [modelName '/Enable_Channel_1'], ...
        'InputPortWidth', '18', 'IndexOptions', 'Index vector (dialog)', 'Indices', '1', ...
        'Position', [230, 120, 290, 160]);

    subPath = [modelName '/Control_Loop_10ms'];
    add_block('simulink/Ports & Subsystems/Enabled Subsystem', subPath, ...
        'Position', [360, 175, 580, 275]);
    delete_line(subPath, 'In1/1', 'Out1/1');
    delete_block([subPath '/In1']);
    delete_block([subPath '/Out1']);

    add_line(modelName, 'Start_Hardware_Timer/1', 'Enable_Channel_1/1', 'autorouting', 'on');
    add_line(modelName, 'Enable_Channel_1/1', 'Control_Loop_10ms/Enable', 'autorouting', 'on');

    % Official plant & 10 ms differentiators
    plantDst = [subPath '/被控对象'];
    add_block(plantSrc, plantDst, 'Position', [520, 130, 660, 250]);
    tfBlks = find_system(plantDst, 'BlockType', 'ToFile');
    for k = 1:numel(tfBlks)
        set_param(tfBlks{k}, 'Filename', '../../../data/SAC_Sim2Real_v2/ExperimentalData_PureSAC_Sim2Real_v2.mat');
    end

    add_block(derivSrc, [subPath '/求导_小车速度'],   'Position', [740, 110, 810, 145]);
    add_block(derivSrc, [subPath '/求导_摆杆角速度'], 'Position', [740, 225, 810, 260]);
    add_block('simulink/Sources/Constant', [subPath '/小车期望位移_m'], ...
        'Value', '0.0', 'SampleTime', '0.01', 'Position', [40, 295, 100, 325]);

    ctrlPath = [subPath '/' ctrlBlkName];
    add_block('simulink/User-Defined Functions/MATLAB Function', ctrlPath, ...
        'Position', [190, 115, 390, 325]);
    rt = sfroot;
    ch = rt.find('-isa', 'Stateflow.EMChart', 'Path', ctrlPath);
    assert(~isempty(ch), 'Failed to locate Stateflow.EMChart for %s', ctrlPath);
    ch.Script = ctrlCode;

    add_block('simulink/Sinks/Display', [subPath '/控制加速度_acc'], 'Position', [440, 40, 530, 70]);
    add_block('simulink/Sinks/Display', [subPath '/在线辨识杆长_Lhat_m'], 'Position', [440, 345, 540, 375]);
    add_block('simulink/Sinks/Scope', [subPath '/状态与辨识示波器'], 'NumInputPorts', '4', 'Position', [880, 140, 935, 255]);

    add_line(subPath, '被控对象/1', '求导_小车速度/1', 'autorouting', 'on');
    add_line(subPath, '被控对象/2', '求导_摆杆角速度/1', 'autorouting', 'on');
    add_line(subPath, '被控对象/1', [ctrlBlkName '/1'], 'autorouting', 'on');
    add_line(subPath, '求导_小车速度/1', [ctrlBlkName '/2'], 'autorouting', 'on');
    add_line(subPath, '被控对象/2', [ctrlBlkName '/3'], 'autorouting', 'on');
    add_line(subPath, '求导_摆杆角速度/1', [ctrlBlkName '/4'], 'autorouting', 'on');
    add_line(subPath, '小车期望位移_m/1', [ctrlBlkName '/5'], 'autorouting', 'on');

    add_line(subPath, [ctrlBlkName '/1'], '被控对象/1', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/1'], '控制加速度_acc/1', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/2'], '在线辨识杆长_Lhat_m/1', 'autorouting', 'on');
    add_line(subPath, '被控对象/1', '状态与辨识示波器/1', 'autorouting', 'on');
    add_line(subPath, '被控对象/2', '状态与辨识示波器/2', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/1'], '状态与辨识示波器/3', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/2'], '状态与辨识示波器/4', 'autorouting', 'on');

    % Full-state control logger -> data/SAC_Sim2Real_v2/ControlLog_PureSAC_Sim2Real_v2.mat
    add_block('simulink/Signal Routing/Mux', [subPath '/控制数据打包'], ...
        'Inputs', '6', 'Position', [845, 315, 855, 445]);
    add_block('simulink/Sinks/To File', [subPath '/控制数据保存'], ...
        'Filename', '../../../data/SAC_Sim2Real_v2/ControlLog_PureSAC_Sim2Real_v2.mat', ...
        'MatrixName', 'sac_v2_log', 'SaveFormat', 'Array', 'SampleTime', '0.01', ...
        'Position', [895, 355, 1100, 405]);
    add_line(subPath, '被控对象/1', '控制数据打包/1', 'autorouting', 'on');
    add_line(subPath, '求导_小车速度/1', '控制数据打包/2', 'autorouting', 'on');
    add_line(subPath, '被控对象/2', '控制数据打包/3', 'autorouting', 'on');
    add_line(subPath, '求导_摆杆角速度/1', '控制数据打包/4', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/1'], '控制数据打包/5', 'autorouting', 'on');
    add_line(subPath, [ctrlBlkName '/2'], '控制数据打包/6', 'autorouting', 'on');
    add_line(subPath, '控制数据打包/1', '控制数据保存/1', 'autorouting', 'on');

    nativePath = fullfile(v2Dir, [modelName '.slx']);
    save_system(modelName, nativePath);
    fprintf('Saved native Simulink model: %s\n', nativePath);

    r2017aPath = fullfile(v2Dir, [modelName '_R2017a.slx']);
    Simulink.exportToVersion(modelName, r2017aPath, 'R2017a');
    fprintf('Exported MATLAB R2017a compatible model: %s\n', r2017aPath);
end

function close_all_safely(names)
    for i = 1:numel(names)
        if bdIsLoaded(names{i})
            close_system(names{i}, 0);
        end
    end
end
