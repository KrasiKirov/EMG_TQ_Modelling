% close all

%% Code to read MVC and passive torque data
new_data_2026 = true;

% -0.7000   -0.5857   -0.4714   -0.3571   -0.2429   -0.1286   -0.0143    0.1000

trialNo = 18; %0;
if new_data_2026
    % fileName = 'KDN_091126.flb';
    fileName = 'OH_101126.flb';
    filePath = 'G:\Users\ECSE2026\github_repos\FINAL\Data\';
    % EMG indices: EMG label in GUI, EMG wireless id, data vector index:
    % LG, 1, 6; TA, 2, 3; MG, 3, 4; Sol, 4, 5
    gl_indx = 6;
    gm_indx = 4;
    sol_indx = 5;
    ta_indx = 3;

%     gl_indx = 3;
%     gm_indx = 5;
%     sol_indx = 6;
%     ta_indx = 4;
    
else
    fileName = 'ET_250425.flb'; %'HM_110425.flb'; %'CH_151224.flb'; 'AG_070225.flb';
    filePath = 'G:\Users\Ehsan\Data\'; 
    % EMG indices: As I had in the code as legacy
    gl_indx = 3;
    gm_indx = 5;
    sol_indx = 6;
    ta_indx = 4;
end

set(0,'DefaultFigureWindowStyle','docked')

POS = 1;
TQ = 2;
Ts = 0.001;

trial_duration = 30;  %90;

t1 = 0; n1 = fix(t1/Ts + 1);
t2 = trial_duration-Ts; n2 = fix(t2/Ts);

data = flb2mat([filePath,fileName],'read_all'); clc;

mean_tq = mean(data{1,trialNo}(n1:n2,TQ)).dataSet;
disp(['Mean Passive TQ = ', num2str(mean_tq), 'Nm'])

init_tq = data{1,trialNo}(1,TQ).dataSet;
disp(['Initial TQ = ', num2str(init_tq), 'Nm'])

figure; plot(data{1,trialNo}(n1:n2,TQ)); ylabel('Torque (Nm)'); grid on
title(['Mean Passive TQ = ', num2str(mean_tq), 'Nm. ', 'Initial TQ = ', num2str(init_tq), 'Nm.'])

disp(data{1,trialNo}.comment)

mvc_tq = min(data{1,trialNo}(:,TQ)).dataSet;
disp(['MVC TQ = ', num2str(mvc_tq), 'Nm'])

figure; 
% subplot(5,1,1); plot(data{1,trialNo}(n1:n2,TQ)); ylabel('Torque (Nm)'); grid on
% % subplot(5,1,2); plot(data{1,trialNo}(n1:n2,3)); ylabel('GL (mV)'); grid on;
% % subplot(5,1,3); plot(data{1,trialNo}(n1:n2,5)); ylabel('GM (mV)'); grid on;
% % subplot(5,1,4); plot(data{1,trialNo}(n1:n2,6)); ylabel('Sol (mV)'); grid on;
% % subplot(5,1,5); plot(data{1,trialNo}(n1:n2,4)); ylabel('TA (mV)'); grid on;
% subplot(5,1,2); plot(data{1,trialNo}(n1:n2,gl_indx)); ylabel('GL (mV)'); grid on;
% subplot(5,1,3); plot(data{1,trialNo}(n1:n2,gm_indx)); ylabel('GM (mV)'); grid on;
% subplot(5,1,4); plot(data{1,trialNo}(n1:n2,sol_indx)); ylabel('Sol (mV)'); grid on;
% subplot(5,1,5); plot(data{1,trialNo}(n1:n2,ta_indx)); ylabel('TA (mV)'); grid on;

subplot(6,1,1); plot(data{1,trialNo}(n1:n2,POS)); ylabel('Position (rad)'); grid on
subplot(6,1,2); plot(data{1,trialNo}(n1:n2,TQ)); ylabel('Torque (Nm)'); grid on
subplot(6,1,3); plot(data{1,trialNo}(n1:n2,gl_indx)); ylabel('GL (mV)'); grid on;
subplot(6,1,4); plot(data{1,trialNo}(n1:n2,gm_indx)); ylabel('GM (mV)'); grid on;
subplot(6,1,5); plot(data{1,trialNo}(n1:n2,sol_indx)); ylabel('Sol (mV)'); grid on;
subplot(6,1,6); plot(data{1,trialNo}(n1:n2,ta_indx)); ylabel('TA (mV)'); grid on;

xAxisPanZoom