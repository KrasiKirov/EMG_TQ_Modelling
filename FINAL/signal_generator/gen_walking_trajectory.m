function [walk_signal]=gen_walking_trajectory(ROM_low,ROM_high,cycle_duration,duration)

fs=1000;
amp_0=load('walk_amp_interpolated.mat','walk_amp_interpolated');
amp_0=pi/180*amp_0.walk_amp_interpolated;
no_cycle=ceil(duration/cycle_duration);
no_sample_per_cycle=cycle_duration.*fs;

%amp_0=resample(amp_0,no_sample_per_cycle,size(amp_0,2));

amp_1=repmat(amp_0,1,no_cycle);
amp_1=resample(amp_1,no_sample_per_cycle.*no_cycle,size(amp_1,2));

trimmed_amp=amp_1(1:round(fs*duration));

%duration_new=size(amp_1,2)/fs;

time=(0:1/fs:duration-1/fs);

% scaling

ROM_low;
ROM_high;
% positive half scaled to ROM_high, negative half to ROM_low
% (vectorised: the old loop recomputed max/min every sample, O(N^2))
f=zeros(1,size(trimmed_amp,2));
pos=trimmed_amp>0;
f(pos)=trimmed_amp(pos)*ROM_high/max(trimmed_amp);
f(~pos)=trimmed_amp(~pos)*ROM_low/min(trimmed_amp);

amp=f;
walk_signal=[time;amp];





