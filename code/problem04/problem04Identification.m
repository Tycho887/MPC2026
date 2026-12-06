function [result,figures] = problem04Identification(backend)
% Compatibility interface for fitting the configured Problem 4 pump records.
if nargin < 1, backend = 'auto'; end
available = exist('tfest','file') && license('test','Identification_Toolbox');
if strcmp(backend,'auto')
    if available, backend = 'toolbox'; else, backend = 'least_squares'; end
end
backend = validatestring(backend,{'toolbox','least_squares'});
c = experimentConfig(); w = experimentNoise(c); s = c.problem_4;
for j = 1:2
    records{j} = isolatedStep(c,w,j,s.step_scales(s.fit_step_index),s.noise_scales(s.fit_noise_index));
end
result = identifiedModel(c,records,strcmp(backend,'toolbox'));
result.backend = backend; result.p = c.p; result.op = c.op;
result.stepTime = c.problem_2.pump_step_times(1);
result.fraction = c.problem_2.pump_step_percent*s.step_scales(s.fit_step_index)/100;
result.modelOrders = [1 2;2 1]; result.experiments = records;
figures = gobjects(0);
if nargout>1, figures = ExperimentReport.newFigure(); end
for i = 1:2
    for j = 1:2
        r = records{j};
        result.channels{i,j} = result.G(i,j);
        pre = c.t>=result.stepTime-s.baseline_window & c.t<result.stepTime;
        baseline = mean(r.y(i,pre));
        measured = (r.y(i,:)'-baseline)/r.amplitude;
        model = lsim(result.G(i,j),double(c.t>=result.stepTime),c.t);
        result.normalized{i,j} = struct('t',c.t','true',(r.z(i,:)'-c.op.z(i))/r.amplitude, ...
            'measured',measured,'identificationTime',c.t','identificationOutput',measured, ...
            'sampleTime',c.problem_2.Ts,'identificationSampleTime',c.problem_2.Ts, ...
            'baseline',baseline,'inputStep',r.amplitude,'model',model);
        if nargout>1
            subplot(2,2,(i-1)*2+j); plot(c.t,measured,'.',c.t,model);
            title(sprintf('F_%d to h_%d',j,i)); xlabel('Time (s)'); grid on;
        end
    end
end
end
