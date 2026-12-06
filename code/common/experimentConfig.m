function c = experimentConfig()
% Read the same YAML used by the report. MATLAB vectors are column vectors.
reader = fullfile(fileparts(mfilename('fullpath')),'experiment_config.rb');
[status, data] = system(sprintf('ruby -W0 "%s"',reader));
assert(status == 0,'Cannot read experiments.yaml: %s',data);
c = jsondecode(data);
c.p = c.fourtank_constants;
c.op = FourTankSystem.steadyState(c.p.steady_state.u_bar,c.p.steady_state.d_bar,c.p);
s = c.problem_2;
c.t = 0:s.Ts:s.t_end;
c.substeps = round(s.Ts/s.dt_sde);
assert(abs(c.substeps*s.dt_sde-s.Ts)<1e-10 && c.t(end)==s.t_end, ...
    'The integration, measurement and final times must share a grid.');
assert(all(ismember(s.pump_step_times,c.t)), ...
    'Pump events must lie on sample times.');
c.u = c.op.u .* (1 + (s.pump_step_percent/100)*(c.t >= s.pump_step_times));
end
