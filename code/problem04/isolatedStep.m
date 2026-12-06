function r = isolatedStep(c,w,pump,stepScale,noiseScale)
% Isolate one pump at the first excitation time, allowing the full settling record.
t0 = c.problem_2.pump_step_times(1);
amplitude = c.op.u(pump)*c.problem_2.pump_step_percent/100*stepScale;
u = repmat(c.op.u,1,numel(c.t));
u(pump,c.t>=t0) = u(pump,c.t>=t0) + amplitude;
plant = @deterministic_plant;
if noiseScale > 0, plant = @stochastic_sde_plant; end
c.problem_2.sensor_sd = noiseScale*c.problem_2.sensor_sd;
c.problem_2.diffusion = noiseScale*c.problem_2.diffusion;
r = openLoop(plant,c,u,repmat(c.op.d,1,numel(c.t)),w);
pre = c.t>=t0-c.problem_4.baseline_window & c.t<t0;
post = c.t>=t0;
r.amplitude = amplitude;
r.elapsed = c.t(post)-t0;
r.normalized = (r.y(:,post)-mean(r.y(:,pre),2))/amplitude;
end
