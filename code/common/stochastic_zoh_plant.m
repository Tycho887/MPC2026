function [x,y,z,flow] = stochastic_zoh_plant(x,u,d,c,w,v)
% One independent standard-normal draw per upper tank and hold interval.
flow = d + c.problem_2.held_flow_sd*w;
[x,~,z] = deterministic_plant(x,u,flow,c,[],[]);
y = FourTankSystem.sensor(x,c.p,c.problem_2.sensor_sd*v);
end
