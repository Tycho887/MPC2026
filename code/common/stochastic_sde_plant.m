function [x,y,z,flow] = stochastic_sde_plant(x,u,d,c,w,v)
% Unit normals in w give Brownian volume increments over the substeps.
dt = c.problem_2.dt_sde;
volume = c.problem_2.diffusion*sqrt(dt)*w;
inflow = FourTankSystem.diffusion(c.p,[1;1]);
for j = 1:c.substeps
    drift = FourTankSystem.drift(0,x,u,d,c.p);
    x = max(0,x + dt*drift + inflow*volume(:,j));
end
z = FourTankSystem.output(x,c.p);
y = FourTankSystem.sensor(x,c.p,c.problem_2.sensor_sd*v);
flow = d + sum(volume,2)/c.problem_2.Ts;  % interval-average equivalent flow
end
