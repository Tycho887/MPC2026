function [x,y,z] = linear_sde_plant(x,u,d,c,w,v)
% Linear SDE about the Problem 2 equilibrium. x is a mass deviation [g].
% u and d are absolute flows. Columns may represent paired experiments.
m = c.linear;
dt = c.problem_2.dt_sde;
forcing = m.B*(u-c.op.u) + m.E*(d-c.op.d);
diffusion = m.E*c.problem_2.diffusion*sqrt(dt);
for j = 1:c.substeps
    x = x + dt*(m.A*x + forcing) + diffusion*w(:,j);
end
z = c.op.z + m.C*x;
y = z + c.problem_2.sensor_sd*v;
end
