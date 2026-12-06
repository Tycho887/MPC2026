function [x,y,z,flow] = deterministic_plant(x,u,d,c,~,~)
% Advance one sample from physical masses [g] with held flows [cm^3/s].
[~,states] = FourTankSystem.integrate([0 c.problem_2.Ts],x,u,d,c.p,'ode45');
x = states(:,end);
z = FourTankSystem.output(x,c.p);
y = z;
flow = d;
end
