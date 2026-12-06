function [base,aug,m] = estimatorModel(model,c,kind,prior)
% Problem 6. Put process covariance in the model's own state coordinates.
Ts = c.problem_2.Ts;
m = discretizeLinearModel(model,Ts,'zoh');
n = size(m.A,1);
if strcmp(kind,'held')
    G = m.E;
    Q = c.problem_2.held_flow_sd^2 * eye(2);
else
    G = eye(n);
    Q = sampledDiffusion(model.A,model.E*c.problem_2.diffusion,Ts);
end
base = struct('A',m.A,'B',m.B,'C',m.C,'D',m.D,'G',G,'Q',Q, ...
    'R',eye(2)*c.problem_2.sensor_sd^2,'P0',eye(n)*prior^2,'x0',zeros(n,1),'Ts',Ts);
aug = base;
aug.A = [m.A m.E; zeros(2,n) eye(2)];
aug.B = [m.B; zeros(2)]; aug.C = [m.C zeros(2)];
aug.G = blkdiag(G,eye(2));
aug.Q = blkdiag(Q,eye(2)*c.problem_6.bias_walk_sd^2);
aug.P0 = blkdiag(base.P0,eye(2)*c.problem_6.bias_prior_sd^2);
aug.x0 = zeros(n+2,1);
end
