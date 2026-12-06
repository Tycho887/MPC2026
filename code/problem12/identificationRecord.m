function data = identificationRecord(u,seed)
% Actual nonlinear SDE at nominal mean inflows for the known pump sequence.
c = experimentConfig();
c.t = (0:size(u,2))*c.problem_2.Ts;
c.problem_2.seed = seed;
d = repmat(c.op.d,1,size(u,2));
data = openLoop(@stochastic_sde_plant,c,u,d,experimentNoise(c));
end
