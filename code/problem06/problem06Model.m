function model = problem06Model(config)
%PROBLEM06MODEL Discrete linear four-tank model for Problems 6.2 and 6.3.
% Returns the 4-state mass-deviation model and the 6-state disturbance-
% augmented model used by the offset-free filter.
%
%   model.base      A,B,G,C,D,Q,R,x0,P0,Ts  (4 states)
%   model.augmented A,B,G,C,D,Q,R,x0,P0,Ts  (6 states: masses + F3,F4)
%
% All states and inputs are deviations from the Problem 5 operating point.
% The process noise enters through the physical disturbance matrix E.

if nargin < 1 || isempty(config)
    config = struct();
end
c = experimentConfig();
config = localDefault(config,'Ts',c.problem_2.Ts);
config = localDefault(config,'u0',c.op.u);
config = localDefault(config,'d0',c.op.d);
config = localDefault(config,'sigmaF',c.problem_2.held_flow_sd);
config = localDefault(config,'sigmaV',c.problem_2.sensor_sd);
config = localDefault(config,'sigmaB',c.problem_6.bias_walk_sd);
config = localDefault(config,'P0',c.problem_6.mass_prior_sd^2*eye(4));
config = localDefault(config,'P0b',c.problem_6.bias_prior_sd^2*eye(2));

p = c.p;
op = FourTankSystem.steadyState(config.u0,config.d0,p);
continuous = FourTankSystem.linearize(op,p);
% Preserve the legacy parameter interface while using the chapter's filter models.
c.problem_2.Ts = config.Ts;
c.problem_2.held_flow_sd = config.sigmaF;
c.problem_2.sensor_sd = config.sigmaV;
c.problem_6.bias_walk_sd = config.sigmaB;
[base,augmented,discrete] = estimatorModel(continuous,c,'held',c.problem_6.mass_prior_sd);
base.P0 = config.P0;
augmented.P0 = blkdiag(config.P0,config.P0b);

model = struct();
model.p = p;
model.op = op;
model.continuous = continuous;
model.discrete = discrete;
model.config = config;
model.base = base;
model.augmented = augmented;
model.stateNames = {'m1','m2','m3','m4'};
model.augmentedStateNames = {'m1','m2','m3','m4','F3','F4'};

assert(rank(obsv(base.A,base.C)) == size(base.A,1), ...
    'The 4-state mass model is not observable from the lower-tank levels.');
assert(rank(obsv(augmented.A,augmented.C)) == size(augmented.A,1), ...
    'The disturbance-augmented model is not observable from the lower-tank levels.');
end

function s = localDefault(s,name,value)
if ~isfield(s,name) || isempty(s.(name))
    s.(name) = value;
end
end
