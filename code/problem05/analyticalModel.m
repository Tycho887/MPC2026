function model = analyticalModel(c)
% Problem 5. All three plants share the drift linearized at the mean flows.
model = FourTankSystem.linearize(c.op,c.p);
[~,model.G] = FourTankSystem.transferFunctions(model);
model.disturbanceTF = minreal(tf(ss(model.A,model.E,model.C,model.D)),1e-8);
model.diffusion = model.E*c.problem_2.diffusion;
end
