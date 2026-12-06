function reference = levelReference(c)
% Lower-tank setpoints at equilibrium under each Problem 2 pump setting.
reference = zeros(2,numel(c.t));
for k = 1:numel(c.t)
    op = FourTankSystem.steadyState(c.u(:,k),c.op.d,c.p);
    reference(:,k) = op.z;
end
end
