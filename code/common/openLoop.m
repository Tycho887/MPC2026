function r = openLoop(plant,c,u,d,w)
% Inputs have one column per sample. Interval k ends at observed sample k+1.
N = numel(c.t);
r = struct('t',c.t,'u',u,'d',zeros(2,N-1),'x',zeros(4,N),'y',zeros(2,N));
r.x(:,1) = c.op.x;
r.y(:,1) = c.op.z;
if ~isequal(plant,@deterministic_plant)
    r.y(:,1) = r.y(:,1) + c.problem_2.sensor_sd*w.v(:,1);
end
for k = 1:N-1
    process = w.held(:,k);
    if isequal(plant,@stochastic_sde_plant), process = w.sde(:,:,k); end
    [r.x(:,k+1),r.y(:,k+1),~,r.d(:,k)] = plant( ...
        r.x(:,k),u(:,k),d(:,k),c,process,w.v(:,k+1));
end
r.z = FourTankSystem.output(r.x,c.p);
end
