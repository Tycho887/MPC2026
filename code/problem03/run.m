function run()
% Problem 3. Close the loop on the held-disturbance plant from Problem 2.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'common'),fullfile(root,'problem05'),'-end');
c = experimentConfig();
w = experimentNoise(c);
model = analyticalModel(c);
W = dcgain(model.G) \ eye(2);
effective = minreal(model.G*W,1e-8);
N = numel(c.t);
reference = zeros(2,N);
for k = 1:N
    op = FourTankSystem.steadyState(c.u(:,k),c.op.d,c.p);
    reference(:,k) = op.z;
end
baseline = openLoop(@stochastic_zoh_plant,c,c.u,repmat(c.op.d,1,N),w);
types = c.problem_3.controllers;
result = struct('reference',reference,'baseline',baseline,'W',W);
rows = cell(0,6);
for j = 1:numel(types)
    for i = 1:2
        controller = pidtune(effective(i,i),types{j},c.problem_3.crossover, ...
            pidtuneOptions('DesignFocus','reference-tracking'));
        K{i} = ss(c2d(controller,c.problem_2.Ts,'tustin'));
        rows(end+1,:) = {types{j},i,controller.Kp,controller.Ki,controller.Kd,controller.Tf};
        xc{i} = zeros(size(K{i}.A,1),1);
    end
    x = zeros(4,N); x(:,1) = c.op.x;
    y = zeros(2,N); y(:,1) = baseline.y(:,1);
    u = zeros(2,N-1);
    for k = 1:N-1
        error = reference(:,k)-y(:,k);
        for i = 1:2
            virtual(i,1) = K{i}.C*xc{i} + K{i}.D*error(i);
            xc{i} = K{i}.A*xc{i} + K{i}.B*error(i);
        end
        u(:,k) = min(c.p.u_max,max(c.p.u_min,c.op.u + W*virtual));
        [x(:,k+1),y(:,k+1)] = stochastic_zoh_plant(x(:,k),u(:,k),c.op.d,c,w.held(:,k),w.v(:,k+1));
    end
    result.(types{j}) = struct('x',x,'y',y,'z',FourTankSystem.output(x,c.p),'u',u,'K',{K});
end

fig = ExperimentReport.newFigure('Position',[100 100 940 560]);
layout = tiledlayout(fig,2,2,'TileSpacing','compact');
for i = 1:2
    ax = nexttile(layout,i); hold(ax,'on');
    plot(ax,c.t,reference(i,:)-baseline.z(i,:),'k--','DisplayName','Open loop');
    for j = 1:numel(types)
        plot(ax,c.t,reference(i,:)-result.(types{j}).z(i,:),'DisplayName',types{j});
    end
    ylabel(ax,sprintf('r_%d - h_%d (cm)',i,i)); grid(ax,'on');
    ax = nexttile(layout,2+i); hold(ax,'on');
    stairs(ax,c.t,c.u(i,:),'k--','DisplayName','Open loop');
    for j = 1:numel(types)
        stairs(ax,c.t,[result.(types{j}).u(i,:) result.(types{j}).u(i,end)],'DisplayName',types{j});
    end
    ylabel(ax,sprintf('F_%d (cm^3/s)',i)); xlabel(ax,'Time (s)'); grid(ax,'on');
end
lg = legend(ax,'Orientation','horizontal'); lg.Layout.Tile = 'south';
ExperimentReport.publish(3,c,result,fig,{'feedback'},ExperimentReport.table({'Type','Loop','$K_p$','$K_i$','$K_d$','$T_f$ (s)'},rows));
end
