function run()
% Problem 2. Compare the three nonlinear plants on one open-loop experiment.
addpath(fullfile(fileparts(mfilename('fullpath')),'..','common'),'-end');
c = experimentConfig();
w = experimentNoise(c);
plants = {@deterministic_plant,@stochastic_zoh_plant,@stochastic_sde_plant};
names = {'Deterministic','Held disturbance','SDE'};
d = repmat(c.op.d,1,numel(c.t));
result = struct();
for j = 1:numel(plants)
    result.runs{j} = openLoop(plants{j},c,c.u,d,w);
end

fig = ExperimentReport.newFigure('Position',[100 100 990 780]);
layout = tiledlayout(fig,4,2,'TileSpacing','compact','Padding','compact');
colors = lines(3);
for i = 1:2
    ax = nexttile(layout,i);
    stairs(ax,c.t,c.u(i,:)); ylabel(ax,sprintf('F_%d (cm^3/s)',i)); grid(ax,'on');
    ax = nexttile(layout,2+i); hold(ax,'on');
    for j = 1:3
        stairs(ax,c.t,[result.runs{j}.d(i,:) result.runs{j}.d(i,end)],'Color',colors(j,:));
    end
    ylabel(ax,sprintf('Mean F_%d (cm^3/s)',2+i)); grid(ax,'on');
    ax = nexttile(layout,4+i); hold(ax,'on');
    for j = 1:3
        plot(ax,c.t,result.runs{j}.x(2+i,:),'Color',colors(j,:));
    end
    ylabel(ax,sprintf('m_%d (g)',i+2)); grid(ax,'on');
    ax = nexttile(layout,6+i); hold(ax,'on');
    for j = 1:3
        plot(ax,c.t,result.runs{j}.z(i,:),'Color',colors(j,:),'DisplayName',names{j});
    end
    plot(ax,c.t,result.runs{2}.y(i,:),'.','Color',[.65 .65 .65],'DisplayName','Held measurements');
    ylabel(ax,sprintf('h_%d (cm)',i)); xlabel(ax,'Time (s)'); grid(ax,'on');
    levels = ylim(ax); yyaxis(ax,'right');
    ylim(ax,levels*c.p.rho*c.p.A(i)); ylabel(ax,sprintf('m_%d (g)',i));
end
lg = legend(ax,'Orientation','horizontal'); lg.Layout.Tile = 'south';
rows = [num2cell((1:4)'),num2cell(c.op.x),num2cell(c.op.h)];
ExperimentReport.publish(2,c,result,fig,{'plant_response'},ExperimentReport.table({'Tank','$m_s$ (g)','$h_s$ (cm)'},rows));
end
