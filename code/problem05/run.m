function run()
% Problem 5. Compare the analytical linearization with the Problem 4 fit.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'common'),fullfile(root,'problem04'),'-end');
c = experimentConfig();
model = analyticalModel(c);
fit = identifiedModel(c);
Ts = c.problem_2.Ts;
m = discretizeLinearModel(model,Ts,'zoh');
check = discretizeLinearModel(model,Ts,'expm');
result = struct('continuous',model,'discrete',m,'identified',fit);
result.Qdet = zeros(4);
result.Qheld = (c.problem_2.held_flow_sd^2)*(m.E*m.E');
result.Qsde = sampledDiffusion(model.A,model.diffusion,Ts);
H = markovParameters(ss(m.A,m.B,m.C,m.D,Ts),Ts,c.problem_5.n_markov);
result.markov = H;
result.zohError = norm([m.A m.B m.E]-[check.A check.B check.E],inf);
assert(result.zohError<1e-10,'ZOH discretizations disagree');

fig = ExperimentReport.newFigure('Position',[100 100 900 560]);
layout = tiledlayout(fig,2,2,'TileSpacing','compact');
rows = {};
for i = 1:2
    for j = 1:2
        ax = nexttile(layout); hold(ax,'on');
        plot(ax,H.t,squeeze(H.H(i,j,:)),'LineWidth',1.4,'DisplayName','Analytical');
        plot(ax,H.t,squeeze(fit.markov.H(i,j,:)),'--','LineWidth',1.4,'DisplayName','Identified');
        title(ax,sprintf('F_%d to h_%d',j,i)); grid(ax,'on'); xlabel(ax,'Lag (s)');
        rows(end+1,:) = {sprintf('%d to %d',j,i),dcgain(model.G(i,j)),dcgain(fit.G(i,j)), ...
            sort(-1./pole(model.G(i,j))),sort(-1./pole(fit.G(i,j)))};
    end
end
title(layout,'Discrete impulse coefficients (cm per cm^3/s)');
lg = legend(ax,'Orientation','horizontal'); lg.Layout.Tile = 'south';
ExperimentReport.publish(5,c,result,fig,{'model_comparison'}, ...
    ExperimentReport.table({'Pump to tank','$K$ analytical','$K$ fitted','$T$ analytical (s)','$T$ fitted (s)'},rows));
end
