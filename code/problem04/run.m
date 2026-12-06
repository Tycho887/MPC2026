function run()
% Problem 4. Change one pump at a time about the Problem 2 equilibrium.
addpath(fullfile(fileparts(mfilename('fullpath')),'..','common'),'-end');
c = experimentConfig(); w = experimentNoise(c);
s = c.problem_4;
scales = [0;s.noise_scales];
result = struct();
for j = 1:2
    for a = 1:numel(s.step_scales)
        for b = 1:numel(scales)
            result.steps{j,a,b} = isolatedStep(c,w,j,s.step_scales(a),scales(b));
        end
    end
    selected{j} = result.steps{j,s.fit_step_index,1+s.fit_noise_index};
end
fit = identifiedModel(c,selected);
result.fit = fit;
fig(1) = ExperimentReport.newFigure('Position',[100 100 1040 840]);
layout = tiledlayout(fig(1),numel(scales),4,'TileSpacing','compact','Padding','compact');
for b = 1:numel(scales)
    for j = 1:2
        for i = 1:2
            ax = nexttile(layout); hold(ax,'on');
            for a = 1:numel(s.step_scales)
                r = result.steps{j,a,b};
                plot(ax,r.elapsed,r.normalized(i,:),'DisplayName', ...
                    sprintf('%g%%',c.problem_2.pump_step_percent*s.step_scales(a)));
            end
            grid(ax,'on');
            if b==1, title(ax,sprintf('F_%d to h_%d',j,i)); end
            if j==1 && i==1, ylabel(ax,sprintf('Noise %g\\times',scales(b))); end
            if b==numel(scales), xlabel(ax,'Time since step (s)'); end
        end
    end
end
title(layout,'Normalized response (cm per cm^3/s)');
lg = legend(ax,'Orientation','horizontal'); lg.Layout.Tile = 'south';

fig(2) = ExperimentReport.newFigure('Position',[120 120 920 580]);
fig(3) = ExperimentReport.newFigure('Position',[140 140 850 520]);
validation = tiledlayout(fig(2),2,2,'TileSpacing','compact');
coefficients = tiledlayout(fig(3),2,2,'TileSpacing','compact');
rows = {};
for i = 1:2
    for j = 1:2
        ax = nexttile(validation); hold(ax,'on');
        for a = 1:numel(s.step_scales)
            r = result.steps{j,a,1};
            prediction = step(fit.G(i,j),r.elapsed);
            rmse = sqrt(mean((r.amplitude*(prediction'-r.normalized(i,:))).^2));
            result.rmse(i,j,a) = rmse;
            plot(ax,r.elapsed,r.normalized(i,:),'DisplayName', ...
                sprintf('Det. %g%%',c.problem_2.pump_step_percent*s.step_scales(a)));
        end
        plot(ax,r.elapsed,prediction,'k--','LineWidth',1.5,'DisplayName','Fit');
        title(ax,sprintf('F_%d to h_%d',j,i)); grid(ax,'on'); xlabel(ax,'Time since step (s)');
        rows(end+1,:) = {sprintf('%d to %d',j,i),dcgain(fit.G(i,j)), ...
            sort(-1./pole(fit.G(i,j))),squeeze(result.rmse(i,j,:))};
        ah = nexttile(coefficients);
        stem(ah,fit.markov.t,squeeze(fit.markov.H(i,j,:)),'.');
        title(ah,sprintf('F_%d to h_%d',j,i)); xlabel(ah,'Lag (s)'); grid(ah,'on');
    end
end
title(validation,'Normalized response (cm per cm^3/s)');
title(coefficients,'Discrete impulse coefficients (cm per cm^3/s)');
lg = legend(ax,'Orientation','horizontal'); lg.Layout.Tile = 'south';
ExperimentReport.publish(4,c,result,fig,{'normalized','fit_validation','impulse'}, ...
    ExperimentReport.table({'Pump to tank','Gain','Pole times (s)','Step RMSEs (cm)'},rows));
end
