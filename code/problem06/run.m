function run()
% Problem 6. Compare four filter designs against the same observed records.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'common'),fullfile(root,'problem04'),fullfile(root,'problem05'),'-end');
c = experimentConfig();
assert(all(ismember(c.problem_6.bias_times,c.t)), 'Bias steps must lie on sample times.');
analytical = analyticalModel(c); identified = identifiedModel(c);
designs = {analytical,identified}; designNames = {'Analytical','Identified'};
priors = [c.problem_6.mass_prior_sd c.problem_6.identified_prior_sd];
w = experimentNoise(c); N = numel(c.t);
du = c.u-c.op.u;
Ts = c.problem_2.Ts;
linear = discretizeLinearModel(analytical,Ts,'zoh');
scenarios = {'no_steps','with_steps'};
models = {@stochastic_zoh_plant,@stochastic_sde_plant};
kinds = {'held','sde'}; truthNames = {'Linear','Nonlinear'}; modes = {'static','dynamic'};
result = struct(); rows = {};
tail = c.t>=max(c.problem_6.bias_times) & c.t>c.t(end)-c.problem_6.bias_window;

for b = 1:2
    for stepped = 0:1
        bias = stepped*c.problem_6.bias_steps.*(c.t>=c.problem_6.bias_times);
        nonlinear = openLoop(models{b},c,c.u,c.op.d+bias,w);
        % Paired linear truth uses the same held flow or Brownian substeps.
        x = zeros(4,N);
        for k = 1:N-1
            if b==1
                x(:,k+1) = linear.A*x(:,k)+linear.B*du(:,k)+linear.E*(nonlinear.d(:,k)-c.op.d);
            else
                state = x(:,k); dt = c.problem_2.dt_sde;
                for j = 1:c.substeps
                    state = state + dt*(analytical.A*state+analytical.B*du(:,k)+analytical.E*bias(:,k)) ...
                        + analytical.diffusion*sqrt(dt)*w.sde(:,j,k);
                end
                x(:,k+1) = state;
            end
        end
        linearZ = c.op.z+linear.C*x;
        records = {struct('z',linearZ,'y',linearZ+c.problem_2.sensor_sd*w.v),nonlinear};
        for p = 1:2
            plant = truthNames{p};
            record = records{p};
            record.bias = bias;
            for d = 1:2
                [base,aug] = estimatorModel(designs{d},c,kinds{b},priors(d));
                for f = 1:2
                    filters = struct();
                    filters.ordinary = evaluate(base,modes{f},record,c,du,tail);
                    if stepped
                        filters.augmented = evaluate(aug,modes{f},record,c,du,tail);
                        previous = result.(kinds{b}).no_steps.(plant).(designNames{d}).(modes{f});
                        rows(end+1,:) = {designNames{d},kinds{b},plant,modes{f}, ...
                            previous.ordinary.rmse,filters.ordinary.bias,filters.augmented.bias};
                    end
                    record.(designNames{d}).(modes{f}) = filters;

                end
            end
            result.(kinds{b}).(scenarios{stepped+1}).(plant) = record;
        end
    end
end
fig = ExperimentReport.newFigure('Position',[100 100 940 560]);
layout = tiledlayout(fig,2,2,'TileSpacing','compact');
for i = 1:2
    ax = nexttile(layout,i); hold(ax,'on');
    r = result.held.with_steps.Nonlinear;
    plot(ax,c.t,r.z(i,:),'k','LineWidth',1.3,'DisplayName','Nonlinear truth');
    for a = 1:2
        variants = {'ordinary','augmented'};
        est = r.Analytical.static.(variants{a});
        labels = {'Ordinary filter','Augmented filter'};
        plot(ax,c.t,c.op.z(i)+est.zPred(i,:),'DisplayName',labels{a});
    end
    grid(ax,'on'); ylabel(ax,sprintf('h_%d (cm)',i)); legend(ax,'Location','best');
    ax = nexttile(layout,2+i); hold(ax,'on');
    stairs(ax,c.t,r.bias(i,:),'k','LineWidth',1.3,'DisplayName','True bias');
    for f = 1:2
        est = r.Analytical.(modes{f}).augmented;
        plot(ax,c.t,est.xFilt(end-2+i,:),'DisplayName',modes{f});
    end
    grid(ax,'on'); ylabel(ax,sprintf('F_%d bias (cm^3/s)',i+2)); xlabel(ax,'Time (s)');
    legend(ax,'Location','best');
end
ExperimentReport.publish(6,c,result,fig,{'filter_comparison'},ExperimentReport.table( ...
    {'Design','Noise','Plant','Filter','RMSE','Bias','Aug. bias'},rows));
end

function est = evaluate(model,mode,record,c,du,tail)
[est,gain] = problem06Filter(model,mode,record.y-c.op.z,du);
est.rmse = sqrt(mean((c.op.z+est.zFilt-record.z).^2,2));
est.bias = mean(c.op.z+est.zPred(:,tail)-record.z(:,tail),2);
est.lastGain = gain.finalGain;
end
