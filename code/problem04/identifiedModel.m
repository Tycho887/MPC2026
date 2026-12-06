function fit = identifiedModel(c,records,useToolbox)
% Fit the selected Problem 4 records, also callable before any report run.
if nargin < 3, useToolbox = false; end
s = c.problem_4;
if nargin < 2
    w = experimentNoise(c);
    for j = 1:2
        records{j} = isolatedStep(c,w,j,s.step_scales(s.fit_step_index),s.noise_scales(s.fit_noise_index));
    end
end
fit.A = []; fit.B = []; fit.E = []; fit.C = []; fit.D = zeros(2);
for i = 1:2
    for j = 1:2
        r = records{j};
        order = 1+(i~=j);
        if useToolbox
            t0 = c.problem_2.pump_step_times(1);
            pre = c.t>=t0-s.baseline_window & c.t<t0;
            normalized = (r.y(i,:)'-mean(r.y(i,pre)))/r.amplitude;
            data = iddata(normalized,double(c.t'>=t0),c.t(2)-c.t(1));
            fitted = tfest(data,order,0,tfestOptions('Display','off'));
            channel = tf(fitted.Numerator,fitted.Denominator);
        else
            channel = fitContinuousStepModel(r.elapsed',r.normalized(i,:)',order);
        end
        fit.G(i,j) = channel;
        % Keep the channel states distinct. The upper-tank inflow follows
        % the cross-channel path with the pump's routing fraction removed.
        [num,den] = tfdata(channel,'v');
        order = numel(den)-1;
        % Observer canonical form, as used in Chapter 6.
        A = [-den(2:end)'/den(1), [eye(order-1);zeros(1,order-1)]];
        B = [zeros(order-1,1);num(end)/den(1)];
        C = [1 zeros(1,order-1)];
        idx = size(fit.A,1)+(1:size(A,1));
        fit.A = blkdiag(fit.A,A);
        fit.B(idx,1:2) = 0; fit.B(idx,j) = B;
        fit.E(idx,1:2) = 0;
        if i~=j, fit.E(idx,i) = B/(1-c.p.gamma(j)); end
        fit.C(1:2,idx) = 0; fit.C(i,idx) = C;
    end
end
fit.markov = markovParameters(fit.G,c.problem_2.Ts,c.problem_5.n_markov);
end

function G = fitContinuousStepModel(t_rel, y_step, order)
    % Least-squares continuous-time step response fitting
    if order == 1
        % Model: y(t) = K * (1 - exp(-t / tau))
        theta0 = [mean(y_step(max(1,end-20):end)), 60]; % Initial guess [K, tau]
        obj = @(th) sum((y_step - th(1) * (1 - exp(-max(t_rel, 0) / max(th(2), 1e-2)))).^2);
        opt = optimset('Display', 'off');
        th_est = fminsearch(obj, theta0, opt);
        K = th_est(1);
        tau = max(th_est(2), 1e-2);
        G = tf(K, [tau, 1]);
    else
        % Model: y(t) = K * (1 - (tau1*exp(-t/tau1) - tau2*exp(-t/tau2))/(tau1 - tau2))
        theta0 = [mean(y_step(max(1,end-20):end)), 40, 80]; % Initial guess [K, tau1, tau2]
        obj = @(th) sum((y_step - evalSecondOrderStep(t_rel, th(1), th(2), th(3))).^2);
        opt = optimset('Display', 'off');
        th_est = fminsearch(obj, theta0, opt);
        K = th_est(1);
        tau1 = max(th_est(2), 1e-2);
        tau2 = max(th_est(3), 1e-2);
        G = tf(K, conv([tau1, 1], [tau2, 1]));
    end
end

function y = evalSecondOrderStep(t, K, t1, t2)
    t = max(t, 0);
    t1 = max(t1, 1e-2);
    t2 = max(t2, 1e-2);
    if abs(t1 - t2) < sqrt(eps)*max(t1,t2)
        tau = (t1+t2)/2;
        y = K*(1-(1+t/tau).*exp(-t/tau));
        return
    end
    y = K * (1 - (t1 * exp(-t / t1) - t2 * exp(-t / t2)) / (t1 - t2));
end
