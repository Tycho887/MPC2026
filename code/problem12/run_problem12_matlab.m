function result = run_problem12_matlab(outputFolder)
%RUN_PROBLEM12_MATLAB Modified four-tank Problem 12 with MATLAB + CasADi.
%   result = run_problem12_matlab('problem12_matlab_results')
%
%   12.1 continuous-discrete SDE, 12.2 augmented CD-EKF,
%   12.3 prediction-error identification, 12.4 bound-constrained NMPC,
%   12.5 stochastic closed loop, 12.6 matched linear MPC reproduction.
%
%   Install CasADi's MATLAB binary and add its ROOT folder to the path first.
%   No MATLAB Control System or Optimization Toolbox is required.
%   The linear controller below reproduces the earlier report settings;
%   compare against your actual Problem 11 run before handing in the report.

    if nargin < 1
        outputFolder = 'problem12_matlab_results';
    end
    if ~exist(outputFolder, 'dir')
        mkdir(outputFolder);
    end
    try
        casadi.MX.sym('installation_check');
    catch
        error(['CasADi is not on the MATLAB path. Run addpath on the ' ...
               'extracted casadi-*-windows64-matlab2018b folder.']);
    end

    p = parameters();
    model = makeCasadiModel(p);
    assert(norm(massDriftNumeric(p.m0,p.u0,p.d0,p.a0,p)) < 1e-8);

    % Part 12.2. Test the six-state CD-EKF on a noisy open-loop experiment.
    ekfData = simulateOpenLoop(181, 2026, true, true, p);
    ekf = runEkf(ekfData, model, p, p.a0, true, false);
    ekfRMSE = sqrt(mean((ekf.posterior - ekfData.x/(p.rho*p.A)).^2, 1));
    plotEKF(ekfData, ekf, p, fullfile(outputFolder,'ekf.png'));

    % Part 12.3. No deterministic disturbance steps in the fitting data.
    train = simulateOpenLoop(181, 12, true, false, p);
    validation = simulateOpenLoop(181, 120, true, false, p);
    [aFit, pemObjective] = fitOutletAreas(train, model, p);
    truePred = runEkf(validation, model, p, p.a0, false, true);
    fitPred = runEkf(validation, model, p, aFit, false, true);
    trueOneStep = sqrt(mean((truePred.prior - validation.x(:,1:2)/(p.rho*p.A)).^2,1));
    fitOneStep = sqrt(mean((fitPred.prior - validation.x(:,1:2)/(p.rho*p.A)).^2,1));
    plotValidation(validation,truePred,fitPred,p,fullfile(outputFolder,'pem_validation.png'));

    % Parts 12.4-12.6. The same random increments drive both plant runs.
    loops = closedLoopComparison(aFit, model, p, 201, 8001);
    plotClosedLoop(loops, fullfile(outputFolder,'closed_loop.png'));

    result.parameters = p;
    result.identifiedOutletAreas = aFit;
    result.areaRelativeErrorPercent = 100*(aFit./p.a0-1);
    result.pemObjective = pemObjective; % Omits the constant ny*log(2*pi)/2.
    result.ekfHeightRMSE_cm = ekfRMSE;
    result.validationOneStepTrue_cm = trueOneStep;
    result.validationOneStepFitted_cm = fitOneStep;
    result.closedLoop = loops;
    save(fullfile(outputFolder,'problem12_results.mat'),'result');

    fprintf('\nEstimated a1...a4 (cm^2): %s\n',mat2str(aFit',5));
    fprintf('Relative errors (%%): %s\n',mat2str(result.areaRelativeErrorPercent',3));
    fprintf('EKF height RMSE (cm): %s\n',mat2str(ekfRMSE,3));
    fprintf('Validation one-step RMSE, true areas (cm): %s\n',mat2str(trueOneStep,3));
    fprintf('Validation one-step RMSE, fitted areas (cm): %s\n',mat2str(fitOneStep,3));
    fprintf('NMPC tracking RMSE (cm): %s\n',mat2str(loops.nmpc.metrics.rmse_cm,3));
    fprintf('Linear tracking RMSE (cm): %s\n',mat2str(loops.linear.metrics.rmse_cm,3));
    fprintf('Figures and MAT data: %s\n',outputFolder);
end

function p = parameters()
    p.A = 380.1327;                 % cm^2, each tank
    p.a0 = 1.2272*ones(4,1);     % cm^2, true outlet areas
    p.g = 981;                    % cm/s^2
    p.rho = 1;                    % g/cm^3
    p.gamma1 = 0.6;
    p.gamma2 = 0.7;
    p.Ts = 5;                     % seconds
    p.N = 20;                     % 100-s MPC horizon
    p.sigmaFlow = 5;              % cm^3/sqrt(s), process diffusion
    p.sigmaY = 0.5;               % cm, sensor standard deviation
    p.sigmaBias = 2/sqrt(p.Ts);   % cm^3/s^(3/2), bias random walk
    p.u0 = [300;300];             % cm^3/s
    p.d0 = [20;20];               % cm^3/s
    p.uMin = 0;
    p.uMax = 1000;
    p.Wz = 10;
    p.Wu = 0.01;
    p.Wdu = 1;
    p.C4 = [1/(p.rho*p.A) 0 0 0; 0 1/(p.rho*p.A) 0 0];
    p.C6 = [p.C4 zeros(2)];
    p.R = p.sigmaY^2*eye(2);
    p.m0 = equilibriumNumeric(p.u0,p.d0,p.a0,p);
    p.h0 = p.m0/(p.rho*p.A);
end

function m = equilibriumNumeric(u,d,a,p)
    q3 = (1-p.gamma2)*u(2)+d(1);
    q4 = (1-p.gamma1)*u(1)+d(2);
    q = [p.gamma1*u(1)+q3; p.gamma2*u(2)+q4; q3; q4];
    m = p.rho*p.A*(q./a).^2/(2*p.g);
end

function m = equilibriumSymbolic(u,d,a,p)
    q3 = (1-p.gamma2)*u(2)+d(1);
    q4 = (1-p.gamma1)*u(1)+d(2);
    q = [p.gamma1*u(1)+q3; p.gamma2*u(2)+q4; q3; q4];
    m = [p.rho*p.A*(q(1)/a(1))^2/(2*p.g);
         p.rho*p.A*(q(2)/a(2))^2/(2*p.g);
         p.rho*p.A*(q(3)/a(3))^2/(2*p.g);
         p.rho*p.A*(q(4)/a(4))^2/(2*p.g)];
end

function f = massDriftNumeric(m,u,d,a,p)
    h = max(m/(p.rho*p.A),1e-8);
    q = a.*sqrt(2*p.g*h);
    f = p.rho*[-q(1)+q(3)+p.gamma1*u(1);
               -q(2)+q(4)+p.gamma2*u(2);
               -q(3)+(1-p.gamma2)*u(2)+d(1);
               -q(4)+(1-p.gamma1)*u(1)+d(2)];
end

function f = massDriftSymbolic(m,u,d,a,p)
    % MATLAB dispatches max(SX, double) to CasADi's elementwise fmax.
    % The small floor protects the square root near an empty tank.
    q = cell(4,1);
    for i = 1:4
        q{i} = a(i)*sqrt(2*p.g*max(m(i)/(p.rho*p.A),1e-8));
    end
    f = p.rho*[-q{1}+q{3}+p.gamma1*u(1);
               -q{2}+q{4}+p.gamma2*u(2);
               -q{3}+(1-p.gamma2)*u(2)+d(1);
               -q{4}+(1-p.gamma1)*u(1)+d(2)];
end

function model = makeCasadiModel(p)
    import casadi.*
    m = casadi.SX.sym('mass',4,1);
    u = casadi.SX.sym('pumps',2,1);
    d = casadi.SX.sym('upper_inflow',2,1);
    a = casadi.SX.sym('outlet_area',4,1);
    f = massDriftSymbolic(m,u,d,a,p);
    model.drift = casadi.Function('mass_drift',{m,u,d,a},{f});
    model.jac = casadi.Function('mass_jac',{m,u,d,a},...
                                {jacobian(f,m)});
    next = rk4Mass(m,u,d,a,p,p.Ts);
    model.step = casadi.Function('step_5s',{m,u,d,a},{next});
    model.prop4 = covariancePropagator(4,p);
    model.prop6 = covariancePropagator(6,p);
end

function next = rk4Mass(x,u,d,a,p,seconds)
    dt = seconds/2;
    next = x;
    for j = 1:2
        k1 = massDriftSymbolic(next,u,d,a,p);
        k2 = massDriftSymbolic(next+dt*k1/2,u,d,a,p);
        k3 = massDriftSymbolic(next+dt*k2/2,u,d,a,p);
        k4 = massDriftSymbolic(next+dt*k3,u,d,a,p);
        next = next + dt*(k1+2*k2+2*k3+k4)/6;
    end
end

function prop = covariancePropagator(n,p)
    import casadi.*
    z = casadi.SX.sym(sprintf('z%d',n),n,1);
    P = casadi.SX.sym(sprintf('P%d',n),n,n);
    u = casadi.SX.sym(sprintf('u%d',n),2,1);
    a = casadi.SX.sym(sprintf('a%d',n),4,1);
    if n == 4
        f = massDriftSymbolic(z,u,p.d0,a,p);
        Q = diag([0;0;(p.rho*p.sigmaFlow)^2;(p.rho*p.sigmaFlow)^2]);
    else
        f = [massDriftSymbolic(z(1:4),u,p.d0+z(5:6),a,p);0;0];
        Q = diag([0;0;(p.rho*p.sigmaFlow)^2;(p.rho*p.sigmaFlow)^2;...
                  p.sigmaBias^2;p.sigmaBias^2]);
    end
    F = casadi.Function(sprintf('f%d',n),{z,u,a},{f});
    J = casadi.Function(sprintf('J%d',n),{z,u,a},...
                        {jacobian(f,z)});
    xx = z;
    pp = P;
    dt = p.Ts/2;
    for j = 1:2
        [f1,p1] = ekfRates(xx,pp,u,a,F,J,Q);
        [f2,p2] = ekfRates(xx+dt*f1/2,pp+dt*p1/2,u,a,F,J,Q);
        [f3,p3] = ekfRates(xx+dt*f2/2,pp+dt*p2/2,u,a,F,J,Q);
        [f4,p4] = ekfRates(xx+dt*f3,pp+dt*p3,u,a,F,J,Q);
        xx = xx+dt*(f1+2*f2+2*f3+f4)/6;
        pp = pp+dt*(p1+2*p2+2*p3+p4)/6;
    end
    prop = casadi.Function(sprintf('prop%d',n),{z,P,u,a},{xx,pp});
end

function [dx,dP] = ekfRates(x,P,u,a,F,J,Q)
    dx = F(x,u,a);
    A = J(x,u,a);
    dP = A*P + P*A' + Q;
end

function data = simulateOpenLoop(n,seed,excited,stepped,p)
    rng(seed,'twister');
    data.t = (0:n-1)'*p.Ts;
    data.x = zeros(n,4);
    data.x(1,:) = p.m0';
    data.u = repmat(p.u0',n-1,1);
    data.d = repmat(p.d0',n-1,1);
    if excited
        for k = 1:4:n-1
            data.u(k:min(k+3,n-1),:) = repmat(p.u0'+200*(rand(1,2)-0.5),...
                                           min(k+3,n-1)-k+1,1);
        end
    end
    process = randn(n-1,10,2);
    measurement = randn(n,2);
    data.y = zeros(n,2);
    for k = 1:n
        data.y(k,:) = (p.C4*data.x(k,:)')' + p.sigmaY*measurement(k,:);
        if k == n, break; end
        if stepped
            data.d(k,:) = data.d(k,:) + ...
                [20*(data.t(k)>=300),15*(data.t(k)>=500)];
        end
        data.x(k+1,:) = eulerMaruyama(data.x(k,:)',data.u(k,:)',...
            data.d(k,:)',reshape(process(k,:,:),10,2),p)';
    end
end

function x = eulerMaruyama(x,u,d,noise,p)
    dt = p.Ts/size(noise,1); % 10 steps of 0.5 s each
    for j = 1:size(noise,1)
        dw = sqrt(dt)*[0;0;p.rho*p.sigmaFlow*noise(j,1);...
                         p.rho*p.sigmaFlow*noise(j,2)];
        x = max(x+dt*massDriftNumeric(x,u,d,p.a0,p)+dw,1e-6);
    end
end

function P = initialCovariance(p,augmented,tight)
    if tight
        s = [0.1;0.1;0.25;0.25];
    else
        s = [1;1;2;2];
    end
    s = p.rho*p.A*s;
    if augmented
        s = [s;10;10];
    end
    P = diag(s.^2);
end

function [z,P,e,S] = ekfMeasurement(z,P,y,p,augmented,physicalMass)
    if nargin < 6, physicalMass = true; end
    if augmented, C = p.C6; else, C = p.C4; end
    e = y-C*z;
    S = C*P*C'+p.R;
    K = (P*C')/S;
    z = z+K*e;
    I = eye(numel(z));
    P = (I-K*C)*P*(I-K*C)'+K*p.R*K';
    P = (P+P')/2;
    if physicalMass
        z(1:4) = max(z(1:4),1e-6);
    end
end

function [z,P] = ekfTime(z,P,u,a,model,augmented)
    if augmented
        [zp,Pp] = model.prop6(z,P,u,a);
    else
        [zp,Pp] = model.prop4(z,P,u,a);
    end
    z = full(zp);
    P = full(Pp);
    P = (P+P')/2;
end

function filter = runEkf(data,model,p,a,augmented,tight)
    n = size(data.y,1);
    z = equilibriumNumeric(p.u0,p.d0,a,p);
    if augmented, z = [z;0;0]; end
    P = initialCovariance(p,augmented,tight);
    filter.prior = zeros(n,2);
    filter.posterior = zeros(n,4);
    filter.bias = zeros(n,2);
    filter.innovation = zeros(n,2);
    for k = 1:n
        if augmented, C = p.C6; else, C = p.C4; end
        filter.prior(k,:) = (C*z)';
        [z,P,e] = ekfMeasurement(z,P,data.y(k,:)',p,augmented);
        filter.posterior(k,:) = z(1:4)'/(p.rho*p.A);
        filter.innovation(k,:) = e';
        if augmented, filter.bias(k,:) = z(5:6)'; end
        if k < n
            [z,P] = ekfTime(z,P,data.u(k,:)',a,model,augmented);
        end
    end
end

function [aFit,obj] = fitOutletAreas(data,model,p)
    import casadi.*
    % Prediction-error/approximate ML: includes log det of EKF innovation S.
    scale = casadi.MX.sym('outlet_scale',4,1);
    a = p.a0.*scale;
    z = equilibriumSymbolic(p.u0,p.d0,a,p);
    P = initialCovariance(p,false,true);
    C = p.C4; R = p.R; I = eye(4);
    criterion = casadi.MX(0);
    for k = 1:size(data.y,1)
        e = data.y(k,:)'-C*z;
        S = C*P*C'+R;
        detS = S(1,1)*S(2,2)-S(1,2)*S(2,1);
        % Explicit inverse of the 2-by-2 innovation covariance. This works
        % for both numeric and symbolic S without a package-level solve().
        Sinv = [S(2,2),-S(1,2);-S(2,1),S(1,1)]/detS;
        criterion = criterion + 0.5*(log(detS)+e'*Sinv*e);
        K = P*C'*Sinv;
        z = z+K*e;
        P = (I-K*C)*P*(I-K*C)'+K*R*K';
        if k < size(data.y,1)
            [z,P] = model.prop4(z,P,data.u(k,:)',a);
        end
    end
    opts = struct();
    opts.ipopt.print_level = 0;
    opts.ipopt.max_iter = 100;
    opts.ipopt.tol = 1e-6;
    opts.print_time = false;
    fit = nlpsol('fit_areas','ipopt',...
                        struct('x',scale,'f',criterion),opts);
    sol = fit('x0',[0.87;1.12;0.88;1.12],...
              'lbx',0.7*ones(4,1),'ubx',1.3*ones(4,1));
    info = fit.stats();
    if ~info.success
        error('Prediction-error fit did not converge: %s',info.return_status);
    end
    aFit = p.a0.*full(sol.x);
    obj = full(sol.f);
end

function lin = linearModel(model,p)
    Ac = full(model.jac(p.m0,p.u0,p.d0,p.a0));
    Bc = p.rho*[p.gamma1 0;0 p.gamma2;0 1-p.gamma2;1-p.gamma1 0];
    Ec = p.rho*[0 0;0 0;1 0;0 1];
    E = expm([Ac Bc Ec;zeros(4,8)]*p.Ts);
    lin.Ad = E(1:4,1:4);
    lin.Bd = E(1:4,5:6);
    lin.Ed = E(1:4,7:8);
    A6c = [Ac Ec;zeros(2,6)];
    Qc = diag([0;0;(p.rho*p.sigmaFlow)^2;...
               (p.rho*p.sigmaFlow)^2;p.sigmaBias^2;p.sigmaBias^2]);
    V = expm([-A6c Qc; zeros(6) A6c']*p.Ts);
    lin.A6 = expm(A6c*p.Ts);
    lin.Qd = lin.A6*V(1:6,7:12);
    lin.Qd = (lin.Qd+lin.Qd')/2;
    lin.M = p.C4*((eye(4)-lin.Ad)\lin.Bd);
    lin.Mb = p.C4*((eye(4)-lin.Ad)\lin.Ed);
end

function controller = buildController(nonlinear,model,p,a,lin)
    opti = casadi.Opti();
    X = opti.variable(4,p.N+1);
    U = opti.variable(2,p.N);
    x0 = opti.parameter(4,1);
    bias = opti.parameter(2,1);
    ref = opti.parameter(2,1);
    uPrev = opti.parameter(2,1);
    uTarget = opti.parameter(2,1);
    opti.subject_to(X(:,1)==x0);
    % Vectorize matrix inequalities; otherwise MATLAB may interpret PSD bounds.
    opti.subject_to(U(:)>=p.uMin);
    opti.subject_to(U(:)<=p.uMax);
    cost = 0;
    for j = 1:p.N
        if nonlinear
            xNext = model.step(X(:,j),U(:,j),p.d0+bias,a);
            predictedHeight = p.C4*X(:,j+1);
        else
            xNext = lin.Ad*X(:,j)+lin.Bd*(U(:,j)-p.u0)+lin.Ed*bias;
            predictedHeight = p.h0(1:2)+p.C4*X(:,j+1);
        end
        opti.subject_to(X(:,j+1)==xNext);
        if j == 1, previous = uPrev; else, previous = U(:,j-1); end
        tracking = predictedHeight-ref;
        inputError = U(:,j)-uTarget;
        move = U(:,j)-previous;
        cost = cost+0.5*(p.Wz^2*(tracking'*tracking)+...
                         p.Wu^2*(inputError'*inputError)+...
                         p.Wdu^2*(move'*move));
    end
    opti.minimize(cost);
    opti.solver('ipopt',struct('expand',false,'print_time',false),...
                struct('print_level',0,'max_iter',80,'tol',1e-6,'sb','yes'));
    controller = struct('opti',opti,'X',X,'U',U,'x0',x0,'bias',bias,...
                        'ref',ref,'uPrev',uPrev,'uTarget',uTarget);
end

function ref = referenceAt(t,p)
    ref = p.h0(1:2);
    if t >= 200, ref = ref+[1;0.5]; end
end

function target = nonlinearTarget(ref,bias,a,p)
    q1 = a(1)*sqrt(2*p.g*ref(1));
    q2 = a(2)*sqrt(2*p.g*ref(2));
    pumpRouting = [p.gamma1 1-p.gamma2;1-p.gamma1 p.gamma2];
    target = pumpRouting\([q1;q2]-p.d0-bias);
end

function out = closedLoopComparison(aFit,model,p,n,seed)
    rng(seed,'twister');
    process = randn(n-1,10,2);
    measurement = randn(n,2);
    lin = linearModel(model,p);
    for mode = 1:2
        nonlinear = mode == 1;
        if nonlinear
            label = 'nmpc';
            aController = aFit;
            z = [p.m0;0;0];
            xGuess = repmat(p.m0,1,p.N+1);
        else
            label = 'linear';
            aController = p.a0;
            z = zeros(6,1); % mass deviations plus inflow biases
            xGuess = zeros(4,p.N+1);
        end
        ctrl = buildController(nonlinear,model,p,aController,lin);
        P = initialCovariance(p,true,false);
        run.t = (0:n-1)'*p.Ts;
        run.x = zeros(n,4);
        run.x(1,:) = p.m0';
        run.y = zeros(n,2);
        run.reference = zeros(n,2);
        run.u = zeros(n-1,2);
        run.bias = zeros(n,2);
        uPrevious = p.u0;
        uGuess = repmat(p.u0,1,p.N);
        for k = 1:n
            t = run.t(k);
            ref = referenceAt(t,p);
            run.reference(k,:) = ref';
            y = p.C4*run.x(k,:)'+p.sigmaY*measurement(k,:)';
            run.y(k,:) = y';
            if nonlinear, measuredDeviation = y;
            else, measuredDeviation = y-p.h0(1:2); end
            % The linear filter has signed mass DEVIATIONS. Only the
            % nonlinear filter carries physical masses to be projected.
            [z,P] = ekfMeasurement(z,P,measuredDeviation,p,true,nonlinear);
            run.bias(k,:) = z(5:6)';
            if k == n, break; end
            if nonlinear
                target = nonlinearTarget(ref,z(5:6),aController,p);
            else
                target = p.u0+lin.M\(ref-p.h0(1:2)-lin.Mb*z(5:6));
            end
            target = min(max(target,p.uMin),p.uMax);
            ctrl.opti.set_value(ctrl.x0,z(1:4));
            ctrl.opti.set_value(ctrl.bias,z(5:6));
            ctrl.opti.set_value(ctrl.ref,ref);
            ctrl.opti.set_value(ctrl.uPrev,uPrevious);
            ctrl.opti.set_value(ctrl.uTarget,target);
            ctrl.opti.set_initial(ctrl.U,uGuess);
            ctrl.opti.set_initial(ctrl.X,xGuess);
            try
                sol = ctrl.opti.solve();
            catch err
                error('%s optimization failed at t=%g s: %s',label,t,err.message);
            end
            Usol = full(sol.value(ctrl.U));
            Xsol = full(sol.value(ctrl.X));
            applied = Usol(:,1);
            run.u(k,:) = applied';
            uGuess = [Usol(:,2:end),Usol(:,end)];
            xGuess = [Xsol(:,2:end),Xsol(:,end)];
            d = p.d0+[20*(t>=300);15*(t>=500)];
            run.x(k+1,:) = eulerMaruyama(run.x(k,:)',applied,d,...
                reshape(process(k,:,:),10,2),p)';
            if nonlinear
                [z,P] = ekfTime(z,P,applied,aController,model,true);
            else
                z = lin.A6*z+[lin.Bd*(applied-p.u0);zeros(2,1)];
                P = lin.A6*P*lin.A6'+lin.Qd;
                P = (P+P')/2;
            end
            uPrevious = applied;
        end
        run.height = run.x/(p.rho*p.A);
        err = run.height(:,1:2)-run.reference;
        mask = run.t>=200;
        run.metrics.rmse_cm = sqrt(mean(err(mask,:).^2,1));
        run.metrics.finalOffset_cm = mean(err(end-19:end,:),1);
        run.metrics.maxAbsError_cm = max(abs(err(mask,:)),[],1);
        run.metrics.pumpMoveSquared = sum(sum(diff([p.u0';run.u],1,1).^2));
        out.(label) = run;
    end
end

function plotEKF(data,filter,p,file)
    fig = figure('Visible','off','Color','w','Position',[100 100 1000 750]);
    h = data.x/(p.rho*p.A);
    for i = 1:4
        subplot(3,2,i);
        plot(data.t,h(:,i),'b-',data.t,filter.posterior(:,i),'r--','LineWidth',1.1);
        if i <= 2
            hold on;
            plot(data.t,data.y(:,i),'.','Color',[.7 .7 .7],'MarkerSize',4);
        end
        ylabel(sprintf('h_%d (cm)',i)); grid on;
        if i == 1, legend('True','EKF','Measured','Location','best'); end
    end
    for i = 1:2
        subplot(3,2,4+i);
        plot(data.t(1:end-1),data.d(:,i)-p.d0(i),'b-',...
             data.t,filter.bias(:,i),'r--','LineWidth',1.1);
        ylabel(sprintf('F_%d bias (cm^3/s)',i+2)); xlabel('Time (s)'); grid on;
        if i == 1, legend('True','EKF','Location','best'); end
    end
    saveas(fig,file); close(fig);
end

function plotValidation(data,truePrediction,fitPrediction,p,file)
    fig = figure('Visible','off','Color','w','Position',[100 100 980 600]);
    for i = 1:2
        subplot(2,1,i);
        plot(data.t,data.x(:,i)/(p.rho*p.A),'k-',...
             data.t,truePrediction.prior(:,i),'b-',...
             data.t,fitPrediction.prior(:,i),'r--','LineWidth',1.1);
        ylabel(sprintf('h_%d (cm)',i)); grid on;
        if i == 1, legend('True','True parameters','Fitted parameters'); end
    end
    xlabel('Time (s)'); saveas(fig,file); close(fig);
end

function plotClosedLoop(out,file)
    fig = figure('Visible','off','Color','w','Position',[100 100 1050 780]);
    for i = 1:2
        subplot(3,1,i);
        plot(out.nmpc.t,out.nmpc.reference(:,i),'k--',...
             out.nmpc.t,out.nmpc.height(:,i),'b-',...
             out.linear.t,out.linear.height(:,i),'r-','LineWidth',1.1);
        ylabel(sprintf('h_%d (cm)',i)); grid on;
        if i == 1, legend('Reference','NMPC','Linear MPC'); end
    end
    subplot(3,1,3);
    stairs(out.nmpc.t(1:end-1),out.nmpc.u(:,1),'b-'); hold on;
    stairs(out.nmpc.t(1:end-1),out.nmpc.u(:,2),'b--');
    stairs(out.linear.t(1:end-1),out.linear.u(:,1),'r-');
    stairs(out.linear.t(1:end-1),out.linear.u(:,2),'r--');
    ylabel('Pump flow (cm^3/s)'); xlabel('Time (s)'); grid on;
    legend('F1 NMPC','F2 NMPC','F1 linear','F2 linear');
    saveas(fig,file); close(fig);
end
