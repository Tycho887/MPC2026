function validateMigration(includeEntryScripts)
%VALIDATEMIGRATION Numerical checks; optional full report artifact smoke runs.
if nargin < 1, includeEntryScripts = false; end
root = fileparts(fileparts(mfilename('fullpath')));
oldDirectory = pwd; oldPath = path;
visibility = get(groot,'DefaultFigureVisible');
existingFigures = findall(groot,'Type','figure');
restore = onCleanup(@() restoreSession(oldDirectory,oldPath,visibility,existingFigures)); %#ok<NASGU>
addpath(fullfile(root,'common'),fullfile(root,'problem02'), ...
    fullfile(root,'problem03'),fullfile(root,'problem04'),fullfile(root,'problem05'),'-end');
set(groot,'DefaultFigureVisible','off');
c = experimentConfig(); p = c.p;
% Exercise both the configured and an asymmetric operating point.
for scale = [1 0.5]
    op = FourTankSystem.steadyState(c.op.u.*[scale;1],scale*c.op.d,p);
    assert(norm(FourTankSystem.drift(0,op.x,op.u,op.d,p),inf)<1e-10);
    model = FourTankSystem.linearize(op,p);
    numericalA = zeros(4); numericalB = zeros(4,2); numericalE = zeros(4,2);
    for i = 1:4
        delta = zeros(4,1); delta(i) = 1e-4*op.x(i);
        numericalA(:,i) = (FourTankSystem.drift(0,op.x+delta,op.u,op.d,p) ...
            - FourTankSystem.drift(0,op.x-delta,op.u,op.d,p))/(2*delta(i));
    end
    for i = 1:2
        delta = zeros(2,1); delta(i) = 0.01;
        numericalB(:,i) = (FourTankSystem.drift(0,op.x,op.u+delta,op.d,p) ...
            - FourTankSystem.drift(0,op.x,op.u-delta,op.d,p))/(2*delta(i));
        numericalE(:,i) = (FourTankSystem.drift(0,op.x,op.u,op.d+delta,p) ...
            - FourTankSystem.drift(0,op.x,op.u,op.d-delta,p))/(2*delta(i));
    end
    assert(norm(model.A-numericalA,inf)<1e-8);
    assert(norm(model.B-numericalB,inf)<1e-9);
    assert(norm(model.E-numericalE,inf)<1e-9);
    assert(norm(FourTankSystem.levels(op.x,p)-op.h,inf)<1e-12);
end
% Nonuniform tank areas and density exercise the mass/level scaling.
pUnequal = p; pUnequal.A = p.A.*[1;2;3;4]; pUnequal.rho = 1.2;
op = FourTankSystem.steadyState(c.op.u,c.op.d,pUnequal);
model = FourTankSystem.linearize(op,pUnequal);
[Gm,Gh] = FourTankSystem.transferFunctions(model);
assert(norm(dcgain(Gh)-diag(1./(pUnequal.rho*pUnequal.A(1:2)))*dcgain(Gm),inf)<1e-8);
controller = tuneFourTankPI(Gh);
assert(norm(dcgain(Gh)*controller.W-eye(2),inf)<1e-10);

w = experimentNoise(c);
assert(isequal(w,experimentNoise(c)));
d = repmat(c.op.d,1,numel(c.t));
r = openLoop(@deterministic_plant,c,c.u,d,w);
assert(isequal(r.y,r.z));
zero = c; zero.problem_2.held_flow_sd = 0; zero.problem_2.sensor_sd = 0;
held = openLoop(@stochastic_zoh_plant,zero,c.u,d,w);
assert(isequal(r.x,held.x) && isequal(r.y,held.y));
sde = openLoop(@stochastic_sde_plant,c,c.u,d,w);
assert(all(isfinite(sde.x),'all') && all(sde.x>=0,'all'));
assert(max(abs(sde.y-sde.z-c.problem_2.sensor_sd*w.v),[],'all')<1e-12);
fit = identifiedModel(c);
realized = ss(fit.A,fit.B,fit.C,fit.D);
assert(norm(dcgain(fit.G)-dcgain(realized),inf)<1e-10);
if includeEntryScripts
    addpath(root,'-end'); run_experiments();
    saved = cell(1,6);
    for n = 2:6
        data = load(fullfile(root,sprintf('problem%02d/results/experiment.mat',n)));
        saved{n} = data.result;
        assert(isequal(data.result.config.stamps,c.stamps));
    end
    assert(isequal(saved{2}.runs{2},saved{3}.baseline));
    assert(isequal(saved{4}.fit.markov.H,saved{5}.identified.markov.H));
    assert(saved{5}.zohError<1e-10);
    for kind = ["held","sde"]
        for design = ["Analytical","Identified"]
            for variant = ["ordinary","augmented"]
                record = saved{6}.(kind).with_steps.Nonlinear.(design);
                static = record.static.(variant);
                dynamic = record.dynamic.(variant);
                assert(norm(static.lastGain-dynamic.lastGain,'fro') < ...
                    1e-3*max(1,norm(static.lastGain,'fro')));
            end
        end
    end
end
disp('Plant, identification and experiment consistency checks passed.');
end

function restoreSession(directory,oldPath,visibility,figures)
cd(directory); path(oldPath); set(groot,'DefaultFigureVisible',visibility);
closeCreatedFigures(figures);
end

function closeCreatedFigures(existing)
current = findall(groot,'Type','figure');
created = current(~ismember(current,existing));
close(created);
end
