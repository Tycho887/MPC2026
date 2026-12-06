function exportMpcModels()
% Export numeric design data for the Python MPC chapters.
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(here,fullfile(root,'common'),fullfile(root,'problem04'),fullfile(root,'problem05'),'-end');
c = experimentConfig();
[analytical.ordinary,analytical.augmented] = estimatorModel( ...
    analyticalModel(c),c,'sde',c.problem_6.mass_prior_sd);
[identified.ordinary,identified.augmented] = estimatorModel( ...
    identifiedModel(c),c,'sde',c.problem_6.identified_prior_sd);
op = c.op;
reference = levelReference(c);
t = c.t;
stamp = c.stamps{end};
save(fullfile(here,'mpc_models.mat'),'analytical','identified','op','reference','t','stamp','-v7');
end
