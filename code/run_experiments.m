function run_experiments()
% Run from code/ or call run('code/run_experiments.m') at the repository root.
root = fileparts(mfilename('fullpath'));
for n = 2:6
    run(fullfile(root,sprintf('problem%02d',n),'run.m'));
end
end
