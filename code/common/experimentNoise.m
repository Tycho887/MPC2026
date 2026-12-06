function w = experimentNoise(c)
% Unit normal draws, shared across comparisons. v(:,1) is the initial reading.
stream = RandStream('mt19937ar','Seed',c.problem_2.seed);
N = numel(c.t)-1;
w.v = randn(stream,2,N+1);
w.held = randn(stream,2,N);
w.sde = randn(stream,2,c.substeps,N);
end
