function validateQP()
%VALIDATEQP Check the two-sided QP interface against a constrained analytic solution.
root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'problem07'),'-end');
H = 2*eye(2);
g = [-2;-4];
l = [0;0];
u = [3;3];
A = [1 1; 1 0];
bl = [-Inf;0];
bu = [2;Inf];
[x,info] = qpsolver(H,g,l,u,A,bl,bu,[0;0]);
assert(info == 1,'validateQP:SolverFailure','quadprog exit flag was %d.',info);
assert(norm(x-[0.5;1.5],inf)<1e-8,'validateQP:Solution', ...
    'Expected [0.5;1.5], got [%g;%g].',x(1),x(2));
disp('QP bounds, two-sided constraint conversion, and solution checks passed.');
end
