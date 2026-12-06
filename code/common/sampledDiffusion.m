function Q = sampledDiffusion(A,L,Ts)
% Integral of exp(A*t)*L*L'*exp(A'*t) over one sample (Van Loan).
n = size(A,1);
V = expm(Ts*[-A L*L';zeros(n) A']);
Q = V(n+1:end,n+1:end)'*V(1:n,n+1:end);
Q = (Q+Q')/2;
end
