classdef FourTankSystem
    % Problem 2 plant equations in cm, g and s, including the equilibrium and Jacobians.
    methods (Static)
        function p = parameters()
            % Physical parameters of the Problem 2 plant, in cm, g and s.
            c = experimentConfig();
            p = c.p;
        end

        function [Q, U, D] = routing(p)
            % Drainage, pump, and disturbance routing matrices.
            Q = [-1 0 1 0; 0 -1 0 1; 0 0 -1 0; 0 0 0 -1];
            U = [p.gamma(1) 0; 0 p.gamma(2); 0 1-p.gamma(2); 1-p.gamma(1) 0];
            D = [0 0; 0 0; 1 0; 0 1];
        end

        function levels = levels(x, p)
            % Convert 4-by-N mass states [g] to tank levels [cm].
            levels = x ./ (p.rho * p.A);
        end

        function z = output(x, p)
            % Noise-free controlled levels, tanks 1 and 2 [cm].
            levels = FourTankSystem.levels(x, p);
            z = levels(1:2,:);
        end

        function y = sensor(x, p, noise)
            % Measured lower-tank levels [cm], with supplied additive noise.
            % Random sampling belongs to the experiment, not the observation model.
            if nargin < 3, noise = 0; end
            y = FourTankSystem.output(x, p) + noise;
        end

        function dx = drift(~, x, u, d, p)
            % Mass balance dx/dt=f(t,x,u,d,p) [g/s].
            % The same drift serves deterministic, held-disturbance, and SDE models.
            [Q, U, D] = FourTankSystem.routing(p);
            levels = FourTankSystem.levels(max(x, 0), p); % Protect solver trial evaluations.
            q = p.a .* sqrt(2 * p.g * levels);
            dx = p.rho * (Q * q + U * u + D * d);
        end

        function sigma = diffusion(p, flowDiffusion)
            % Constant 4-by-2 SDE diffusion matrix [g/s^(1/2)].
            % flowDiffusion contains the two disturbance intensities [cm^3/s^(1/2)].
            [~, ~, D] = FourTankSystem.routing(p);
            sigma = p.rho * D * diag(flowDiffusion);
        end

        function [t, x] = integrate(tspan, x0, u, d, p, solver)
            % Integrate with held inputs; x is 4-by-numel(t).
            if nargin < 6, solver = 'ode15s'; end
            assert(ismember(solver, {'ode15s', 'ode45'}), 'Unsupported ODE solver.');
            [t, states] = feval(solver, @(time,state) FourTankSystem.drift(time,state,u,d,p), ...
                tspan, x0);
            x = states';
        end

        function op = steadyState(u, d, p)
            % Analytical equilibrium for constant pump/disturbance flows.
            [Q, U, D] = FourTankSystem.routing(p);
            op.u = u; op.d = d;
            op.q = -Q \ (U*u + D*d);
            assert(all(op.q >= 0), 'Equilibrium requires nonnegative tank discharge.');
            op.h = (op.q ./ p.a).^2 / (2*p.g);
            op.x = p.rho * p.A .* op.h;
            op.z = FourTankSystem.output(op.x, p);
            op.timeConstants = 2*p.A .* op.h ./ op.q;
        end

        function model = linearize(op, p)
            % Jacobians for deviations about a positive equilibrium.
            % Pure numerical matrices: no Control System Toolbox is needed here.
            assert(all(op.x > 0), 'Linearization requires positive equilibrium masses.');
            [Q, U, D] = FourTankSystem.routing(p);
            model.A = p.rho * Q * diag(op.q ./ (2*op.x));
            model.B = p.rho * U;
            model.E = p.rho * D;
            model.Cmass = [eye(2), zeros(2)];
            model.C = diag(1 ./ (p.rho*p.A(1:2))) * model.Cmass;
            model.D = zeros(2);
            model.op = op;
        end

        function [Gm, Gh] = transferFunctions(model)
            % Lower-tank mass and level responses to pump flows.
            Gm = minreal(tf(ss(model.A, model.B, model.Cmass, model.D)), 1e-8);
            Gh = minreal(tf(ss(model.A, model.B, model.C, model.D)), 1e-8);
        end
    end
end
