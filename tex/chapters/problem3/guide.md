Here most of the math can be referenced from chapter 2, we don't need to redefine the routing matrix for instance.

In fact, since the linearization proceedure is performed in chapter 5, we can instead move most of this derivation to chapter 5 and simply reference the results.
The main math which should be in chapter 3, is how we go from a linearized model to a decoupled model we can control using two SISO PID controllers, and how PIDtune can be used to fit controllers to this system, then how this can be discretized using Tustin's method.
For the step responses, we can reuse the exact same experiments as from chapter 2, this avoids having to recreate the plot, and instead shows how the new controller can change the earlier system.
We again should avoid redefining experimental parameters, we reuse the ones from chapter 2.

We can simplify this chapter by dropping "independent linear and nonlinear feedback loops"
Instead we use the nonlinear stochastic plant defined in chapter 2.

Using these changes, I believe we again can reduce chapter 3 to a single plot- namely being mostly similar to those of chapter 2, but now the hidden state is unknown, instead we plot the error and the controller response.

