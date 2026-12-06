/section(Unconstrained MPC)

Here we describe the mathematics of the linear MPC, specifically the structure outlined in lecture 7.
We can define the observability / controllability matrices and markov parameters,
then structure the optimization problem as a sum of QPs.
Since the dynamics are linear and stepsize constant, the optimal Kalman gain can be precomputed
through the DARE.

In order to define different cost functions and constraints, the logic is quite easy to extend.

We therefore define how we implemented the classes for the MPC QP problem, and how the 
problem can be reduced to a single matrix - vector multiplcation for unconstrained / equality constrained problems.

We should define the equations a single time here, and then later refer to them in chapters 9 and 10.

We can outline how object oriented programming is well suited for this, and give a broad
overview of the structure / methods, and the preconditioning proceedure for linear MPC.

Some current problems with the language:
It blends theory and experiment.
Ideally each chapter should have a short description of the theory, then define the problem,
THEN define the parameters of the experiment in a table.

For chapter 8 this should be the structure:
1. Define the problem and the equations.
2. Define the OOP structure for general linear MPC.
3. Define the preconditioning procedure for linear MPC.
4. Define the experiment parameters in a table.
5. Show the results of the experiment
6. Discuss the results and compare to theory.

Currently the text is EXTREMELY verbose, being almost 10 pages.
We want the total report to be around 50 pages max exlucding dead space.
So the text should be condensed, not be overly verbose, use references to earlier chapters etc.

