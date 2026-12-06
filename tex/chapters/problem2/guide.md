The overall content of the math is alright, however it can be presented much better.
The main changes are that too many values are given randomly in text, instead we should refer to experiments.yaml in a table of the relevant parameters.
The plots are also very information poor and do not convey interesting results.
Instead we can use the same step change in both for all cases, the same disturbances, and thereby having a single plot for problem 2. This is easier to read and reduces the number of plots.

The final section with the final tank levels, and in particular text like 

"trajectories illustrate model behaviour; they do not establish ensemble means, confidence intervals, or
numerical convergence of the SDE discretization"

This is complete rubbish and should not be in a report. 

Chapters 3, 4, 5 and 6 all need the plants we define here.
We can therefore simplify the code for chapter 2 by referring to experiments.yaml for constants, 
we then have "deterministic_plant.m" "stochastic_zoh_plant.m" and "stochastic_sde_plant.m" these can exist in common.

problem02/run.m can then simply be then produce a plot of the tank masses, the disturbances, and the different system responses- it should only be a single plot.

