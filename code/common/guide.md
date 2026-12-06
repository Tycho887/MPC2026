The current structure of matlab files is terrible- why are scripts split off when there's barely 10 lines of code?
We can instead just define "fourtanksystem.m" and have all the logic in there.
This is not a advanced production level codebase, the whole point is for it to be an academic exercise which is easy to follow and read- we can therefore accept unsufe coding practices if they make things clearere to read.

take the casadi examples in ~/Autumn2026/NMPC/examples here VERY complicated algorithms are implemented in about 50 simple lines of python. DO NOT bother creating a elaborate function which tests for every input case and takes 1000 lines of code when something simple in 50 lines works just as well.
We should use validated libraries where possible, unless the point is to build the logic ourselves- as is the case for Kalman filters and MPC.

We also want to avoid defining the experiment values in script files, instead all of the experimental parameters should be defined in an yaml file like:

"experiment_parameters.yaml"
    problem_2:
        # the noise parameters should be reused, do not use different noise parameters for each experiment
        # We should try to have as few parameters as possible in the program, as it makes comparing results easier.
    problem3:

All the experiments should then import these parameters.

To run the experiments we then execute either the matlab script like /problem3/run.m
or experiment8/main.py

We should avoid having CLI arguments for each program, as a reviewer would then have to read up on every single script to obtain the results.
The point here is to make replication simple, and auditing of the code trivial.
If the "abstraction" in fact makes code auditing more difficult, as is presently the case, then this is counter-productive.