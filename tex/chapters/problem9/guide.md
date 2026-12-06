Here, the MPC logic is largely the same as in chapter 8, we can instead describe the differences in how the input constraints makes it so that the system cannot be solved offline in the same way due to the KKT system.
Instead an online QP solver must be used to enforce constraints.

We reuse the OOP structure which allows us to add cost functions.

For chapter 9 the code should be as follows:
1. Define the problem and the equations and constraints.
2. Define the OOP structure for constrained linear MPC.
4. Define the experiment parameters in a table.
5. Show the prediction.
6. Discuss the results and compare to theory. 

This should not implement a closed loop simulation, that is only for chapter 11.