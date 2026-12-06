# Problem 13 — Pumped-storage hydropower arbitrage

The station buys electricity to fill the four tanks. Water draining from the two lower tanks passes through turbines and earns the spot price. Unmeasured river inflows enter the upper tanks. The split fractions, tank areas, outlet areas, gravity, density, operating point and stochastic plant are those of the earlier four-tank experiments. The two controllers receive noisy measurements of the lower levels only.

## Market and regulation

A five-second lab interval represents one market hour. Both the closed-loop experiment and the rolling prediction horizon span 168 market hours. Each solve takes 169 prices from a repeating daily tariff. The low price is 0.25 DKK/kWh from 00:00 to 06:00, the peak price is 1.50 from 16:00 to 22:00, and the other hours cost 0.75. The tariff is synthetic.

The accounting model assumes a constant equivalent station head of 100 m and pump and turbine efficiencies of $\eta=0.95$. The energy per unit volume at that head is $e=\rho gH/(3.6\times10^6)=0.2725$ kWh/m³ in SI units. For lab flow in cm³/s, $V(F)=5\times10^{-6} F$ m³ per interval. The market clock sets settlement times and the five-second lab clock sets volumes.

For lower-tank height $h$, the billable excursion in cm is $v(h)=\max(12-h,0,h-50)$. Each tank staying 1 cm outside the band for one market hour costs $\lambda$ DKK. A 2 cm excursion costs $4\lambda$ DKK. This squared dead zone comes from the soft-output formulation with zero interior tracking weight. The exam's time-varying pumping cost is the purchase term below. The guide extends it with generation revenue and a priced level obligation. [Soft MPC, slides 5 and 11–14](../../../documents/Lec08_07_slides_SoftMPC.pdf) · [Economic MPC, slides 23, 35 and 40](<../../../documents/IntroductionEconomicMPC TIMA-8 2013.pdf>) · [Exam, Problem 13](../../../documents/MPCexam2026.pdf)

Both controllers minimize the following operating bill, in DKK. Indices are relative to the current market hour.

$$
\sum_{j=0}^{N-1}\left[
  c_j\frac{e}{\eta} V(u_{1,j}+u_{2,j})
  -c_{j+1}e\eta V(q_{1,j+1}+q_{2,j+1})
  +\lambda\sum_{i=1}^2 v(h_{i,j+1})^2
\right].
$$

Generation is settled at the successor node using its price and outlet flow. For each pump, $0\leq u_{i,j}\leq1000$ cm³/s and $|\Delta u_{i,j}|\leq100$ cm³/s. The first change uses the previously applied pump flow. Physical lower-tank predictions must lie between 0 and 60 cm. There is no terminal inventory price or terminal storage target.

## Linear economic MPC

The analytical augmented KF from Problem 6 supplies the four mass estimates and two estimated inflow offsets. The condensed framework gives absolute lower heights $h=b_h+\Gamma U$, where $U$ stacks pump deviations and $b_h$ includes the nominal levels and the estimated free response. The purchase term adds the nominal flows back.

For nominal outlet flow $\bar q_i$ and height $\bar h_i$, the second-order Torricelli approximation is

$$
q_i(h)\simeq \bar q_i\left(\frac38+\frac{3h}{4\bar h_i}-\frac{h^2}{8\bar h_i^2}\right).
$$

Multiplying by the negative sale price gives a convex quadratic for the configured tariff. For a negative sale price the QP clamps the price in the curvature term to zero and keeps the signed linear and constant terms. With $D$ the diagonal curvature and $a$ the stacked linear coefficients in height, substitution gives $H_U=\Gamma^\top D\Gamma$ and $g_U=g_{\rm pump}+\Gamma^\top(Db_h+a)$. Include the constant offset to recover the forecast bill in DKK.

The QP optimizes $U$ and lower and upper slacks $S,T$. The existing soft-output rows impose $12-S\leq h\leq50+T$. The bounds $0\le S\le12$ and $0\le T\le10$ enforce the physical limits. Each slack Hessian block is $2\lambda I$ in the $\tfrac12 x^\top Hx$ convention. DAQP receives the new Hessian and gradient for each forecast.

## Nonlinear economic MPC

The six-state Problem 12 CD-EKF uses its fitted hydraulic and noise parameters to update masses and river inflows from the two measured levels. RK4 multiple shooting propagates the estimated masses with the estimated inflows held over the horizon. The bill uses $q_i=a_i\sqrt{2gh_i}$ from the same outlet-flow function as the mass balances. Lower and upper slacks enter with the same quadratic DKK charge as in the QP. IPOPT enforces continuity, the physical level bounds, pump bounds and ramp limits. Each solve starts from the shifted previous trajectory.

## Tariff calibration and reproduction

One centimetre in a lower tank holds 0.3801 L. Its off-peak-to-peak margin is approximately 0.00012035 DKK, obtained by multiplying its volume by $e(\eta c_{\max}-c_{\min}/\eta)$. This sets the base charge for a 1 cm excursion sustained for one market hour. Both solvers divide the complete bill by that base charge for numerical conditioning.

The runner sweeps fee multipliers 0.1, 0.3, 1, 3 and 10 on matched MATLAB SDE trajectories. It selects the lowest tested multiplier for which both controllers respect the physical and actuator limits, the largest realized excursion stays within 1 cm, and mean off-peak pumping exceeds mean peak pumping. The baseline holds each pump at 300 cm³/s. All three use the same initial storage, inflow changes, process noise and sensor draws. True successor levels and discharges determine realized fees and sales.

Run from the repository root with the Problem 12 fitted-parameter archive and MATLAB Engine available in the Python environment.

```sh
code/.venv/bin/python code/problem13/run.py
code/.venv/bin/python code/checks/validateProblem13.py --results code/problem13/results
```

`--parameters` accepts an alternative Problem 12 fitted-parameter archive. The default is produced by `code/.venv/bin/python code/problem12/run.py`. Use `--render-only` to regenerate the figure from the selected run. The results folder contains the weekly trajectories and solver diagnostics (`closed_loop.npz`), all candidate fee comparisons (`tariff_sweep.csv`), the selected itemized bills (`bills.csv`), and the comparison figure (`arbitrage.pdf` and `arbitrage.png`).

## Selected weekly comparison

At seed 132026 the lowest qualifying fee is **0.0000361052 DKK/(cm²·market hour)**, or 0.3 times the base charge. At 0.1 times the base charge, the nonlinear controller reaches a 1.027 cm excursion.

| Policy | Purchases (DKK) | Sales (DKK) | Regulation (DKK) | Net earnings (DKK) | Off-peak / peak pumping (L/hour) | Max excursion (cm) | Final storage (L) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear EMPC + KF | 0.070694 | 0.114447 | 0.000013 | 0.043741 | 6.01 / 0.14 | 0.334 | 18.10 |
| Nonlinear EMPC + CD-EKF | 0.071980 | 0.115810 | 0.000059 | 0.043770 | 6.14 / 0.18 | 0.623 | 18.38 |
| Constant pumps | 0.117462 | 0.114021 | 0.000000 | −0.003441 | 3.00 / 3.00 | 0.000 | 31.01 |

All three policies start with 30.66 L. Both controllers buy most heavily overnight. Their weekly cash earnings also include drawing down about 12 L of initial inventory. The baseline finishes with 0.35 L more water than it started with. The reported earnings cover this seeded week and exclude any settlement for the final stored water.

Over market hours 24–168, the linear controller earns 0.03618 DKK while storage increases by 0.23 L. The nonlinear controller earns 0.03646 DKK while storage decreases by 0.17 L. The baseline loses 0.00282 DKK over the same six daily price cycles.
