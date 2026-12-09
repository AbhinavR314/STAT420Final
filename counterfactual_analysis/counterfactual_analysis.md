# Counterfactual analysis: code and logic

This folder computes the effect on web orders, the effect on phone orders, and the natural direct and indirect effects of order channel, under both diagrams in the ideas document. The numbers are written for insertion into the report as `section_for_report.tex`.

Run from the repo root:

```text
python counterfactual_analysis/compute_counterfactuals.py
```

The script reads `data/journeys.parquet` and writes `results.csv`, `results.json`, `results.txt`, `strata_dag1.csv`, `strata_dag2.csv`, `cells_dag1.csv`, and `cells_dag2.csv`.

## What is being estimated

$X = 1$ is a web order and $X = 0$ is a phone order. $Y = 1$ is `order_shipped`. The covariates match the report:

| Symbol | Definition |
| --- | --- |
| $V_1$ | `promotion_created` at a step before the first order |
| $V_2$ | First approval is web rather than phone |
| $V_3$ | A catalog mailing, or the rare Experian catalog email, at a step before the first order |
| $M$ | `account_downpaymentcleared` at a step after the first order |

The sample follows `extract_outcomes_DTM.ipynb` and the July 2023 cutoff in `eda.ipynb`: an order on one channel, a resolved outcome, one approval channel logged before the order, and a journey start before 1 July 2023. That is 358,711 journeys (45,894 phone, 312,817 web), the same count as the draft.

The first diagram adjusts for $\{V_1, V_2\}$. The catalog points only at order channel, so it is not a confounder. The second diagram adds financial stability $\to$ catalog, so the adjustment set is $\{V_1, V_2, V_3\}$.

$V_1$, $V_2$, and $V_3$ are not mediators of order channel. They happen before the order. The mediator in the natural-effect formulas is the cleared down payment, which is logged after the order and was left off both diagrams for that reason. In this sample, 53.8% of phone orders and 89.7% of web orders clear a down payment after the order.

## Effect on a target population

The lecture identifies a counterfactual mean by taking the outcome regression from the intervened channel and the covariate distribution from the target population:

$$
E[Y_x \mid X = x'] = \sum_z E[Y \mid X = x, Z = z] \, P(Z = z \mid X = x').
$$

Three contrasts use that formula. They differ only in the weights $P(Z = z \mid \cdot)$.

| Quantity | Weights | Question |
| --- | --- | --- |
| ATE | $P(Z = z)$ | Web rather than phone for the whole sample |
| ETT, effect on web orders | $P(Z = z \mid X = 1)$ | Web rather than phone for orders that were placed on the web |
| Effect on phone orders | $P(Z = z \mid X = 0)$ | Web rather than phone for orders that were placed by phone |

`effect_on_groups` builds the stratum shipment rates $E[Y \mid X, Z]$, then averages the within-stratum gap with those three sets of weights. The unadjusted difference is $E[Y \mid X = 1] - E[Y \mid X = 0]$ and does not use $Z$.

## Natural direct and indirect effects

The lecture decomposes the total effect by a reverse transition of the mediator. $Y_{x', M_x}$ is shipping under channel $x'$ when clearance takes the value it would have taken under channel $x$.

With $x_0 = 0$ (phone) and $x_1 = 1$ (web),

$$
\begin{align*}
\mathrm{ATE} &= E[Y_{x_1, M_{x_1}}] - E[Y_{x_0, M_{x_0}}], \\
\mathrm{NDE}_{x_0,x_1} &= E[Y_{x_1, M_{x_0}}] - E[Y_{x_0, M_{x_0}}], \\
\mathrm{NIE}_{x_1,x_0} &= E[Y_{x_1, M_{x_0}}] - E[Y_{x_1, M_{x_1}}].
\end{align*}
$$

The subscripts name the transition. $\mathrm{NDE}_{x_0,x_1}$ moves the channel from phone to web and holds clearance at its phone value. $\mathrm{NIE}_{x_1,x_0}$ moves clearance from its web value back to its phone value and holds the channel at web. The signs give $\mathrm{ATE} = \mathrm{NDE}_{x_0,x_1} - \mathrm{NIE}_{x_1,x_0}$. The quantity $-\mathrm{NIE}_{x_1,x_0}$ is how much of the total effect comes from moving clearance from the phone regime to the web regime.

With confounders, `nested_mean` uses

$$
E[Y_{x', M_x}] = \sum_z \sum_m E[Y \mid X = x', M = m, Z = z] \, P(M = m \mid X = x, Z = z) \, P(Z = z).
$$

The outcome mean is taken at the channel in the subscript of $Y$. The clearance probability is taken at the channel in the subscript of $M$. That mix is what builds the cross-world mean out of observed cells.

On the first diagram every required cell is nonempty. On the second, one cell is empty: no promotion, phone approval, catalog mailed, web order, and no cleared down payment. All 45 web orders in that covariate cell clear a down payment, while some phone orders do not. The missing conditional mean is multiplied by a weight of 0.0004. `nested_mean` bounds it by every shipment rate in $[0, 1]$, which moves the direct effect only from 0.0155 to 0.0159. The filled point estimate uses the phone shipment rate in that same cell at $M = 0$.

## Uncertainty

`bootstrap` redraws the joint cells of $(V_1, V_2, V_3, X, M, Y)$ from a multinomial with 358,711 trials, 400 times, and recomputes every functional. The interval is the basic bootstrap interval, $2\hat\theta - q_{0.975}$ to $2\hat\theta - q_{0.025}$. It is a sampling interval. It does not cover uncertainty about which diagram is right, and it does not cover the unmeasured arrows.

## What the two diagrams say next to each other

| Quantity | First diagram | Second diagram |
| --- | ---: | ---: |
| Population ATE | 0.340 | 0.365 |
| Effect on web orders | 0.336 | 0.365 |
| Effect on phone orders | 0.362 | 0.364 |
| $\mathrm{NDE}_{x_0,x_1}$ | 0.015 | 0.016 |
| $\mathrm{NIE}_{x_1,x_0}$ | $-0.325$ | $-0.349$ |
| $-\mathrm{NIE}_{x_1,x_0}$ | 0.325 | 0.349 |

The population ATEs match the stratified back-door estimates already in `causal_analysis_v2.ipynb` (0.3396 and 0.3646). The path split adds up: on the first diagram, $0.015 - (-0.325) = 0.340$; on the second, $0.016 - (-0.349) = 0.365$.

Reading the comparison:

- The direct effect is about one and a half percentage points on both diagrams. Once clearance is held at the phone distribution, web shipment is 0.555 and phone shipment is 0.540 on the first diagram.
- Almost all of the channel gap is the indirect path. Web orders clear a down payment much more often, and clearance is tightly tied to shipping.
- Switching to the second diagram raises the total effect by about 2.5 points, and that increase shows up in the indirect effect (0.325 to 0.349). The direct effect does not move.
- Under the first diagram the phone-order effect (0.362) is larger than the web-order effect (0.336), because phone orders are more concentrated in the no-promotion cells. Under the second diagram those two effects and the population effect all sit at about 0.364.

## Assumptions the formulas do not check

The effect-on-the-treated formulas use the same conditional exchangeability as the ATE. Both diagrams still draw purchase intent pointing directly at order channel and at shipping. Neither adjustment set blocks that path. The E-value in `sens_v2.ipynb` is the sensitivity statement for the total effect, not for the path split.

The natural effects need more. Within levels of $Z$, clearance and shipping must not share a cause that the formulas leave out. Financial stability is a plausible common cause of the ability to clear a down payment and of shipping, and conditioning on approval channel does not block a direct arrow from financial stability to those two. If that arrow is real, the 1.5 point direct effect and the 32 point indirect effect can trade off even while their sum, the total effect, stays where it is. The empty-cell bound on the second diagram is negligible next to that assumption.
