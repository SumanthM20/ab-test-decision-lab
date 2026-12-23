# A/B Test Decision Lab

**Should this retailer send the Mens e-mail, the Womens e-mail, or none, and to whom?** This project analyzes a real
randomized experiment on 64,000 customers and ends with a recommendation in dollars.

**Result: ship the Mens e-mail to everyone.** It raised spend by **$0.77 per customer** over two weeks (95% CI $0.49
to $1.05). At an assumed 40% margin and $0.01 per e-mail, that is **$298 of incremental profit per 1,000 customers**
(95% CI $184 to $412). Targeting only the top half chosen by an uplift model was also profitable, but earned less than
mailing everyone. The margin and cost are my assumptions, because the dataset contains neither.

![Profit by policy](reports/figures/06_profit_by_policy.png)

The one-page business version is in [reports/decision_memo.md](reports/decision_memo.md). The reasoning behind each
choice is in [DECISIONS.md](DECISIONS.md).

## Results

About 21,300 customers per arm. Differences are against no e-mail, with 95% CIs.

| Metric | No e-mail | Mens e-mail: difference | Relative lift | Womens e-mail: difference | Relative lift |
|---|---|---|---|---|---|
| Visit | 10.6% | +7.66 pp (7.00 to 8.32) | +72% (64 to 81) | +4.52 pp (3.89 to 5.16) | +43% (36 to 50) |
| Conversion | 0.57% | +0.68 pp (0.50 to 0.86) | +119% (77 to 171) | +0.31 pp (0.15 to 0.47) | +54% (23 to 94) |
| Spend per customer | $0.65 | +$0.77 (0.49 to 1.05) | +118% (63 to 192) | +$0.42 (0.17 to 0.68) | +65% (22 to 124) |

All six effects survive a Holm correction. The largest adjusted p-value is 0.001, for Womens spend.

**The lift came from more buyers, not bigger orders.** Average spend per buyer was about $114 for control and $114 for
Mens, while the number of buyers rose from 122 to 267. Womens had 189 buyers at about $122 each. This comparison is
descriptive, because the e-mail affects who buys.

![Main effects](reports/figures/01_main_effects.png)

| Question | Finding |
|---|---|
| Was the test set up properly? | Yes. Sample ratio p = 0.90; largest standardized mean difference 0.014 |
| What was it planned to detect? | Planning figure at 80% power, control variance only: 0.84 pp visit, 0.20 pp conversion, $0.31 spend |
| What could it actually detect? | From the actual standard errors: Mens 0.95 pp, 0.26 pp, $0.41; Womens 0.91 pp, 0.23 pp, $0.37 |
| Would a same-size repeat find the Womens spend effect? | 90% power if the true effect is $0.42; 25% if it is the $0.17 lower bound |
| Mens vs Womens? | Mens is ahead by $0.35 per customer (0.03 to 0.66), p = 0.03, not corrected for multiple tests |
| Did CUPED help? | Barely. It removed 0.04% of spend variance; regression on all covariates removed 0.25% |
| How bad is peeking? | In simulated A/A tests, 10 looks gave 19.7% false positives. An O'Brien-Fleming boundary gave 4.9% |
| Do segments differ? | None of the 16 pre-specified interaction tests survives correction (smallest Holm p = 0.28) |
| Can a model find better targets? | Not for Mens spend: Qini -0.009 (-0.128 to 0.100). For Womens visits, yes: 0.0067 (0.0041 to 0.0094) |

### Policies in dollars
Held-out half of the customers, profit per 1,000 customers.

| Policy | vs no e-mail (95% CI) | Median of 20 other splits | vs Mens to everyone (95% CI) | Median of 20 other splits | Splits ahead |
|---|---|---|---|---|---|
| **Mens to everyone** | **$318 (157 to 478)** | $297 | | | |
| Womens to everyone | $157 (16 to 298) | $146 | -$161 (-341 to 20) | -$157 | 0 of 20 |
| Mens to top 50%, spend model (primary) | $149 (50 to 249) | $154 | -$168 (-294 to -42) | -$147 | 0 of 20 |
| Mens to top 50%, visit model | $222 (102 to 342) | $140 | -$95 (-201 to 11) | -$147 | 0 of 20 |
| Best e-mail per customer, spend model | $297 (137 to 457) | $269 | -$22 (-133 to 89) | -$35 | 7 of 20 |
| Best e-mail per customer, visit model | $358 (193 to 523) | $290 | +$42 (-38 to 122) | -$8 | 6 of 20 |

**Both top-half policies made money, but earned less than e-mailing everyone.** For the spend model the interval for the
gap excludes zero. For the visit model it just includes zero in the main split, but its median gap over the other splits
is the same -$147. That is close to what mailing a random half would give up.

"Mens to everyone" is $318 here and $298 above because this table uses half the data. The last row has the highest
estimate, but its gain over the simple policy is not distinguishable from zero, and it fell behind in 14 of the 20
other splits. The 20 splits reuse the same
customers, so 0 of 20 or 20 of 20 shows that a result is stable, not that it was confirmed 20 independent times.

### Sensitivity: Mens to everyone, profit per 1,000 customers

| Gross margin | $0.005 per e-mail | $0.01 | $0.05 | $0.10 | $0.25 |
|---|---|---|---|---|---|
| 20% | $149 | $144 | $104 | $54* | -$96 |
| 30% | $226 | $221 | $181 | $131 | -$19* |
| **40%** | $303 | **$298** | $258 | $208 | $58* |
| 50% | $380 | $375 | $335 | $285 | $135* |
| 60% | $457 | $452 | $412 | $362 | $212 |

\* The 95% CI includes zero. Full intervals are in [reports/sensitivity.csv](reports/sensitivity.csv).

![Peeking](reports/figures/03_peeking.png)
![Segments](reports/figures/04_segments.png)
![Qini](reports/figures/05_qini.png)

## Data

[Kevin Hillstrom's MineThatData E-Mail Analytics challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html)
(March 2008): 64,000 customers who had bought within 12 months, randomized to three arms, with outcomes tracked for two weeks.

- **Source:** the original CSV on minethatdata.com. The code checks its SHA-256. I also compared it once with the
  copy used by scikit-uplift's `fetch_hillstrom`, and the values were identical.
- **License:** none is stated. The author published it for a public challenge and invited people to share their
  findings. The data is therefore not redistributed here: `data/` is ignored by git and the code downloads it.

## Approach

1. **Design checks:** data validation, sample ratio test, covariate balance, power.
2. **Main effects:** Welch intervals on means, checked against a 10,000-rep bootstrap.
3. **Variance reduction:** CUPED on past spend, compared with regression adjustment.
4. **Multiple comparisons:** Holm over 2 e-mails x 3 metrics.
5. **Peeking:** A/A simulation on real control customers, and a group-sequential boundary.
6. **Who responds:** interaction tests on segments fixed in advance, then a T-learner judged on held-out customers.
7. **Decision:** profit per 1,000 customers for each policy, with intervals and a sensitivity grid.

## Limitations

- **Profit depends on assumed margin and cost.** Change them in [config/costs.yaml](config/costs.yaml).
- **Unsubscribes, returns and long-term effects are not in the data.** Two-week sales may include purchases moved
  forward in time.
- **One campaign from 2008.** The size of the lift may not carry over to another retailer or year.
- **This is a well-known public dataset.** I fixed the metrics, segments and primary model before computing effects by
  arm, but that is not a real pre-registration, because published analyses exist.
- **The winner was chosen on the same data that measured it**, so its estimate is probably a little high.
- **Spend is noisy.** Only 578 customers bought anything, so "no segment differences found" does not mean there are none.
- **Peeking is a simulation.** The dataset has no timestamps, so I cannot know whether anyone looked early in 2008.

## How to run

Python 3.12. Works on Windows, macOS and Linux without make.

```bash
python tasks.py setup      # create .venv and install requirements
python tasks.py all        # download, analyze, draw figures (about a minute)
python tasks.py test       # ruff + pytest, no download needed
python tasks.py notebook   # re-execute notebooks/walkthrough.ipynb
```

```
config/      analysis.yaml (statistical choices), costs.yaml (money assumptions)
src/         data, design, effects, peeking, uplift, decision, figures
tests/       known values, published tables, and simulations with a known effect
reports/     decision_memo.md, result tables (CSV), figures/
notebooks/   walkthrough.ipynb
```
