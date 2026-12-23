# Design decisions

Each entry gives the choice, the alternatives, the reason, the tradeoff, and what could go wrong. The results are
explained in plain English at the end.

## Data and design checks

### 1. Original CSV with a checksum
- **Alternatives:** scikit-uplift's `fetch_hillstrom`; a Kaggle copy.
- **Why:** one file does not justify an extra dependency. The site only offers plain http, so a SHA-256 check
  confirms the content. The values matched the scikit-uplift copy exactly.
- **Tradeoff:** if the author ever edits the file, the download fails loudly instead of adapting.
- **What could go wrong:** the site could go offline. The scikit-uplift mirror would then need a new URL and hash.

### 2. Keep the 6,562 repeated rows
- **Alternatives:** drop duplicates.
- **Why:** there is no customer ID, and the columns are coarse. Many customers share the same recency, minimum spend
  and zero outcomes. None of the 6,562 repeats is a buyer, so dropping them would push every rate upward.
- **What could go wrong:** true double entries would make intervals slightly too narrow. The data cannot tell us.

### 3. Sample ratio mismatch at p < 0.001
- **Alternatives:** p < 0.05.
- **Why:** this check runs on every experiment, and a failure means distrusting the whole test. At 0.05, one healthy
  test in 20 would be thrown out.
- **Tradeoff:** a small assignment leak could pass.

### 4. Balance judged by standardized mean difference, not p-values
- **Alternatives:** a t-test per covariate.
- **Why:** with 64,000 customers, a t-test can flag differences too small to matter, and testing many covariates
  produces false alarms. SMD measures the size of the gap. Below 0.1 is the usual rule; the largest here is 0.014.
- **What could go wrong:** SMD only covers what we measured. Randomization is what protects the rest.

### 5. Two minimum detectable effects (MDE): planning and actual
- **Alternatives:** the planning figure alone; power computed from the observed effect ("post-hoc power").
- **Planning figure:** $0.31 on spend. It uses only the control arm's variance and assumes both arms share it, which is
  all anyone would know before a test. The sample sizes for smaller targets are planning figures too.
- **Actual figure:** $0.41 for Mens and $0.37 for Womens, from the standard errors of the finished test. It is larger
  because the e-mails created more buyers, which raised the spread of spend (SD 17.8 for Mens, 15.1 for Womens, 11.6
  for control).
- **Why both:** the planning figure alone understates the smallest detectable Mens spend effect by about 23%.
- **This is not post-hoc power.** It uses the observed variance, not the observed effect. Post-hoc power only restates
  the p-value.
- **What could go wrong:** both figures use alpha 0.05 for one test. The strictest Holm step needs a larger effect.
- **What a same-size repeat would find for Womens spend:** if the true effect is the $0.42 estimate, the repeat has 90%
  power, so it would miss the effect about 1 time in 10. If the true effect is the $0.17 lower bound, power is only
  25%. These are what-if figures for a future test, not extra evidence from this one.

## Main effects

### 6. Average spend over everyone, including the 99% who bought nothing
- **Alternatives:** spend among buyers only; Mann-Whitney test; log(1 + spend).
- **Why:** profit is a total, so the average per customer is the number that matters. Buyers are chosen *after*
  treatment, so comparing only buyers breaks the randomization. Mann-Whitney tests ranks and log changes the
  question; neither converts to dollars.
- **Tradeoff:** the average is noisy, which is why the spend intervals are wide.

### 7. Welch's t-interval, checked by bootstrap and simulation
- **Alternatives:** bootstrap only; a two-part model.
- **Why:** the t-test needs the *average* to be close to normal, not the data. With about 21,300 customers per arm it
  is. Two checks support this. The bootstrap interval for Mens spend is $0.488 to $1.054 against Welch's $0.485 to
  $1.055. In a test with simulated data of the same shape, Welch intervals covered the truth about 95% of the time.
- **Tradeoff:** Welch is fast and easy to explain. A two-part model could be more precise but adds assumptions.
- **What could go wrong:** in small segments the approximation weakens. The smallest segment here still has over 2,000
  customers per arm, but some have only 18 buyers in the control group.

### 8. Bootstrap by counting distinct values
- **Why:** 99% of spend values are zero, so drawing how often each distinct value appears (a multinomial draw) gives
  the same distribution as resampling rows, much faster. A test compares the two.

### 9. Relative lift on the log scale
- **Alternatives:** divide the interval for the difference by the control mean.
- **Why:** that shortcut ignores uncertainty in the control mean and gives intervals that are too narrow. The delta
  method on the log ratio includes it, and matches the bootstrap.

### 10. Check that large orders do not drive the result
- **Why:** 12 customers sit at the $499 maximum. Capping spend at $200 lowers the Mens effect from $0.77 to $0.61
  (0.41 to 0.82), and capping at $100 lowers it to $0.42 (0.29 to 0.56). The conclusion holds; the dollar size does
  depend partly on larger orders. The uncapped number stays as the headline because those dollars are real.

## Variance reduction

### 11. CUPED on `history`, plus regression with all covariates
- **Alternatives:** CUPED on several covariates; machine-learning adjustment (CUPAC).
- **Why:** `history` (past-year spend) is the closest thing to a pre-period version of spend. The regression follows
  Lin (2013): centered covariates, full interactions with treatment, HC2 robust errors. That form is safe even if the
  linear model is wrong.
- **What happened:** almost nothing. CUPED removes a share equal to the squared correlation, and for spend that
  correlation is 0.02. Whether someone buys in a given two weeks is close to random given past-year spend.
- **What could go wrong:** using anything measured after the e-mail, such as visit, would bias the effect. Every
  covariate here is pre-period.
- **The unadjusted estimate stays the headline**, since adjustment changed nothing that matters.

## Multiple comparisons

### 12. Holm over the six e-mail vs control tests
- **Alternatives:** Bonferroni; Benjamini-Hochberg (BH); no correction.
- **Why:** a false "ship" costs money, so I control the chance of *any* false positive. Holm does this and is never
  weaker than Bonferroni. BH controls the share of false discoveries and suits long lists of exploratory tests. Both
  are reported and agree here.
- **Tradeoff:** Holm treats the metrics as unrelated, although visit, conversion and spend move together. It is
  therefore somewhat conservative.
- **Mens vs no e-mail is well supported; Mens vs Womens is less certain.** A same-size repeat would confirm Mens over
  Womens on spend only 58% of the time if the true gap is the $0.35 estimate. For Mens vs no e-mail that figure is over 99%.
- **Mens vs Womens is outside the family.** Its spend p-value is 0.030. As a seventh test in the family it would
  still pass at 0.030, because Holm leaves the largest p-value unmultiplied. Under Bonferroni it would not (0.21).

## Peeking

### 13. Shuffled real control customers, with visit as the metric
- **Alternatives:** simulated normal data; the full dataset.
- **Why:** every customer in the control arm got the same treatment, so any "significant" result is false by
  construction. The simulation agrees with exact theory (19.7% vs 19.3% at 10 looks).

### 14. O'Brien-Fleming boundary
- **Alternatives:** Pocock boundary; always-valid inference (mSPRT); no looking.
- **Why:** it is very strict early and close to 1.96 at the end (2.087 with 10 looks). For an effect that a single-look
  test finds 80% of the time, it still finds it 78% of the time and uses 77% of the sample on average. Pocock's power
  falls to 68%. The constants match published tables.
- **Tradeoff:** the number and spacing of looks must be planned. Always-valid methods allow looking at any time but
  need larger samples.
- **What could go wrong:** effects estimated at an early stop are too large on average.

## Who responds

### 15. Four segments fixed in advance, judged by interaction tests
- **Alternatives:** check which segments have p < 0.05 on their own.
- **Why:** "significant in new customers, not in existing" does not show a difference between them. The interaction
  test asks that directly. Holm is applied over 16 tests (4 segments x 2 e-mails x 2 metrics).
- **Tradeoff:** interaction tests have low power. Finding nothing is weak evidence of no difference.
- **Cut points:** past spend at $100 and $350 follow the dataset's own bands; recency is split into equal four-month
  groups. Different cuts could give different p-values, so they were set once.

### 16. Past product purchases reported as exploratory
- **Why:** whether someone bought mens or womens goods is an obvious driver, but it was not on the list. It is shown
  separately and labeled, without a corrected p-value.

### 17. T-learner with small boosted trees
- **Alternatives:** X-learner; S-learner; causal forest; logistic regression.
- **Why:** it is one model per arm, which is easy to explain. X-learner mostly helps when arms have very different
  sizes, and these are equal. Trees are shallow with at least 200 customers per leaf because each arm has only about
  60 to 130 buyers in the training half.
- **Tradeoff:** two separate models can disagree by chance, and the T-learner reads that as uplift.
- **Settings were chosen once and not tuned.** Tuning on so few buyers would mostly fit noise.

### 18. One held-out split for estimates, 20 more to check luck
- **Alternatives:** one split only; cross-fitting.
- **Why:** a single split is the cleanest story, but can be lucky. Here it was: the visit model looked useful for
  ranking Mens *spend* in the main split (Qini 0.136, CI 0.019 to 0.255), but the median over 20 other splits was
  0.017. Reporting only the first would have been a false claim.
- **Tradeoff:** half the data trains and half tests, so both are noisier. Cross-fitting would use all the data but is
  harder to explain.
- **What could go wrong:** the 20 splits reuse the same 64,000 customers. A result that holds in 20 out of 20 is stable
  against how the data was divided, but it is not 20 independent confirmations. Only a new experiment could give those.

## Decision

### 19. Spend model is primary for targeting
- **Alternatives:** the visit model, which has a stronger signal.
- **Why:** profit comes from spend, and visits need not turn into purchases. The visit model is reported beside it.
- **What happened:** both top-half policies made money but earned less than e-mailing everyone. The gap per 1,000
  customers was -$168 (-294 to -42) for the spend model and -$95 (-201 to 11) for the visit model. The median gap over 20
  other splits was -$147 for both, so the visit model's better main split was mostly luck. Targeting trailed in all 20
  splits, but they reuse the same customers (see 18), so that is not 20 independent confirmations.

### 20. Policies are compared only where they differ
- **Why:** "top half" and "everyone" treat the top half the same, so that half adds no uncertainty to the comparison.
  The question is only whether the bottom half is worth mailing. It was.

### 21. Assumed 40% margin and $0.01 per e-mail
- **Alternatives:** report revenue only; guess a lifetime cost of unsubscribes.
- **Why:** revenue ignores cost, and a lifetime cost would be invented. The two numbers sit in one file with a grid
  around them. High costs in the grid ($0.10 and $0.25) stand in for list fatigue.
- **What could go wrong:** real costs could be higher. The Mens e-mail breaks even at $0.31 per e-mail on average and
  $0.19 at the low end of the interval.

### 22. Decision rule: ship if the profit interval is above zero, and target only if targeting beats everyone
- **Why:** a targeting model costs effort to build and run, so it has to prove a gain. The highest point estimate
  (best e-mail per customer, $358) did not: its gain over Mens to everyone is $42 with an interval from -$38 to $122.

## Engineering

### 23. Small modules, CSV results, thin notebook
- **Why:** each `src/` file answers one question and writes CSVs. Figures read those CSVs, so they cannot disagree
  with the tables. Tests use a synthetic dataset, so CI needs no download.
- **Tradeoff:** numbers in the README and memo are typed by hand and must be checked after a rerun.

## Targeting, second round: plan written before running

**Status: approved, committed before any code was written or run.**

**This round is exploratory.** We have already seen results on these same customers: 21 random splits, effects by past
purchases, and earlier versions of the model policy (the spend model trailed Mens to everyone by $22 per 1,000 customers
in the main split, with a median of -$35 over 20 others). Fixing the plan now limits new choices, but cannot undo what
we have seen. A win would justify a new experiment, not a launch.

### 24. One round, with every choice fixed in advance

| Choice | Plan |
|---|---|
| Benchmark | Mens to everyone |
| Challenger 1: model | Each customer gets whichever e-mail, Mens or Womens, has the higher predicted spend |
| Challenger 2: simple rule | Womens e-mail to customers who bought only womens goods in the past year, Mens to the rest |
| Reference only | Womens to everyone, and no e-mail. Reported with CIs but not candidates for a win |
| Model | The existing T-learner on spend: same features, same settings, no tuning |
| Folds | 5, stratified by arm, seed 20080320 (already the project seed in `config/analysis.yaml`) |
| Metric | Profit per 1,000 customers minus Mens to everyone, at $0.01 per e-mail and 40% margin |
| Estimator | Doubly robust (AIPW) with the known 1/3 assignment probabilities, on all 64,000 customers |
| Interval | 95%, from the standard error of the per-customer differences |

**What counts as a win.** Both must hold for a challenger:
1. the 95% CI of its profit difference against Mens to everyone is entirely above zero; and
2. its Holm-adjusted two-sided p-value, across the two challengers, is below 0.05.

In practice the stronger challenger needs p < 0.025, and the other then needs p < 0.05.

- **If neither wins,** the recommendation stays Mens to everyone. That would mean "not shown to be better", not "shown to
  be equal".
- **If both win,** prefer the simple rule, unless the 95% CI of model minus rule is entirely above zero. A rule needs no
  model to maintain.

**What exactly is being evaluated.** Five folds give five fitted models, so five slightly different policies. The estimate
is the average profit of those five fitted policies, each on the customers it did not see. It is not the profit of one
final model. The CIs treat the five policies as fixed, so they do not include variation from retraining.

**Other seeds.** Ten more fold seeds (20080321 to 20080330) show how much the numbers move. They are reported as a range
and never change the verdict. They reuse the same customers, so they are not independent confirmations. Because each
seed retrains the models on different folds, the range also gives a rough view of how much retraining matters.

**Cost curve (descriptive, no win test).** Profit at 40% margin for costs from $0.01 to $0.50 per e-mail, for Mens to
everyone, Mens to the top half by the spend model, Mens to the top half by the visit model, and no e-mail. The top half is
taken within each fold, because each fold is scored by a different model. Crossover costs are marked with 95% CIs.

**Can this round find a win?** Probably only a large one. From results already in hand, the simple rule's difference has a
standard error of about $37 per 1,000 customers, so it needs a true gain of about $115 for 80% power at the stricter Holm
step. Its gain implied by the earlier segment results is about $3. The likely outcome is therefore "no win".

**Rules for ourselves.** No new models, features, settings, segments or win criteria after seeing results. A coding bug may
be fixed, and any fix made after the first run will be listed here.

**Tests, on simulated data where the best policy is known:** AIPW recovers the true profit, even when its outcome model is
wrong; its 95% CIs cover the truth about 95% of the time; a policy that is truly better is declared a win; when Mens to
everyone is truly best, no challenger wins beyond the allowed error rate; and no customer is scored by a model trained on
them.

**Alternatives considered**
- **Visit model as the challenger:** it had the better earlier point estimate, so picking it now would be choosing on
  results already seen. Profit depends on spend, which was already the primary model.
- **Letting the model choose "no e-mail":** at $0.01 per e-mail this would mostly act on prediction noise.
- **Plain difference in means instead of AIPW:** also unbiased here. AIPW uses the outcome models to remove some noise.
  Since the covariates explain very little of spend, expect only a small gain.
- **Main weakness:** the CIs leave out retraining variation (see above), and training sets overlap between folds.

### 25. Result of the second round: no win
The analysis ran once, as planned, with no changes and no bug fixes. The code was tested on simulated data and committed
before it touched the real outcomes.

| Challenger | vs Mens to everyone, per 1,000 customers | Holm p | Win? |
|---|---|---|---|
| Best e-mail per customer (model) | -$39 (-122 to 44) | 0.71 | No |
| Simple rule | +$3 (-71 to 76) | 0.94 | No |

- **Decision:** Mens to everyone stands. The challengers were not shown to be better. They were not shown to be equal
  either: the intervals still allow a gain or loss of about $70 for the rule.
- **The simple rule landed where the earlier segment results said it would** (+$3). Womens-only buyers spend about the same
  extra with either e-mail, so switching them changes little.
- **Seeds:** over ten other fold seeds the model's gap ranged from -$50 to +$47 (median -$16), and the rule's from +$2 to
  +$4. The model's sign depends on how it happened to be trained, with a swing of about $98 from lowest to highest. The CI
  leaves this out, so the true uncertainty about "use a model" is wider than shown. Picking the best seed would have
  produced a false story, which is why the seed was fixed first.
- **AIPW gained little precision,** as expected: the standard error for Mens to everyone is $58.0, against $58.1 from the
  plain difference in means.
- **Cost curve:** Mens to everyone breaks even at $0.30 per e-mail (0.19 to 0.42) with AIPW, and at $0.31 with the plain
  difference in means used in decision 21. The top halves break even at $0.28
  (0.11 to 0.46, spend model) and $0.24 (0.06 to 0.42, visit model). They overtake Mens to everyone at $0.33 (0.18 to 0.47)
  and $0.37 (0.24 to 0.50), when all of them already lose money. By point estimate the best choice switches straight from
  "everyone" to "no one". The intervals are wide, so the exact switch point is uncertain.
- **Relation to the first round:** decisions 18 to 22 describe the earlier single-split analysis, kept in
  `reports/decision_policies.csv`. This round uses all customers and is the one to quote.

## Results in plain English

- **The test was fair.** Groups were equal in size and similar before the e-mail.
- **Both e-mails worked, and Mens worked better.** For every 1,000 customers, Mens brought about 77 more visitors and
  7 more buyers. Womens brought 45 and 3.
- **The gain comes from more buyers, not bigger orders.** Average spend per buyer was about $114 for control and $114 for
  Mens, while buyers rose from 122 to 267. It was about $122 for Womens. This is descriptive, because the e-mail affects
  who buys. The median Mens buyer spent less ($67 vs $88), so the mix of orders may have shifted even though the average
  did not.
- **CUPED is not magic.** It helps when past behavior predicts the outcome. Here it does not.
- **Looking early is expensive.** Check 10 times and stop at the first p < 0.05, and one useless change in five looks
  like a winner.
- **We cannot say who responds better to the Mens e-mail.** New customers gained more in dollars ($0.96 vs $0.58), but
  that gap could easily be chance.
- **One pattern deserves a new test.** The Womens e-mail raised visits by 7.4 points among people who had bought only
  womens goods, but 1.1 points among those who had bought only mens goods. This was not planned in advance. Even among
  womens-only buyers, extra spend was about the same for both e-mails ($0.63 Womens, $0.62 Mens), so it does not
  change the decision.
- **Mail everyone.** An e-mail costs a cent, and the average customer returns about 31 cents of margin. Skipping
  anyone needs strong evidence that they do not respond, and we have none.
- **Smarter policies did not beat the simple one.** In a planned comparison, neither a model nor a purchase-history rule was
  shown to earn more than sending the Mens e-mail to everyone.
