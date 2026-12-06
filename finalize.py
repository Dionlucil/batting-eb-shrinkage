import os, nbformat
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb=nbformat.read("batting_shrinkage.ipynb",4)
res_md=r"""## What came out

Over the 25 forecast years the raw average had a mean weighted MSE of 1.497 (x 1000). Predicting every player at the league average gave 1.035, and the single-prior shrinkage estimate gave 0.886. Pooled over all player-seasons, shrinkage cut the error by 41.5% against the raw average (bootstrap 95% interval 39.5% to 43.5%) and by 15.2% against the league average (13.1% to 17.4%). It beat the raw average in all 25 years and the league average in 24.

By playing time, the gain over the league average sits with regulars. Among players with 20 to 99 at bats the shrinkage estimate and the league average score about the same (1.13 against 1.17 and 1.16 against 1.13), because the fitted prior puts 76% to 87% of the weight on the league mean. Among players with 400 or more at bats it scores 0.747 against 1.000.

The playing-time prior did worse than the single prior (1.145 against 0.886), and fitting it on the players that were scored did not rescue it (0.957 against 0.867), so selection into the 100 at bat test set does not explain the gap. I did not find the reason. The logistic form in log at bats may simply be a poor description of how bench players differ from regulars.

The estimated binomial noise floor is 0.536, so a little over half of the error of the best forecast is luck in the target season that no method can remove."""
i=[j for j,c in enumerate(nb.cells) if c.source.startswith("## Limits")][0]
if not any(c.source.startswith("## What came out") for c in nb.cells):
    nb.cells.insert(i,nbformat.v4.new_markdown_cell(res_md))
for c in nb.cells: c.pop("id",None) if nb.nbformat_minor<5 else None
nbformat.validate(nb); nbformat.write(nb,"batting_shrinkage.ipynb")
open("README.md","w",encoding="utf8").write(r"""# Does shrinking batting averages forecast next season better?

A batting average from 12 at bats is mostly luck. This notebook tests whether empirical Bayes shrinkage toward a fitted prior forecasts next season's average better than the raw average or the league average.

## Data
Lahman Baseball Database, Batting table (Sean Lahman, CC BY-SA 3.0), loaded from the Rdatasets mirror at https://vincentarelbundock.github.io/Rdatasets/csv/Lahman/Batting.csv. Seasons 2000 to 2025: 23,336 player-seasons, 5,375 players. 29.8% of player-seasons have fewer than 20 at bats.

## Method
Hits given the true rate are binomial and the true rate has a beta prior, so the posterior mean is

$$\hat p_i=\frac{h_i+\alpha}{n_i+\alpha+\beta}.$$

The prior is fitted for each season by marginal (beta-binomial) likelihood. For each season Y from 2000 to 2024 the prior is fitted on Y alone and used to forecast the same players in Y+1, scored on those with at least 100 at bats in Y+1, weighted by those at bats.

## Results
Mean weighted MSE x 1000 over 25 forecast years: raw average 1.497, league average 1.035, shrinkage with one prior 0.886, shrinkage with a playing-time prior 1.145. Pooled over player-seasons, one-prior shrinkage reduces error by 41.5% against the raw average (bootstrap 95% interval 39.5% to 43.5%) and by 15.2% against the league average (13.1% to 17.4%). Gains over the league average come from players with 200 or more at bats. The playing-time prior did worse than the single prior and I did not find out why.

## Limits
Only players with 100 or more at bats the next season are scored. 2020 was a 60-game season. Only batting average, one year ahead. The estimated noise floor is rough.

## Files
`batting_shrinkage.ipynb` (run notebook with outputs), `figures/`, `cards/`, `results_*.csv`, `mse_by_ab_bin.csv`, `raw_average_spread_by_ab.csv`, `diagnostic_selected_fit.csv`. `build.py` regenerates the notebook. The raw data file downloads on first run.
""")
open(".gitignore","w").write("data/\n")
