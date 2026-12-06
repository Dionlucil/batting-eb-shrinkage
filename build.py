import nbformat as nbf, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb=nbf.v4.new_notebook(); C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s.strip()))
code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Does shrinking batting averages predict next season better than the raw average?

Data: the Lahman Baseball Database, Batting table (Sean Lahman, CC BY-SA 3.0), loaded from the Rdatasets mirror. One row per player, season and stint, with at bats (AB) and hits (H). I use seasons 2000 to 2025.

A batting average is hits divided by at bats. A player with 12 at bats can hit .500 by luck, and a player with 600 at bats cannot. The question is whether pulling small-sample averages toward a prior, an empirical Bayes estimate, gives better forecasts of the next season than the raw average does.
""")
code(r"""
import os, urllib.request, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.special import betaln, expit, logit
from scipy.optimize import minimize

os.makedirs("data", exist_ok=True); path = "data/Batting.csv"
if not os.path.exists(path):
    urllib.request.urlretrieve("https://vincentarelbundock.github.io/Rdatasets/csv/Lahman/Batting.csv", path)
raw = pd.read_csv(path)
d = raw[(raw.yearID>=2000)].groupby(["playerID","yearID"], as_index=False)[["AB","H"]].sum()
d = d[d.AB>0].copy(); d["avg"] = d.H/d.AB
print(raw.shape[0], "rows in the full table |", len(d), "player-seasons from 2000 with AB>0 |", d.playerID.nunique(), "players")
print("seasons:", d.yearID.min(), "to", d.yearID.max())
print("AB quantiles (10,25,50,75,90):", d.AB.quantile([.1,.25,.5,.75,.9]).astype(int).tolist())
print("players with fewer than 20 AB in a season:", f"{(d.AB<20).mean():.1%}", "| with a raw average of exactly 0 or 1:", f"{((d.avg==0)|(d.avg==1)).mean():.1%}")
d.head()
""")
code(r"""
bins = [20,50,100,200,400,10000]; lab = ["20-49","50-99","100-199","200-399","400+"]
d["ab_bin"] = pd.cut(d.AB, bins, right=False, labels=lab)
sd = d[d.AB>=20].groupby("ab_bin", observed=True).avg.agg(["count","mean","std","min","max"]).round(3)
sd.to_csv("raw_average_spread_by_ab.csv"); print(sd)

fig, ax = plt.subplots(figsize=(8,4.6))
s = d[d.AB>=20]
ax.scatter(s.AB, s.avg, s=3, alpha=.15, color="#12355b"); ax.set(xscale="log", xlabel="at bats in the season (log scale)", ylabel="raw batting average")
ax.axhline(s.H.sum()/s.AB.sum(), color="#e2552f", lw=1.5)
plt.tight_layout(); plt.savefig("figures/01_funnel.png", dpi=150); plt.show()
""")
md(r"""
## The model

For player $i$ with $n_i$ at bats and $h_i$ hits, assume

$$h_i\mid p_i\sim\mathrm{Binomial}(n_i,p_i),\qquad p_i\sim\mathrm{Beta}(\alpha,\beta).$$

The posterior for $p_i$ is $\mathrm{Beta}(\alpha+h_i,\ \beta+n_i-h_i)$, so the posterior mean is

$$\hat p_i=\frac{h_i+\alpha}{n_i+\alpha+\beta}=w_i\,\frac{h_i}{n_i}+(1-w_i)\,\mu,\qquad w_i=\frac{n_i}{n_i+\alpha+\beta},\quad \mu=\frac{\alpha}{\alpha+\beta}.$$

The sum $\alpha+\beta$ acts like a number of prior at bats. Choose $(\alpha,\beta)$ by maximising the marginal (beta-binomial) likelihood over all players of one season:

$$\ell(\alpha,\beta)=\sum_i\Big[\ln B(h_i+\alpha,\ n_i-h_i+\beta)-\ln B(\alpha,\beta)\Big]+\text{const}.$$

A single prior treats every player alike, but regulars and bench players differ (pitchers batting, for one). A second prior lets the mean depend on playing time,

$$\mu_i=\mathrm{logit}^{-1}\!\big(c_0+c_1\ln n_i\big),\qquad \alpha_i=\phi\mu_i,\quad \beta_i=\phi(1-\mu_i),$$

with $(c_0,c_1,\phi)$ fitted by the same marginal likelihood.

## Forecast test

For each season $Y$ from 2000 to 2024, fit the prior on season $Y$ only, using players with at least 20 at bats. Predict the batting average of the same players in season $Y+1$, scored on players who also had at least 100 at bats in $Y+1$. Error is squared difference to the realised average, weighted by next-season at bats:

$$\mathrm{MSE}=\frac{\sum_i n'_i(\hat p_i-y_i)^2}{\sum_i n'_i},\qquad y_i=h'_i/n'_i.$$

Four forecasts: the raw average, the league average, the single-prior shrinkage estimate, and the playing-time prior.
""")
code(r"""
def fit_single(n, h):
    f = lambda t: -np.sum(betaln(h+np.exp(t[0]), n-h+np.exp(t[1])) - betaln(np.exp(t[0]), np.exp(t[1])))
    r = minimize(f, [np.log(80), np.log(220)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=2000))
    return np.exp(r.x)

def fit_ab(n, h):
    def f(t):
        mu = expit(t[0]+t[1]*np.log(n)); phi = np.exp(t[2]); a, b = mu*phi, (1-mu)*phi
        return -np.sum(betaln(h+a, n-h+b) - betaln(a, b))
    r = minimize(f, [-1.2, 0.05, np.log(300)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-6, maxiter=4000))
    return r.x

rows, pts = [], []
for Y in range(2000, 2025):
    a = d[(d.yearID==Y)&(d.AB>=20)]; b = d[(d.yearID==Y+1)&(d.AB>=100)]
    m = a.merge(b, on="playerID", suffixes=("","_next"))
    n, h = m.AB.to_numpy(float), m.H.to_numpy(float)
    al, be = fit_single(a.AB.to_numpy(float), a.H.to_numpy(float))
    c0, c1, lphi = fit_ab(a.AB.to_numpy(float), a.H.to_numpy(float)); phi = np.exp(lphi)
    mu = expit(c0+c1*np.log(n))
    league = a.H.sum()/a.AB.sum()
    pred = {"raw": h/n, "league": np.full(len(m), league), "eb_single": (h+al)/(n+al+be), "eb_ab": (h+mu*phi)/(n+phi)}
    y = (m.H_next/m.AB_next).to_numpy(); w = m.AB_next.to_numpy(float)
    row = dict(year=Y, n_players=len(m), alpha=al, beta=be, prior_mean=al/(al+be), prior_ab=al+be, c0=c0, c1=c1, phi=phi)
    for k,p in pred.items(): row["mse_"+k] = np.sum(w*(p-y)**2)/w.sum()
    row["noise_floor"] = np.sum(pred["eb_single"]*(1-pred["eb_single"]))/w.sum()
    rows.append(row)
    pts.append(pd.DataFrame(dict(year=Y, ab=n, y=y, w=w, ab_bin=pd.cut(n, bins, right=False, labels=lab), **{k:v for k,v in pred.items()})))
res = pd.DataFrame(rows); pts = pd.concat(pts, ignore_index=True)
res.to_csv("results_by_year.csv", index=False)
print(res[["year","n_players","prior_mean","prior_ab","mse_raw","mse_league","mse_eb_single","mse_eb_ab"]].round(5).to_string(index=False))
""")
code(r"""
M = ["raw","league","eb_single","eb_ab"]
summ = pd.DataFrame({"mean_mse_x1000": [res["mse_"+k].mean()*1000 for k in M],
                     "years_better_than_raw": [int((res["mse_"+k] < res.mse_raw).sum()) for k in M]}, index=M)
summ["change_vs_raw_pct"] = (summ.mean_mse_x1000/summ.loc["raw","mean_mse_x1000"]-1)*100
summ.to_csv("results_summary.csv"); print(summ.round(3))
print("estimated binomial noise floor, mean x1000:", round(res.noise_floor.mean()*1000, 3))
print("prior mean, range over years:", res.prior_mean.min().round(3), "to", res.prior_mean.max().round(3), "| prior at bats alpha+beta, range:", res.prior_ab.min().round(0), "to", res.prior_ab.max().round(0))
# paired comparison pooled over all player-seasons, bootstrap over player-seasons
rng = np.random.default_rng(0); idx = np.arange(len(pts))
E = {k: ((pts[k]-pts.y)**2*pts.w).to_numpy() for k in M}
for a_, b_ in [("eb_single","raw"), ("eb_single","league"), ("eb_ab","eb_single")]:
    bs = []
    for _ in range(500):
        j = rng.choice(idx, len(idx)); bs.append(1-E[a_][j].sum()/E[b_][j].sum())
    print("%s vs %s: pooled MSE change %.1f%%  (bootstrap 2.5th to 97.5th: %.1f%% to %.1f%%)" % (a_, b_, -100*(1-E[a_].sum()/E[b_].sum()), -100*np.percentile(bs,97.5), -100*np.percentile(bs,2.5)))
diff = (res.mse_raw-res.mse_eb_single)*1000
print("raw minus single-prior MSE x1000 by year: mean", round(diff.mean(),3), "| min", round(diff.min(),3), "| max", round(diff.max(),3))
""")
code(r"""
def wmse(g, k): return np.sum(g.w*(g[k]-g.y)**2)/g.w.sum()
by = pd.DataFrame({k: pts.groupby("ab_bin", observed=True)[["w","y",k]].apply(lambda g: wmse(g,k)) for k in M})*1000
by["players"] = pts.groupby("ab_bin", observed=True).size()
by["eb_ab_vs_raw_pct"] = (by.eb_ab/by.raw-1)*100
by.to_csv("mse_by_ab_bin.csv"); print(by.round(3))
sh = pts.assign(shrink=lambda t: 1-t.ab/(t.ab+res.set_index("year").prior_ab.reindex(t.year).to_numpy()))
print("average weight on the prior (1-w), single prior, by AB bin:"); print(sh.groupby("ab_bin", observed=True).shrink.mean().round(3).to_dict())
""")
md(r"""
The playing-time prior did worse than the single prior, which I did not expect. One possible reason is selection: a player with few at bats who still gets 100 at bats the next season is probably better than his small sample suggests, but the prior, fitted on everyone, says players with few at bats are weak. A diagnostic that fits the playing-time prior only on players who reach 100 at bats the next season uses information from the future, so it cannot be a forecast, but it shows whether selection explains the gap.
""")
code(r"""
diag = []
for Y in range(2000, 2025):
    a = d[(d.yearID==Y)&(d.AB>=20)]; b = d[(d.yearID==Y+1)&(d.AB>=100)]
    m = a.merge(b, on="playerID", suffixes=("","_next")); n, h = m.AB.to_numpy(float), m.H.to_numpy(float)
    c0, c1, lphi = fit_ab(n, h); mu = expit(c0+c1*np.log(n)); phi = np.exp(lphi)
    y = (m.H_next/m.AB_next).to_numpy(); w = m.AB_next.to_numpy(float)
    al, be = fit_single(n, h)
    diag.append(dict(year=Y, mse_ab_selected=np.sum(w*((h+mu*phi)/(n+phi)-y)**2)/w.sum(), mse_single_selected=np.sum(w*((h+al)/(n+al+be)-y)**2)/w.sum()))
diag = pd.DataFrame(diag); diag.to_csv("diagnostic_selected_fit.csv", index=False)
print("mean MSE x1000 with priors fitted on the scored players (not a forecast): playing-time prior", round(diag.mse_ab_selected.mean()*1000,3), "| single prior", round(diag.mse_single_selected.mean()*1000,3))
""")
code(r"""
cols = {"raw":"#7a8aa6","league":"#c9d0de","eb_single":"#2c6fbb","eb_ab":"#e2552f"}
names = {"raw":"raw average","league":"league average","eb_single":"shrinkage, one prior","eb_ab":"shrinkage, playing-time prior"}
fig, ax = plt.subplots(figsize=(10,4.8)); x = np.arange(len(lab))
for i,k in enumerate(M): ax.bar(x+(i-1.5)*.2, by[k], .2, color=cols[k], label=names[k])
ax.set_xticks(x, [l+" AB" for l in lab]); ax.set_ylabel("weighted MSE x 1000"); ax.set_xlabel("at bats in the season being used for the forecast")
ax.legend(frameon=False); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/02_mse_by_ab_bin.png", dpi=150); plt.show()
""")
code(r"""
fig, ax = plt.subplots(figsize=(8.5,4.4))
ax.plot(res.year, res.mse_raw*1000, color=cols["raw"], lw=2, label=names["raw"]); ax.plot(res.year, res.mse_eb_ab*1000, color=cols["eb_ab"], lw=2, label=names["eb_ab"])
ax.set(xlabel="forecast made from season", ylabel="weighted MSE x 1000"); ax.legend(frameon=False); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/03_mse_by_year.png", dpi=150); plt.show()
""")
md(r"""
## Limits

* Scoring only counts players who reached 100 at bats the next season. Players who played little or were dropped are not scored, which favours players with some track record. The prior is fitted without that filter.
* The weights are next-season at bats, so regulars count more.
* Most of every error here is binomial luck in the target season, which no forecast can remove. The noise floor printed above is a rough estimate from the fitted probabilities, so it shows the scale of the error, not an exact lower bound.
* The 2020 season was 60 games, so the forecasts made from 2019 and from 2020 are noisier than the rest.
* Only batting average and one-year-ahead forecasts. Age, park, handedness and the changing league average are left out.
* The prior for each season uses that season alone, so it cannot see the future. Fitting the prior and scoring on the same population of players is the usual empirical Bayes shortcut, and it does not account for uncertainty in $(\alpha,\beta)$.
""")
nb.cells=C; nb.metadata["kernelspec"]={"name":"python3","display_name":"Python 3","language":"python"}
nbf.write(nb,"batting_shrinkage.ipynb")
