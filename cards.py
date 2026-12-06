import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"; BL="#2c6fbb"; SL="#7a8aa6"; LG="#c9d0de"
SRC="Data: Lahman Baseball Database, Batting table (CC BY-SA 3.0)"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"):
    f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,112,title,32,NAVY,"bold"); T(f,65,186,sub,18,GREY)
    T(f,65,1032,SRC,12.5,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right")
    return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f)
    Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
res=pd.read_csv("results_by_year.csv"); by=pd.read_csv("mse_by_ab_bin.csv"); sp=pd.read_csv("raw_average_spread_by_ab.csv")
d=pd.read_csv("data/Batting.csv"); d=d[d.yearID>=2000].groupby(["playerID","yearID"],as_index=False)[["AB","H"]].sum(); d=d[d.AB>0]; d["avg"]=d.H/d.AB; s=d[d.AB>=20]

f=card(1,"Is a .500 hitter really a .500 hitter?","Batting averages from small samples, MLB seasons 2000 to 2025.")
for x,big,small in [(65,"23,336","player-seasons"),(400,"29.8%","have under 20 at bats"),(735,"0.078 vs 0.028","SD of averages:\n20-49 AB vs 400+ AB")]:
    T(f,x,290,big,40 if x<700 else 28,OR,"bold"); T(f,x,375,small,17,INK)
a=axes(f,[0.11,0.235,0.83,0.31]); a.scatter(s.AB,s.avg,s=4,alpha=.18,color=BL); a.set_xscale("log")
a.axhline(s.H.sum()/s.AB.sum(),color=OR,lw=2); a.set_xticks([20,50,100,200,400,700],["20","50","100","200","400","700"]); a.set_xlabel("at bats in the season (log scale)",fontsize=14); a.set_ylabel("batting average",fontsize=14)
T(f,65,935,"Small samples scatter widely around the league mean (orange line).\nDoes pulling them toward it forecast next season better?",19)
save(f,"card1_question")

f=card(2,"Method and equations","Empirical Bayes shrinkage with a beta-binomial model.")
def H(y,s_): T(f,65,y,s_,20,OR,"bold")
H(262,"Model for player i: h hits in n at bats"); T(f,65,325,r"$h_i\mid p_i\sim\mathrm{Binomial}(n_i,p_i),\qquad p_i\sim\mathrm{Beta}(\alpha,\beta)$",24)
H(400,"Posterior mean"); T(f,65,462,r"$\hat{p}_i=\dfrac{h_i+\alpha}{n_i+\alpha+\beta}=w_i\dfrac{h_i}{n_i}+(1-w_i)\,\mu,\quad w_i=\dfrac{n_i}{n_i+\alpha+\beta}$",23)
H(550,"Prior fitted by marginal likelihood, one season at a time"); T(f,65,615,r"$\ell(\alpha,\beta)=\sum_i\left[\ln B(h_i+\alpha,\,n_i-h_i+\beta)-\ln B(\alpha,\beta)\right]$",23)
H(700,"Forecast test"); T(f,65,785,"Fit on season Y, predict the same players in Y+1.\nScore players with 100+ at bats in Y+1, weighted by those at bats.\n25 forecast years, 2000 to 2024.",19)
T(f,65,895,r"$\mathrm{MSE}=\sum_i n'_i(\hat{p}_i-y_i)^2\,/\,\sum_i n'_i$",23)
T(f,65,975,"Compared: raw average, league average, one prior, playing-time prior.",14.5,GREY)
save(f,"card2_equations")

f=card(3,"Forecast error by playing time","Weighted MSE x 1000 for next season's average. Lower is better.")
a=axes(f,[0.11,0.28,0.85,0.47]); x=np.arange(len(by)); labs=[b+" AB" for b in by.ab_bin]
for i,(k,c,l) in enumerate([("raw",SL,"raw average"),("league",LG,"league average"),("eb_single",OR,"shrinkage")]): a.bar(x+(i-1)*.27,by[k],.27,color=c,label=l)
a.set_xticks(x,labs,fontsize=12.5); a.set_ylabel("weighted MSE x 1000",fontsize=14); a.set_yscale("log"); a.set_yticks([0.7,1,2,4,7],["0.7","1","2","4","7"]); a.legend(frameon=False,fontsize=14,loc="upper right")
T(f,65,890,"At 400+ at bats: shrinkage 0.75, league average 1.00, raw 0.93.\nBelow 100 at bats it is no better than the league average.",18,NAVY,"bold")
T(f,65,975,"Season-Y at bats on the x axis. The y axis is logarithmic.",15,GREY)
save(f,"card3_mse_chart")

s_=pd.read_csv("results_summary.csv",index_col=0)
f=card(4,"Results","Shrinkage forecasts next season better than the raw average.")
T(f,760,262,"MSE x 1000",16,GREY,ha="right"); T(f,1015,262,"vs raw",16,GREY,ha="right")
for y,n_,k in [(320,"Raw average","raw"),(372,"League average","league"),(424,"Shrinkage, one prior","eb_single"),(476,"Shrinkage, playing-time prior","eb_ab")]:
    T(f,65,y,n_,20); T(f,760,y,f"{s_.loc[k,'mean_mse_x1000']:.3f}",23,NAVY,"bold","right"); T(f,1015,y,"" if k=="raw" else f"{s_.loc[k,'change_vs_raw_pct']:.1f}%",23,NAVY,"bold","right")
T(f,65,565,"One-prior shrinkage vs the raw average, pooled: -41.5%",20,OR,"bold")
T(f,65,632,"Bootstrap 95% interval -43.5% to -39.5%. Better in 25 of 25 years.\nAgainst the league average: -15.2% (-17.4% to -13.1%), better in 24 of 25.",18)
T(f,65,735,"Limits: only players with 100+ at bats the next season are scored; the\nplaying-time prior did worse and I did not find out why; about 0.54 of the\nbest forecast's 0.89 is binomial luck that no method can remove (rough estimate).",16,GREY)
T(f,65,950,"github.com/Dionlucil/batting-eb-shrinkage",23,NAVY,"bold")
save(f,"card4_results")
