"""Summarize paired per-scene WAM rollout PDMS scores (0–100)."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument('scores', type=Path)
p.add_argument('--bootstrap', type=int, default=2000)
p.add_argument('--seed', type=int, default=20261205)
a = p.parse_args()
df = pd.read_csv(a.scores)
df = df[df.valid.astype(str).str.lower().isin(['true', '1'])].copy()
counts = df.groupby('token').step.agg(['size', 'nunique'])
valid = counts.index[(counts['size'] == 9) & (counts['nunique'] == 9)]
df = df[df.token.isin(valid)].copy()
s = df.pivot(index='token', columns='step', values='score').reindex(columns=range(9)) * 100
s = s.dropna()
if s.empty:
    raise SystemExit('No scenes with nine valid scores')
df = df[df.token.isin(s.index)]
x = s.to_numpy(); d = np.diff(x, axis=1); g = x[:, 1:] - x[:, :1]; eps = 0.01
rng = np.random.default_rng(a.seed)
boot = np.empty((a.bootstrap, 9))
boot_adj = np.empty((a.bootstrap, 8))
for i in range(a.bootstrap):
    ids = rng.integers(0, len(x), len(x)); boot[i] = (x[ids] - x[ids, :1]).mean(axis=0); boot_adj[i] = d[ids].mean(axis=0)
rows=[]
for i in range(9):
    z = x[:, i] - x[:, 0]
    row = {'step':i,'mean':x[:,i].mean(),'median':np.median(x[:,i]),'mean_vs_initial':z.mean(), 'ci_low':np.quantile(boot[:,i],.025), 'ci_high':np.quantile(boot[:,i],.975)}
    if i:
        delta=d[:,i-1]
        for label,v in [('adjacent',delta),('initial',z)]:
            row.update({label+'_improved_pct':100*np.mean(v>eps),label+'_equal_pct':100*np.mean(np.abs(v)<=eps),label+'_worse_pct':100*np.mean(v< -eps)})
        row.update(adjacent_mean=delta.mean(),adjacent_median=np.median(delta), adjacent_ci_low=np.quantile(boot_adj[:, i-1], .025), adjacent_ci_high=np.quantile(boot_adj[:, i-1], .975))
    rows.append(row)
out=a.scores.parent
pd.DataFrame(rows).to_csv(out/'rollout_summary.csv',index=False)
s.to_csv(out/'per_scene_scores_0_100.csv')
mon=(d>=-eps).all(axis=1); net=x[:,-1]-x[:,0]
best=x.argmax(axis=1); initial_not_full=x[:,0]<100-eps
summary={'complete_scenes':len(x),'epsilon_points':eps,'monotonic_nondecrease_pct':100*mon.mean(),'monotonic_with_gain_pct':100*np.mean(mon & (net>eps)),'strict_increase_pct':100*np.mean((d>eps).all(axis=1)),'final_improved_pct':100*np.mean(net>eps),'final_equal_pct':100*np.mean(np.abs(net)<=eps),'final_worse_pct':100*np.mean(net< -eps),'initial_full_count':int((~initial_not_full).sum()),'initial_not_full_count':int(initial_not_full.sum()),'initial_not_full_final_mean_gain':float(net[initial_not_full].mean()) if initial_not_full.any() else None,'all_steps_equal_pct':100*np.mean((np.abs(d)<=eps).all(axis=1)),'mean_best_to_final_drop':float((x.max(axis=1)-x[:,-1]).mean()),'best_step_counts':np.bincount(best,minlength=9).tolist(),'improved_step_counts':np.bincount((d>eps).sum(axis=1),minlength=9).tolist(),'worse_step_counts':np.bincount((d< -eps).sum(axis=1),minlength=9).tolist()}
(out/'rollout_statistics.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
components=['no_at_fault_collisions','drivable_area_compliance','ego_progress','time_to_collision_within_bound','comfort','driving_direction_compliance']
df.groupby('step')[components].mean().mul(100).to_csv(out/'component_means.csv')
print(json.dumps(summary,ensure_ascii=False,indent=2))
