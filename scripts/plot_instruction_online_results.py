from pathlib import Path
import argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
parser=argparse.ArgumentParser();parser.add_argument('--reports',type=Path,default=Path('artifacts/reports/iteration_20261118'));args=parser.parse_args();p=args.reports;old=json.loads((p/'baseline_status.json').read_text());new=json.loads((p/'job_status.json').read_text());main=new['main_metric_keys'];changed={'Text2DT_Tree_Level_Score','CHIP-CDEE-F1','CMedCausal-F1'}
assert new['status']==3 and len(main)==19
assert all(float(new['task_scores'][k])>0 for k in main)
assert abs(sum(float(new['task_scores'][k]) for k in main)/19-new['total_score'])<1e-9
assert all(abs(float(new['task_scores'][k])-float(old['task_scores'][k]))<1e-9 for k in main if k not in changed)
proof={'evaluation_complete':True,'job_id':new['job_id'],'score':new['total_score'],'baseline_score':old['total_score'],'score_gain':new['total_score']-old['total_score'],'all_19_main_metrics_nonzero':True,'total_is_verified_mean_of_19_metrics':True,'all_16_unchanged_main_metrics_identical':True,'public_rank_verification_is_separate':True}
(p/'online_score_verification.json').write_text(json.dumps(proof,indent=2)+'\n')
keys=['Text2DT_Tree_Level_Score','CHIP-CDEE-F1','CMedCausal-F1'];labels=['Text2DT tree level','CHIP-CDEE event F1','CMedCausal F1'];x=np.arange(3)
fig,ax=plt.subplots(figsize=(9,4.6));a=ax.bar(x-.18,[float(old['task_scores'][k]) for k in keys],.36,label='v11 (job 50338)',color='#8C939B');b=ax.bar(x+.18,[float(new['task_scores'][k]) for k in keys],.36,label='v12 (job 50351)',color='#008B74')
ax.bar_label(a,fmt='%.2f',padding=3);ax.bar_label(b,fmt='%.2f',padding=3);ax.set_xticks(x,labels);ax.set_ylim(0,100);ax.set_ylabel('Official online score');ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
ax.set_title('Tianchi CBLUE3.0: official evaluated results')
fig.text(.5,.02,f"Overall mean of 19 metrics: {old['total_score']:.4f} -> {new['total_score']:.4f} (+{proof['score_gain']:.4f})",ha='center',fontsize=10)
fig.tight_layout(rect=(0,.065,1,1));out=p/'figures';out.mkdir(exist_ok=True)
for extension in ('png','svg'):
 fig.savefig(out/('instruction_online_comparison.'+extension),dpi=170,bbox_inches='tight')
 if extension=='svg':
  path=out/('instruction_online_comparison.'+extension);path.write_text('\n'.join(row.rstrip() for row in path.read_text().splitlines())+'\n')
print(json.dumps(proof),flush=True)
