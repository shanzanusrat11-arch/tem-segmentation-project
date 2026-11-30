from pathlib import Path
import argparse,json,re
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path(__file__).parent.parent);p.add_argument('--output',type=Path,default=Path(__file__).parent);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.input/'image_level_metrics.csv');s=json.loads((a.input/'statistical_summary.json').read_text()); assert len(d)==398 and d.image.is_unique
methods=['full_image','patch_common']; labels=['Full image','Overlapping patches']; mats=['Au','Ag','CdSe']; metrics=['dice','iou','precision','recall']
for m in methods+['patch_native']:
 for k in metrics:
  assert np.isclose(d[m+'_'+k].mean(),s['overall']['methods'][m]['metrics'][k]['mean'])
assert np.allclose(d.paired_dice_difference,d.patch_common_dice-d.full_image_dice)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
def save(name):
 plt.tight_layout();plt.savefig(a.output/(name+'.png'),dpi=300,bbox_inches='tight');plt.savefig(a.output/(name+'.svg'),bbox_inches='tight');plt.close()
def bars(name,cats,vals,y='Mean Dice',title='',limit=1):
 plt.figure(figsize=(7,4));x=np.arange(len(cats));w=.36
 for i,v in enumerate(vals):plt.bar(x+(i-.5)*w,v,w,label=labels[i])
 plt.xticks(x,cats);plt.ylabel(y);plt.ylim(0,limit);plt.title(title);plt.legend(frameon=False);save(name)
bars('01_overall',['Dice','IoU','Recall'],[[d[m+'_'+k].mean() for k in ['dice','iou','recall']] for m in methods], 'Mean score',f'Held-out HRTEM (n={len(d)})')
for k in ['dice','iou']:
 bars('02_material_'+k,[f'{t} (n={sum(d.material==t)})' for t in mats],[[d.loc[d.material==t,m+'_'+k].mean() for t in mats] for m in methods], 'Mean '+k.upper(),'Material-wise performance')
plt.figure(figsize=(6,4));plt.boxplot([d[m+'_dice'] for m in methods],tick_labels=labels,showmeans=True);plt.ylabel('Dice');plt.ylim(0,1);save('03_dice_distribution')
plt.figure(figsize=(5,5));
for t in mats:
 q=d[d.material==t];plt.scatter(q.full_image_dice,q.patch_common_dice,s=16,alpha=.65,label=t)
plt.plot([0,1],[0,1],'--',color='gray');plt.xlabel('Full-image Dice');plt.ylabel('Patch Dice');plt.xlim(0,1);plt.ylim(0,1);plt.legend(frameon=False);save('04_paired_dice')
g=d.groupby('acquisition_group')[['full_image_dice','patch_common_dice']].mean(); short=[re.sub(' nanoparticles? on ',' / ',v) for v in g.index];plt.figure(figsize=(7,6));plt.imshow(g.values,aspect='auto',vmin=0,vmax=1,cmap='viridis');plt.yticks(range(len(g)),short,fontsize=8);plt.xticks([0,1],labels);plt.colorbar(label='Mean Dice');
for i,row in enumerate(g.values):
 for j,v in enumerate(row):plt.text(j,i,f'{v:.3f}',ha='center',va='center',color='white' if v<.5 else 'black')
save('05_group_heatmap')
plt.figure(figsize=(6,4));
for m,l in zip(methods,labels):
 for i,(group,row) in enumerate(g.iterrows()):
  if ' Au ' not in group:continue
  size=float(re.search(r'(\d+(?:p\d+)?)nm Au',group)[1].replace('p','.'));plt.scatter(size,row[m+'_dice'],label=l if i==0 else None,color='C'+str(methods.index(m)),alpha=.8)
plt.xlabel('Nominal Au size (nm)');plt.ylabel('Group mean Dice');plt.legend(frameon=False);plt.title('Exploratory comparison across acquisition groups');save('06_nominal_size')
bars('07_precision_recall',['Precision*','Recall'],[[d[m+'_'+k].mean() for k in ['precision','recall']] for m in methods],'Mean score',f"*Precision defined on {d.full_image_precision.count()} / {d.patch_common_precision.count()} images")
bars('08_failures',['Empty prediction','Zero Dice'],[[d[m+'_empty_prediction'].mean(),(d[m+'_dice']==0).mean()] for m in methods],'Fraction of images','Segmentation failures')
bars('09_pilot_heldout',['Pilot (n=9)',f'Held-out (n={len(d)})'],[[s['pilot_overall']['methods'][m]['metrics']['dice']['mean'],d[m+'_dice'].mean()] for m in methods],title='Development pilot versus held-out evaluation')
bars('10_averaging',['Image','Material','Acquisition group'],[[d[m+'_dice'].mean(),d.groupby('material')[m+'_dice'].mean().mean(),g[m+'_dice'].mean()] for m in methods],title='Effect of averaging methodology')
plt.figure(figsize=(6,4));plt.bar(['Ground truth','Full image','Patches'],[d.full_image_true_foreground_fraction.mean(),d.full_image_predicted_foreground_fraction.mean(),d.patch_common_predicted_foreground_fraction.mean()]);plt.ylabel('Mean foreground fraction');plt.ylim(0,.5);save('11_foreground_bias')
# Paired cluster bootstrap: sample whole acquisition folders with replacement.
rng=np.random.default_rng(42);q=d.groupby('acquisition_group').paired_dice_difference.agg(['sum','count','mean']);ix=rng.integers(0,len(q),(20000,len(q)));v=q.to_numpy()[ix];b=v[:,:,0].sum(1)/v[:,:,1].sum(1);c=v[:,:,2].mean(1)
result={'groups':len(q),'replicates':20000,'seed':42,'image_weighted_difference':float(d.paired_dice_difference.mean()),'image_weighted_interval':np.quantile(b,[.025,.975]).tolist(),'group_balanced_difference':float(q['mean'].mean()),'group_balanced_interval':np.quantile(c,[.025,.975]).tolist(),'leave_one_group_out_image_weighted':{k:float((q['sum'].sum()-r['sum'])/(q['count'].sum()-r['count'])) for k,r in q.iterrows()}}
(a.output/'uncertainty.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
