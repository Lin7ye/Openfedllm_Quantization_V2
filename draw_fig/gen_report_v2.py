"""Generate all tables and figures for V2 report."""
import json, re, os, glob, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 11, 'font.family': 'serif', 'axes.linewidth': 1.2,
    'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
    'figure.dpi': 150, 'legend.framealpha': 0.95,
})

BASE = 'report_v2_results'
for d in ['csv', 'md', 'figs']:
    os.makedirs(f'{BASE}/{d}', exist_ok=True)

V2 = 'output/v2_ablation'
EXP = {
    'A0': ('Baseline',    'A0_baseline'),
    'A1': ('Static-8b',   'A1_static8'),
    'A2': ('Static-4b',   'A2_static4'),
    'A3': ('GADBA',       'A3_gadba'),
    'A4': ('VAFA',        'A4_vafa'),
    'A5': ('AQC',         'A5_aqc'),
    'A6': ('GADBA+VAFA',  'A6_gadba_vafa'),
    'A7': ('FedQAT-V2',   'A7_full_v2'),
}
COLORS = {'A0':'#000000','A1':'#1565C0','A2':'#78909C','A3':'#2E7D32',
          'A4':'#E65100','A5':'#6A1B9A','A6':'#00838F','A7':'#C62828'}
LS = {'A0':'-','A1':'--','A2':':','A3':'-.','A4':'--','A5':':','A6':'-.','A7':'-'}
MK = {'A0':'o','A1':'s','A2':'D','A3':'^','A4':'v','A5':'P','A6':'X','A7':'*'}
LORA = 40_370_176

def ploss(p):
    if not os.path.exists(p): return []
    with open(p) as f: return [float(x) for x in re.findall(r"'loss': ([0-9.]+)", f.read())]

def ptrainloss(p):
    if not os.path.exists(p): return []
    with open(p) as f: return [float(x) for x in re.findall(r"'train_loss': ([0-9.]+)", f.read())]

def pgrad(p):
    if not os.path.exists(p): return []
    with open(p) as f: return [float(x) for x in re.findall(r"'grad_norm': ([0-9.]+)", f.read())]

def lj(pat):
    fs = glob.glob(pat, recursive=True)
    return json.load(open(fs[0])) if fs else None

def sm(d, w=0.5):
    s = [d[0]]
    for v in d[1:]: s.append(s[-1]*w + v*(1-w))
    return s

# ===== Collect data =====
data = {}
for eid, (name, edir) in EXP.items():
    log = f'{V2}/logs/{eid}.log'
    losses = ploss(log)
    tloss = ptrainloss(log)
    gn = pgrad(log)
    metrics = lj(f'{V2}/{edir}/**/v2_metrics.json')
    alloc = lj(f'{V2}/{edir}/**/qat_allocation_history.json')
    ref = tloss if tloss else losses
    l100 = ref[-100:] if len(ref)>=100 else ref
    g100 = gn[-100:] if len(gn)>=100 else gn

    ab = np.mean([m.get('avg_bitwidth',32) for m in metrics]) if metrics else 32
    crr = LORA*ab/8/1024**2
    tgb = crr*100/1024
    n8=n6=n4=0
    if alloc:
        ab2=[b for r in alloc for b in r.values()]
        n8=sum(1 for b in ab2 if b==8)/len(alloc)
        n6=sum(1 for b in ab2 if b==6)/len(alloc)
        n4=sum(1 for b in ab2 if b==4)/len(alloc)

    ws=[]
    if metrics and metrics[0].get('client_weights'):
        ws=[w for r in [m.get('client_weights',{}) for m in metrics] for w in r.values()]

    data[eid] = {
        'name':name,'losses':losses,'tloss':tloss,'grad':gn,'metrics':metrics,'alloc':alloc,
        'final':ref[-1] if ref else 0,'best':min(ref) if ref else 0,
        'mean100':np.mean(l100) if l100 else 0,'std100':np.std(l100) if l100 else 0,
        'lstd':np.std(losses[-100:]) if len(losses)>=100 else np.std(losses) if losses else 0,
        'gstd':np.std(g100) if g100 else 0,
        'ab':ab,'crr':crr,'tgb':tgb,'red':(1-ab/32)*100,
        'n8':n8,'n6':n6,'n4':n4,
        'ws':ws,'wavg':np.mean(ws) if ws else 0,'wvar':np.var(ws) if ws else 0,
    }

# ===== Tables =====
def wc(name,hdr,rows):
    with open(f'{BASE}/csv/{name}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(hdr);w.writerows(rows)
def wm(name,title,hdr,rows):
    with open(f'{BASE}/md/{name}.md','w') as f:
        f.write(f'## {title}\n\n|'+'|'.join(hdr)+'|\n|'+'|'.join(['---']*len(hdr))+'|\n')
        for r in rows: f.write('|'+'|'.join(r)+'|\n')

# Table 1
rows=[[e,d['name'],f"{d['final']:.4f}",f"{d['best']:.4f}",f"{d['mean100']:.4f}",f"{d['std100']:.4f}"] for e,d in data.items()]
wc('table1',['Exp','Method','Final_Loss','Best_Loss','Mean_Last100','Std_Last100'],rows)
wm('table1','Table 1: Convergence Statistics',['Exp','Method','Final Loss','Best Loss','Mean Last 100','Std Last 100'],rows)

# Table 2
rows=[[e,d['name'],f"{d['ab']:.2f}",f"{d['crr']:.2f}",f"{d['tgb']:.2f}",f"{d['red']:.1f}%"] for e,d in data.items()]
wc('table2',['Exp','Method','Avg_Bits','Comm_Round_MB','Total_GB','Reduction'],rows)
wm('table2','Table 2: Communication Statistics',['Exp','Method','Avg Bits','Per-Round MB','Total GB','Reduction'],rows)

# Table 3
rows=[[e,d['name'],f"{d['lstd']:.4f}",f"{d['gstd']:.4f}"] for e,d in data.items()]
wc('table3',['Exp','Method','Loss_Std','Grad_Std'],rows)
wm('table3','Table 3: Stability Statistics',['Exp','Method','Loss Std Last 100','Grad Norm Std'],rows)

# Table 4
rows=[[e,d['name'],f"{d['n8']:.0f}",f"{d['n6']:.0f}",f"{d['n4']:.0f}"] for e,d in data.items()]
wc('table4',['Exp','Method','Avg_8bit','Avg_6bit','Avg_4bit'],rows)
wm('table4','Table 4: GADBA Bit Allocation',['Exp','Method','Avg 8-bit','Avg 6-bit','Avg 4-bit'],rows)

# Table 9
rows=[[e,d['name'],f"{d['final']:.4f}",f"{d['tgb']:.2f}"] for e,d in data.items()]
wc('table9',['Exp','Method','Final_Loss','Total_GB'],rows)
wm('table9','Table 9: Efficiency Frontier',['Exp','Method','Final Loss','Total Comm GB'],rows)

print("Tables written!")

# ===== Figures =====
# Fig 1: Loss Curves
fig,ax=plt.subplots(figsize=(11,6.5))
for e,d in data.items():
    if not d['losses']: continue
    r=list(range(1,len(d['losses'])+1))
    ax.plot(r,d['losses'],color=COLORS[e],alpha=0.06,lw=0.4)
    ax.plot(r,sm(d['losses']),color=COLORS[e],ls=LS[e],lw=[2.5,2,2,2,1.8,1.8,1.8,2.8][list(EXP.keys()).index(e)],
            label=d['name'],marker=MK[e],markevery=max(1,len(r)//15),ms=5,mec='white',mew=0.5)
ax.set_xlabel('Training Step',fontsize=13);ax.set_ylabel('Training Loss',fontsize=13)
ax.set_title('FedQAT-Math V2: Training Convergence',fontsize=14,fontweight='bold',pad=12)
ax.legend(fontsize=9,loc='upper right',ncol=2);ax.grid(True,alpha=0.2);ax.set_xlim(left=0);ax.set_ylim(bottom=0)
plt.tight_layout()
for fmt in ['png','pdf']: plt.savefig(f'{BASE}/figs/fig1_loss.{fmt}',dpi=200,bbox_inches='tight')
plt.close()

# Fig 2: Bitwidth vs Round
fig,ax=plt.subplots(figsize=(10,5.5))
for e,d in data.items():
    if not d['metrics']: continue
    r=[m['round'] for m in d['metrics']]
    b=[m.get('avg_bitwidth',32) for m in d['metrics']]
    ax.plot(r,b,color=COLORS[e],ls=LS[e],lw=2,label=d['name'],marker=MK[e],markevery=max(1,len(r)//10),ms=4,mec='white')
ax.set_xlabel('Communication Round',fontsize=13);ax.set_ylabel('Average Bit-width',fontsize=13)
ax.set_title('Average Bit-width per Round',fontsize=14,fontweight='bold',pad=12)
ax.legend(fontsize=9,ncol=2);ax.grid(True,alpha=0.2)
plt.tight_layout()
for fmt in ['png','pdf']: plt.savefig(f'{BASE}/figs/fig2_bitwidth.{fmt}',dpi=200,bbox_inches='tight')
plt.close()

# Fig 3: Gradient Norm
fig,ax=plt.subplots(figsize=(10,5.5))
for e,d in data.items():
    if not d['metrics']: continue
    gn=[m.get('aqc_ema_gradient_norm',0) for m in d['metrics']]
    if max(gn)==0: continue
    r=[m['round'] for m in d['metrics']]
    ax.plot(r,gn,color=COLORS[e],ls=LS[e],lw=2,label=d['name'],marker=MK[e],markevery=max(1,len(r)//10),ms=4,mec='white')
ax.set_xlabel('Communication Round',fontsize=13);ax.set_ylabel('EMA Gradient Norm',fontsize=13)
ax.set_title('EMA Gradient Norm per Round',fontsize=14,fontweight='bold',pad=12)
ax.legend(fontsize=9,ncol=2);ax.grid(True,alpha=0.2)
plt.tight_layout()
for fmt in ['png','pdf']: plt.savefig(f'{BASE}/figs/fig3_gradient.{fmt}',dpi=200,bbox_inches='tight')
plt.close()

# Fig 4: Client Weights
fig,axes=plt.subplots(2,4,figsize=(16,8),sharey=True)
for idx,(e,d) in enumerate(EXP.items()):
    ax=axes[idx//4][idx%4]
    m=data[e]['metrics']
    if not m or not m[0].get('client_weights'):
        ax.text(0.5,0.5,'No data',ha='center',va='center',transform=ax.transAxes)
        ax.set_title(d[0]);continue
    r=[x['round'] for x in m]
    nc=len(m[0]['client_weights'])
    clrs=['#1976D2','#F57C00','#388E3C','#7B1FA2']
    for c in range(nc):
        ws=[x['client_weights'].get(str(c),0) for x in m]
        ax.plot(r,ws,color=clrs[c%4],lw=1.5,label=f'C{c}',marker='o',markevery=max(1,len(r)//10),ms=3)
    ax.set_title(d[0],fontsize=11,fontweight='bold');ax.set_xlabel('Round',fontsize=9)
    if idx%4==0: ax.set_ylabel('Weight',fontsize=10)
    ax.grid(True,alpha=0.2);ax.legend(fontsize=7)
plt.suptitle('VAFA: Client Aggregation Weights',fontsize=14,fontweight='bold',y=1.02)
plt.tight_layout()
for fmt in ['png','pdf']: plt.savefig(f'{BASE}/figs/fig4_weights.{fmt}',dpi=200,bbox_inches='tight')
plt.close()

# Fig 5: Pareto
fig,ax=plt.subplots(figsize=(9,6))
pts=[]
for e,d in data.items():
    if not d['metrics'] or not d['losses']: continue
    ax.scatter(d['tgb'],d['losses'][-1],color=COLORS[e],s=180,zorder=5,edgecolors='white',linewidths=1.5,marker=MK[e])
    ax.annotate(d['name'],(d['tgb'],d['losses'][-1]),textcoords="offset points",xytext=(8,5),fontsize=9)
    pts.append((d['tgb'],d['losses'][-1]))
pts.sort()
front=[];ml=float('inf')
for x,y in pts:
    if y<ml: front.append((x,y));ml=y
if front: ax.plot(*zip(*front),'k--',alpha=0.3,lw=1.5,label='Pareto Front')
ax.set_xlabel('Total Communication (GB, 100 rounds)',fontsize=12)
ax.set_ylabel('Final Training Loss',fontsize=12)
ax.set_title('Communication-Performance Pareto Frontier',fontsize=14,fontweight='bold',pad=12)
ax.legend(fontsize=10);ax.grid(True,alpha=0.2)
plt.tight_layout()
for fmt in ['png','pdf']: plt.savefig(f'{BASE}/figs/fig5_pareto.{fmt}',dpi=200,bbox_inches='tight')
plt.close()

print("All 5 figures written!")
