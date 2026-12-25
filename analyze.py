"""Aggregate locked final runs; generate learning/forgetting curves."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

LABELS={"finetune":"Fine-tuning","ewc":"EWC","replay":"Replay"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="results")
    args=p.parse_args()
    out=Path(args.out)
    cfg=yaml.safe_load((out/"config_used.yaml").read_text())
    sel=json.loads((out/"selection.json").read_text())
    df=pd.read_csv(out/"results.csv")
    main=df[(df.method!="replay") | (df.buffer_size==cfg["replay"]["buffer_size"])].copy()
    main=main[(main.method!="ewc") | (main.lambda_==sel["selected_lambda"])]
    for method in LABELS:
        assert sorted(main[main.method==method].seed)==sorted(cfg["seeds"]), f"Missing or duplicate {method} runs"
    assert df.optimizer_steps.nunique()==1 and df.training_examples.nunique()==1
    summary=main.groupby("method",sort=False).agg(
        n=("seed","count"),
        avg_acc_mean=("final_avg_acc","mean"),avg_acc_std=("final_avg_acc","std"),
        forget_mean=("forgetting","mean"),forget_std=("forgetting","std")
    ).reset_index()
    summary.to_csv(out/"summary_table.csv",index=False)
    print(summary.to_string(index=False))
    ablation=df[(df.method=="replay") & (df.seed==cfg["seeds"][0])].sort_values("buffer_size")
    ablation[["seed","buffer_size","final_avg_acc","forgetting"]].to_csv(out/"ablation.csv",index=False)
    colors={"finetune":"#4B5563","ewc":"#147D82","replay":"#CF6A29"}
    n=cfg["data"]["num_tasks"]
    curves=[]
    fig,axes=plt.subplots(1,2,figsize=(8.7,3.6),sharex=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.19,top=.83,wspace=.34)
    for method,label in LABELS.items():
        matrices=[]
        for row in main[main.method==method].itertuples(index=False):
            name=f"test_{method}_seed{row.seed}"
            if method=="ewc": name+=f"_lambda{sel['selected_lambda']:g}"
            if method=="replay": name+=f"_buffer{cfg['replay']['buffer_size']}"
            m=np.load(out/"matrices"/f"{name}.npy")
            assert m.shape==(n,n)
            assert np.allclose(m[-1].mean(),row.final_avg_acc)
            assert np.allclose(np.mean([m[j:,j].max()-m[-1,j] for j in range(n-1)]),row.forgetting)
            matrices.append(m)
        acc=np.array([[np.mean(m[t,:t+1]) for t in range(n)] for m in matrices])*100
        forget=np.array([[0]+[np.mean([np.max(m[j:t+1,j])-m[t,j] for j in range(t)]) for t in range(1,n)] for m in matrices])*100
        for t in range(n):
            curves.append(dict(method=method,task_index=t+1,
                seen_acc_mean=acc[:,t].mean(),seen_acc_std=acc[:,t].std(ddof=1),
                forgetting_mean=forget[:,t].mean(),forgetting_std=forget[:,t].std(ddof=1)))
        for ax,metric in zip(axes,[acc,forget]):
            x=np.arange(1,n+1)
            mean=metric.mean(axis=0); sd=metric.std(axis=0,ddof=1)
            ax.plot(x,mean,color=colors[method],lw=2,marker="o",label=label)
            ax.fill_between(x,np.clip(mean-sd,0,100),np.clip(mean+sd,0,100),color=colors[method],alpha=.14)
    for ax, title, ylabel in zip(axes,["Mean accuracy on seen tasks","Mean forgetting of earlier tasks"],["Test accuracy (%)","Accuracy lost (percentage points)"]):
        ax.set_title(title,fontsize=11,fontweight="bold")
        ax.set_ylabel(ylabel,fontsize=9)
        ax.set_xlabel("Tasks completed",fontsize=9)
        ax.set_xticks(range(1,n+1)); ax.set_ylim(0,103)
        ax.grid(axis="y",alpha=.25)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",bbox_to_anchor=(.5,1.015),ncol=3,frameon=False,fontsize=9)
    fig.savefig(out/"forgetting_curve.png",dpi=200)
    plt.close(fig)
    pd.DataFrame(curves).to_csv(out/"curves.csv",index=False)
    # Per-task trajectories, useful for reviewing which tasks are forgotten.
    fig,axes=plt.subplots(1,3,figsize=(10,3.4),sharex=True,sharey=True)
    task_colors=plt.cm.viridis(np.linspace(.1,.9,n))
    for ax,(method,label) in zip(axes,LABELS.items()):
        mats=[]
        for seed in cfg["seeds"]:
            tag=f"test_{method}_seed{seed}"
            if method=="ewc":tag+=f"_lambda{sel['selected_lambda']:g}"
            if method=="replay":tag+=f"_buffer{cfg['replay']['buffer_size']}"
            mats.append(np.load(out/"matrices"/f"{tag}.npy"))
        mats=np.array(mats)
        for j in range(n):
            ax.plot(range(j+1,n+1),mats[:,j:,j].mean(0)*100,"o-",color=task_colors[j],label=f"Task {j+1}",lw=1.5,ms=4)
        ax.set_title(label);ax.set_xlabel("Tasks completed");ax.set_xticks(range(1,n+1))
        ax.grid(axis="y",alpha=.25);ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Test accuracy (%)");axes[0].set_ylim(0,103)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="upper center",ncol=n,frameon=False)
    fig.tight_layout(rect=(0,0,1,.88))
    fig.savefig(out/"task_trajectories.png",dpi=180);plt.close(fig)

if __name__=="__main__":
    main()
