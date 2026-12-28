"""Export scientific figures from verified dev metrics; never use test scores."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cblue_project.expansion_data import read_json
from cblue_project.data import write_json


def plot(reports,models,output):
    reports,models,output=map(Path,(reports,models,output));output.mkdir(parents=True,exist_ok=True)
    old=read_json(reports/"previous_models_on_official_dev.json")
    ner,sr,mdc=[read_json(reports/(k+"_verification.json")) for k in ("imcs_ner","sr","mdc")]
    if not all(r.get("dev_reload_verified") for r in (ner,sr,mdc)):
        raise ValueError("Figures require successful checkpoint reload verification")
    cdn=read_json(reports.parent/"top10_20261029/cdn_dev_selection.json")
    rows=[("IMCS NER (micro F1)",old["ner"]["metric"]["micro_f1"],ner["dev_metrics"]["micro_f1"]),
          ("SR utterance (micro F1)",old["sr"]["utterance"]["micro_f1"],sr["dev_metrics"]["utterance"]["micro_f1"]),
          ("SR dialogue (micro F1)",old["sr"]["dialogue"]["micro_f1"],sr["dev_metrics"]["dialogue"]["micro_f1"]),
          ("CDN (micro F1)",cdn["lexical_baseline"]["micro_f1"],cdn["micro_f1"]),
          ("Clinical finding (macro F1)",mdc["majority_dev"]["macro_f1"],mdc["dev_metrics"]["macro_f1"])]
    write_json(output/"dev_comparison_data.json",{"split":"official development set","rows":rows,
        "baseline":"frozen old NER/SR checkpoints; lexical CDN; train-majority clinical finding",
        "selected":"official-annotation training for NER/SR; unchanged dev-verified CDN; fixed clinical-finding SVM",
        "test_selection":False})
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(figsize=(10,5.2));y=np.arange(len(rows));height=.33
    for shift,index,color,label in [(-height/2,1,"#8a97a7","Baseline"),(height/2,2,"#2468ad","Selected model")]:
        values=[r[index]*100 for r in rows]
        ax.barh(y+shift,values,height,color=color,label=label)
        for position,value in zip(y+shift,values):ax.text(value+.6,position,f"{value:.2f}",va="center",fontsize=9)
    ax.set_yticks(y,[r[0] for r in rows]);ax.invert_yaxis();ax.set_xlim(0,103)
    ax.set_xlabel("F1 (%) within each task");ax.set_title("Models compared on current official development annotations",pad=15)
    ax.grid(axis="x",alpha=.18);ax.set_axisbelow(True);ax.legend(loc="lower right",frameon=False)
    fig.text(.02,.02,"Baselines: old checkpoints (NER/SR), lexical retrieval (CDN), train majority (clinical finding).\nNER/SR gains include updated training annotations and symptom vocabulary; no hidden-test selection.",fontsize=8,color="#4d5662")
    fig.tight_layout(rect=(0,.08,1,1))
    for suffix in ("png","svg"):fig.savefig(output/("dev_comparison."+suffix),dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    history=read_json(models/"imcs_ner_seed42/history.json")
    axes[0].plot([r["epoch"] for r in history],[r["micro_f1"]*100 for r in history],marker="o",color="#2468ad")
    axes[0].set_title("NER: dev micro F1")
    history=read_json(models/"symptom_seed42/history.json")
    for level,color in (("utterance","#2468ad"),("dialogue","#cc7924")):
        axes[1].plot([r["epoch"] for r in history],[r[level]["micro_f1"]*100 for r in history],marker="o",label=level,color=color)
    axes[1].set_title("SR: dev micro F1");axes[1].legend(frameon=False)
    for ax in axes:ax.set_xlabel("Epoch");ax.set_ylabel("F1 (%)");ax.grid(alpha=.2)
    fig.suptitle("Learning curves on the current official development set");fig.tight_layout()
    for suffix in ("png","svg"):fig.savefig(output/("learning_curves."+suffix),dpi=180)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("reports","models","output"):p.add_argument("--"+name,required=True)
    a=p.parse_args();plot(a.reports,a.models,a.output)
