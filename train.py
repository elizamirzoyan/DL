"""One reproducible sequential run; test and validation modes are separate."""
import argparse
import csv
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from data import build_tasks, task_loader
from model import SmallCNN, count_params
from ewc import compute_fisher, EWC
from replay import ReplayBuffer

METHODS = ("finetune", "ewc", "replay")

def set_seed(seed, threads):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)

@torch.no_grad()
def task_acc(model, dataset, device):
    model.eval()
    correct = 0
    for x,y in task_loader(dataset, 256):
        pred = model(x.to(device)).argmax(1)  # all ten outputs; no task ID
        correct += (pred == y.to(device)).sum().item()
    return correct / len(dataset)

def run(cfg, method, seed, lam=None, capacity=None, split="test", device_name="auto"):
    set_seed(seed, cfg["train"]["cpu_threads"])
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if device_name == "auto" else device_name)
    tasks = build_tasks(cfg["data"], "train")
    num_tasks = len(tasks)
    model = SmallCNN(num_classes=10, **cfg["model"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    ewc = EWC() if method == "ewc" else None
    if ewc and lam is None:
        raise ValueError("--lambda_ is required for EWC; choose on validation first.")
    memory = ReplayBuffer(capacity, 10, seed+9000) if method == "replay" else None
    checkpoints = []
    steps, samples = 0, 0
    print(f"{split} {method}, seed={seed}, lambda={lam}, buffer={capacity}, "
          f"{count_params(model):,} params on {device}", flush=True)
    for t, task in enumerate(tasks):
        loader = task_loader(task["train"], cfg["train"]["batch_size"],
                             shuffle=True, seed=seed+100*t)
        for _ in range(cfg["train"]["epochs"]):
            model.train()
            for x,y in loader:
                if memory is not None:
                    x,y = memory.mix_batch(x,y,cfg["replay"]["mix_ratio"])
                x,y = x.to(device),y.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x),y)
                if ewc is not None:
                    loss = loss + ewc.penalty(model,lam)
                loss.backward()
                opt.step()
                steps += 1
                samples += len(y)
        checkpoints.append({n:p.detach().cpu().clone() for n,p in model.state_dict().items()})
        if t < num_tasks-1:
            if ewc is not None:
                loader = task_loader(task["train"], cfg["ewc"]["fisher_batch_size"],
                                     shuffle=True, seed=seed+5000+t)
                ewc.add_task(model, compute_fisher(model,loader,device,cfg["ewc"]["fisher_samples"]))
            if memory is not None:
                memory.add_task(task["train"])
        print(f"  trained task {t+1}/{num_tasks}", flush=True)
    # Evaluate saved checkpoints only after the entire run is trained.
    eval_sets = (build_tasks(cfg["data"], "test") if split == "test"
                 else [t["val"] for t in tasks])
    matrix = np.full((num_tasks,num_tasks),np.nan)
    for t, ckpt in enumerate(checkpoints):
        model.load_state_dict(ckpt)
        for j in range(t+1):
            matrix[t,j] = task_acc(model,eval_sets[j],device)
    final = matrix[-1]
    # Forgetting is the maximum observed accuracy minus the final accuracy.
    # Including the final checkpoint in the maximum makes the drop nonnegative.
    forgetting = np.mean([np.max(matrix[j:,j])-final[j] for j in range(num_tasks-1)])
    row = dict(split=split,method=method,seed=seed,lambda_=lam if ewc else "",
               buffer_size=capacity if method=="replay" else "",
               epochs=cfg["train"]["epochs"],optimizer_steps=steps,
               training_examples=samples,final_avg_acc=float(final.mean()),
               forgetting=float(forgetting))
    row.update({f"acc_task{i+1}":float(a) for i,a in enumerate(final)})
    print(f"  final avg={row['final_avg_acc']:.4f}, forgetting={forgetting:.4f}",flush=True)
    return row,matrix

def save_run(row,matrix,out_dir):
    out_dir = Path(out_dir)
    matrices = out_dir/"matrices"
    matrices.mkdir(parents=True,exist_ok=True)
    tag = f"{row['split']}_{row['method']}_seed{row['seed']}"
    if row["method"]=="ewc": tag += f"_lambda{row['lambda_']:g}"
    if row["method"]=="replay": tag += f"_buffer{row['buffer_size']}"
    path = out_dir/("validation.csv" if row["split"]=="val" else "results.csv")
    # Replace the exact run if intentionally rerun, rather than duplicating rows.
    old = []
    if path.exists():
        with path.open(newline="") as f:
            old = list(csv.DictReader(f))
    keys = ["split","method","seed","lambda_","buffer_size"]
    identity = tuple(str(row[k]) for k in keys)
    old = [r for r in old if tuple(r[k] for k in keys)!=identity]
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        w.writeheader(); w.writerows(old); w.writerow(row)
    np.save(matrices/f"{tag}.npy",matrix)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--config",default="config.yaml")
    ap.add_argument("--method",choices=METHODS,required=True)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--lambda_",type=float,default=None)
    ap.add_argument("--buffer_size",type=int,default=None)
    ap.add_argument("--split",choices=["val","test"],default="val")
    ap.add_argument("--out",default="results")
    ap.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    args=ap.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    capacity=args.buffer_size or cfg["replay"]["buffer_size"]
    if args.method=="ewc" and args.split=="test":
        selection=json.loads((Path(args.out)/"selection.json").read_text())
        if args.lambda_ != selection["selected_lambda"]:
            ap.error("Test EWC must use the validation-selected lambda.")
    row,matrix=run(cfg,args.method,args.seed,args.lambda_,capacity,args.split,args.device)
    save_run(row,matrix,args.out)

if __name__=="__main__":
    main()
