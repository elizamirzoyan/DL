"""Download, tune using validation, run final experiments, generate report."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import platform
import importlib.metadata
import yaml
from train import run, save_run

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="config.yaml")
    p.add_argument("--out",default="results")
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    args=p.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text())
    out=Path(args.out)
    if out.exists() and any(out.iterdir()):
        p.error("Output directory is nonempty. Choose a new --out directory to reproduce.")
    out.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(args.config,out/"config_used.yaml")
    environment = {"python": platform.python_version(), "platform": platform.platform(),
        "requested_device": args.device, "packages": {name: importlib.metadata.version(name)
        for name in ("torch","torchvision","numpy","pandas","matplotlib","PyYAML","reportlab")}}
    (out/"environment.json").write_text(json.dumps(environment,indent=2))
    subprocess.run([sys.executable,"download_data.py","--config",args.config],check=True)
    tuning=[]
    for lam in cfg["ewc"]["lambdas"]:
        row,matrix=run(cfg,"ewc",cfg["ewc"]["tuning_seed"],float(lam),split="val",device_name=args.device)
        save_run(row,matrix,out)
        tuning.append(row)
    # Max validation final average accuracy; ties prefer smaller lambda.
    best=max(tuning,key=lambda r:(r["final_avg_acc"],-r["lambda_"]))
    (out/"selection.json").write_text(json.dumps({"selected_lambda":best["lambda_"],
        "validation_accuracy":best["final_avg_acc"],"tuning_seed":cfg["ewc"]["tuning_seed"]},indent=2))
    print(f"Selected lambda = {best['lambda_']:g} on validation only.",flush=True)
    # Freeze method configurations before evaluating official test data.
    for seed in cfg["seeds"]:
        for method in ("finetune","ewc","replay"):
            row,matrix=run(cfg,method,seed,best["lambda_"] if method=="ewc" else None,
                           cfg["replay"]["buffer_size"],"test",args.device)
            save_run(row,matrix,out)
    for capacity in cfg["replay"]["ablation_sizes"]:
        row,matrix=run(cfg,"replay",cfg["seeds"][0],capacity=capacity,split="test",device_name=args.device)
        save_run(row,matrix,out)
    subprocess.run([sys.executable,"analyze.py","--out",str(out)],check=True)
    subprocess.run([sys.executable,"make_report.py","--out",str(out)],check=True)

if __name__=="__main__":
    main()
