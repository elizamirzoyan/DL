# Catastrophic forgetting on Split-Fashion-MNIST

**Author:** Eliza

**Question:** How much does a CNN forget earlier classes when trained sequentially on five Fashion-MNIST tasks, and how well do elastic weight consolidation (EWC) and a 200-example replay buffer prevent forgetting?

## Reproduce

Python 3.10+; PyTorch 2.0+ (for `torch.func`). Run from this repository directory. A CPU is sufficient; CUDA is used automatically if available. For exact comparison with the included CPU results, use CPU and the package versions in `results/environment.json`.

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_core
python run_all.py --device cpu --out reproduced
```

On Linux/macOS, `bash run_all.sh --device cpu --out reproduced` is equivalent. On Colab use the already installed compatible PyTorch and torchvision; the default `--device auto` selects CUDA if available. The output directory must be empty or not yet exist (existing results are never silently deleted). The command downloads Fashion-MNIST if necessary, performs validation-only EWC tuning, freezes the selected lambda and runs the final test suite, then writes all CSVs, figures and the PDF report. The original dataset is not included in this archive. CPU results are repeatable in the tested environment; different accelerators or library versions can produce numerical differences.

To regenerate the existing report with your name:

```bash
python make_report.py --out results --author Eliza
```

To run a single validation experiment:

```bash
python train.py --method ewc --seed 42 --lambda_ 1000 --split val --out sandbox_run
python train.py --method replay --seed 42 --buffer_size 200 --split val --out sandbox_run
```

For standalone EWC test runs, `--out` must contain the locked `selection.json` and the lambda must equal its selected value. The full pipeline is preferred for final test numbers.

## Experimental design

- Official Fashion-MNIST: five tasks with global label pairs (0,1), (2,3), (4,5), (6,7), (8,9). The fixed stratified split reserves 600 validation items/class and samples 1,500 training items/class from the remaining official training images. Official test contains 1,000 items/class.
- Single class-incremental 10-class output head (no task identity at inference). All methods use the same CNN, initial weights per seed, data pool, Adam optimizer, learning rate 0.001, 128-example batch, and 3 epochs per task (360 optimizer updates, 45,000 image presentations per run).
- Fine-tuning: sequential cross-entropy without protection.
- EWC: Monte Carlo diagonal predictive Fisher, averaging **squared per-example score gradients** for 256 randomly selected inputs from each nonfinal task. Loss is cross-entropy plus `(lambda/2) * sum_tasks sum_params F * (theta - theta_star)^2`. Train full sequences with each candidate lambda in [10,100,1000,10000] and choose the highest final validation accuracy, with a tie favoring the smaller value. No test scores enter selection.
- Replay: balanced fixed maximum capacity of 200 total examples, reserving 20 per class (at most 160 previous-class examples during the fifth task; no buffer update is needed after the final task). After the first task, half of each current batch is replaced with old examples (sampling with replacement if needed). Thus the number and sizes of optimizer batches are matched, though replay sees fewer new examples.
- Final comparisons: seeds 42 and 123; report mean and sample standard deviation. Extra experiment: replay capacity 50 and 500 with seed 42; compare against that seed's capacity-200 run. No final test scores are used to revise configurations.
- The final test evaluation is performed after training on each saved task checkpoint; the accuracy matrix has NaN for not-yet-seen tasks. Final accuracy = mean across all 5 held-out tasks. Forgetting = mean of (best observed accuracy minus final accuracy) for the first four tasks; this measures decline, not absolute learning ability.

## Included measured results

The selected lambda was 1000 (31.98% mean final validation accuracy).

| Method | Final average accuracy (%) | Forgetting (percentage points) |
|---|---:|---:|
| Fine-tuning | 19.45 ± 0.35 | 83.52 ± 15.69 |
| EWC | 30.19 ± 2.45 | 68.36 ± 24.17 |
| Replay (200) | 47.35 ± 7.50 | 40.38 ± 4.56 |

Replay produced the highest final accuracy and lowest mean forgetting under this protocol. The single-seed ablation yielded 25.49%, 42.05%, and 54.90% final accuracy for capacities 50, 200, and 500 respectively. These are measured values, not expectations; the sample of seeds is small, so strong generalizations are unwarranted.

## Files

- `config.yaml`: all experiment settings.
- `download_data.py`, `data.py`, `model.py`: data and shared architecture.
- `ewc.py`, `replay.py`: implementations of the two methods.
- `train.py`: training CLI and metrics; `run_all.py` and `run_all.sh`: full experiment.
- `test_core.py`: unit checks for per-example Fisher, EWC penalty and replay capacity.
- `analyze.py`, `make_report.py`: analysis and report generation.
- `results/results.csv`: one row per final test run, including ablations.
- `results/validation.csv`: one row per validation-only tuning run; `selection.json`: chosen lambda.
- `results/matrices/`: one matrix per run, uniquely named.
- `results/summary_table.csv`, `ablation.csv`, `curves.csv`: aggregated measurements.
- `results/forgetting_curve.png`, `task_trajectories.png`: figures; `results/report.pdf`: three-page report.

## Sources and assistance

- Kirkpatrick et al. (2017), "Overcoming catastrophic forgetting in neural networks", *PNAS* 114(13), 3521–3526. https://doi.org/10.1073/pnas.1611835114
- Xiao, Rasul & Vollgraf (2017), "Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms". https://arxiv.org/abs/1708.07747
- PyTorch basics, training loop: https://pytorch.org/tutorials/beginner/basics/optimization_tutorial.html
- PyTorch function transforms: https://pytorch.org/docs/stable/func.html ; torchvision FashionMNIST loader: https://pytorch.org/vision/stable/generated/torchvision.datasets.FashionMNIST.html
- The original project was revised with ChatGPT assistance, including the Fisher calculation, data/validation protocol, replay budget, run orchestration, tests, and report preparation. The included numbers were obtained by executing the revised PyTorch pipeline. Review the code and report, verify source/assistance disclosures for any earlier work, and understand the methods before submission.

## Limitations

A single dataset and fixed task order, compact architecture, reduced training subset, two final seeds, one tuning and ablation seed; EWC uses additional Fisher computation, and replay/EWC memory costs are not directly equalized.

## Verification

The three core-method unit tests passed. The full CPU pipeline was run twice: the validation CSV, test CSV, summary CSV and all 12 saved accuracy matrices matched exactly across the two runs. The report was generated from these CSVs and visually checked.
