"""Build a three-page PDF report strictly from the saved experiment outputs."""
import argparse,json
from pathlib import Path
import pandas as pd
import yaml
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from xml.sax.saxutils import escape

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="results")
    p.add_argument("--author",default="Eliza")
    args=p.parse_args()
    out=Path(args.out)
    cfg=yaml.safe_load((out/"config_used.yaml").read_text())
    sel=json.loads((out/"selection.json").read_text())
    summary=pd.read_csv(out/"summary_table.csv").set_index("method")
    val=pd.read_csv(out/"validation.csv")
    runs=pd.read_csv(out/"results.csv")
    ab=pd.read_csv(out/"ablation.csv")
    label={"finetune":"Fine-tuning","ewc":"EWC","replay":"Replay (200)"}
    def pct(x): return f"{100*x:.2f}"
    def spread(m,s): return f"{pct(m)} ± {pct(s)}"
    def acc(m): return summary.loc[m,"avg_acc_mean"]
    def forg(m): return summary.loc[m,"forget_mean"]
    winner=summary.avg_acc_mean.idxmax()
    minforget=summary.forget_mean.idxmin()
    base=acc("finetune")
    a,b,c=acc("finetune"),acc("ewc"),acc("replay")
    last={m:runs[(runs.method==m)&((runs.method!="replay")|(runs.buffer_size==cfg["replay"]["buffer_size"]))].acc_task5.mean() for m in label}
    old={m:runs[(runs.method==m)&((runs.method!="replay")|(runs.buffer_size==cfg["replay"]["buffer_size"]))][[f"acc_task{i}" for i in range(1,5)]].to_numpy().mean() for m in label}
    styles=getSampleStyleSheet()
    navy=colors.HexColor("#162B3D"); teal=colors.HexColor("#147D82")
    styles.add(ParagraphStyle(name="Title2",fontName="Helvetica-Bold",fontSize=23,leading=27,textColor=navy,spaceAfter=10))
    styles.add(ParagraphStyle(name="SmallLabel",fontName="Helvetica-Bold",fontSize=9,leading=12,textColor=teal,spaceAfter=7))
    styles.add(ParagraphStyle(name="Heading2x",fontName="Helvetica-Bold",fontSize=13,leading=16,textColor=navy,spaceBefore=12,spaceAfter=6))
    styles.add(ParagraphStyle(name="Bodyx",fontName="Helvetica",fontSize=10.5,leading=14.4,textColor=colors.HexColor("#243544"),spaceAfter=7))
    styles.add(ParagraphStyle(name="Captionx",fontName="Helvetica",fontSize=9,leading=12,textColor=colors.HexColor("#50616E"),spaceBefore=5,spaceAfter=8))
    story=[]
    def text(s,style="Bodyx"):story.append(Paragraph(s,styles[style]))
    def section(s):text(s,"Heading2x")
    def caption(s):text(s,"Captionx")
    def table(rows,widths):
        t=Table(rows,colWidths=widths,hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND",(0,0),(-1,0),navy),("TEXTCOLOR",(0,0),(-1,0),colors.white),
            ("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("FONTNAME",(0,1),(-1,-1),"Helvetica"),
            ("FONTSIZE",(0,0),(-1,-1),10),("TOPPADDING",(0,0),(-1,-1),8),
            ("BOTTOMPADDING",(0,0),(-1,-1),8),("VALIGN",(0,0),(-1,-1),"MIDDLE"),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#EDF4F5"),colors.white]),
            ("ALIGN",(1,0),(-1,-1),"RIGHT"),("LINEBELOW",(0,-1),(-1,-1),.5,colors.HexColor("#C9D7DD"))
        ]))
        story.append(t);story.append(Spacer(1,7))
    text("DEEP LEARNING  /  INDEPENDENT WORK","SmallLabel")
    text("Catastrophic forgetting on<br/>Split-Fashion-MNIST","Title2")
    if args.author:text("Author: "+escape(args.author),"SmallLabel")
    section("1. Question")
    text("How much does a convolutional network forget earlier classes when trained on five sequential Fashion-MNIST tasks, and how effectively do elastic weight consolidation (EWC) and a fixed small replay buffer reduce that forgetting?")
    section("2. Experimental setup")
    text("<b>Data.</b> Fashion-MNIST contains ten clothing classes. Five sequential tasks consist of adjacent class-ID pairs: T-shirt/top–Trouser; Pullover–Dress; Coat–Sandal; Shirt–Sneaker; Bag–Ankle boot. The fixed stratified split (seed 2026) reserves 600 training images per class for validation; 1,500 examples per class are sampled from the remaining training data. The untouched official test split has 1,000 images per class. All methods use the same pool of 15,000 training images and 6,000 validation images.")
    text("<b>Network and budget.</b> A shared 26,698-parameter CNN uses two 3 × 3 convolutional layers (8 and 16 channels), ReLU, 2 × 2 max pooling, and fully connected layers of width 32 and 10. Inputs use fixed Fashion-MNIST normalization (mean 0.2860, SD 0.3530). Adam uses learning rate 0.001, batch size 128 and three epochs per task. Each run makes "+f"{int(runs.optimizer_steps.iloc[0]):,}"+" optimizer updates on "+f"{int(runs.training_examples.iloc[0]):,}"+" image presentations. Model initialization and ordering use seeds "+", ".join(map(str,cfg["seeds"]))+".")
    text("<b>Fine-tuning (baseline).</b> Sequential cross-entropy training without protecting previous knowledge. A single ten-class head is trained and evaluated without receiving the task identity.")
    text("<b>EWC.</b> After each nonfinal task, estimate the diagonal Fisher using 256 randomly drawn training inputs and labels sampled from the model probabilities. The estimate averages squared per-example score gradients. Future losses add the EWC penalty:<br/><b>(lambda / 2) × sum<sub>t,i</sub> F<sub>t,i</sub> (theta<sub>i</sub> - theta*<sub>t,i</sub>)<super>2</super></b>, where t indexes earlier tasks, i indexes parameters, theta* is the stored parameter anchor and F is the estimated Fisher diagonal.")
    text("<b>Replay.</b> A capacity-200 buffer stores 20 examples per class, sampled from the task training set. After the first task, approximately half of each batch is replaced by buffer samples (with replacement when necessary); batch size and number of updates stay fixed. Earlier tasks retain their reserved quotas; the maximum active memory during task 5 is 160 examples (eight previous classes).")
    story.append(PageBreak())
    text("RESULTS  /  MAIN COMPARISON","SmallLabel")
    section("3. Validation and final test results")
    vals="; ".join(f"{r.lambda_:g}: {pct(r.final_avg_acc)}%" for r in val.itertuples(index=False))
    text(f"The EWC penalty strength was selected using mean final validation accuracy (seed {sel['tuning_seed']}). Candidate lambda values and validation accuracies were {vals}. Lambda = <b>{sel['selected_lambda']:g}</b> was chosen before any final test evaluation. No test scores were used to choose configurations.")
    text("After training, the five saved checkpoints were evaluated on every task seen up to that point, using all ten output logits. Final accuracy averages all five tasks; forgetting averages the largest observed decline from each earlier task's best accuracy to its final accuracy (the last task is excluded).")
    table([["Method","Final accuracy (%)","Forgetting (pp)","Seeds"]]+[
        [label[m],spread(acc(m),summary.loc[m,"avg_acc_std"]),spread(forg(m),summary.loc[m,"forget_std"]),str(int(summary.loc[m,"n"]))]
        for m in ("finetune","ewc","replay")],[138,129,128,62])
    caption("Table 1. Test mean ± sample standard deviation across two independent training seeds. Higher accuracy and lower forgetting are preferable; pp = percentage points.")
    story.append(Image(str(out/"forgetting_curve.png"),width=475,height=196.5))
    caption("Figure 1. Mean accuracy on seen tasks (left) and mean forgetting of earlier tasks (right) as training proceeds. Shading denotes ± one sample standard deviation across seeds, clipped to the possible range. Forgetting before there are earlier tasks is defined as zero.")
    text(f"Fine-tuning retained {pct(a)}% final average accuracy. EWC achieved {pct(b)}% ({100*(b-a):+.2f} pp relative to fine-tuning); replay reached {pct(c)}% ({100*(c-a):+.2f} pp). {label[minforget]} had the lowest mean forgetting ({pct(forg(minforget))} pp).")
    story.append(PageBreak())
    text("DISCUSSION  /  ABLATION","SmallLabel")
    section("4. Extra experiment: replay capacity")
    text("The same training protocol was repeated with smaller and larger memory budgets using seed 42. This is an exploratory single-seed ablation; the capacity-200 entry is the matching main run rather than a third independent run.")
    table([["Buffer (examples)","Final accuracy (%)","Forgetting (pp)"]]+[
        [str(int(r.buffer_size)),pct(r.final_avg_acc),pct(r.forgetting)] for r in ab.itertuples(index=False)],[157,142,158])
    caption("Table 2. Replay capacity ablation (one seed). All other settings remain fixed.")
    bestab=ab.loc[ab.final_avg_acc.idxmax()]
    text(f"The highest final accuracy in this ablation occurred at capacity {int(bestab.buffer_size)} ({pct(bestab.final_avg_acc)}%). Larger memory stores more diverse old-class exemplars. Forgetting is measured relative to each run's own peak; a smaller drop need not mean better learning. One seed cannot establish a reliable capacity effect.")
    section("5. Discussion")
    text(f"The fine-tuning baseline illustrates interference: gradients from a new task change weights needed by old tasks, with no old examples to oppose the update. Its final accuracy on the first four tasks averaged {pct(old['finetune'])}%, while the final task averaged {pct(last['finetune'])}%. Because class identity is not supplied, the global classifier can also become biased toward the newest classes.")
    text(f"EWC penalizes changes to parameters estimated to be important by the Fisher. Unlike replay, it does not retain old inputs or directly train against old-class errors. Its earlier-task mean was {pct(old['ewc'])}% and its final-task mean {pct(last['ewc'])}%. The method may preserve some earlier classes while failing to retain others; its large forgetting spread indicates seed sensitivity. The diagonal approximation discards parameter correlations and the Fisher is local to each stored anchor.")
    text(f"Replay explicitly restores earlier examples to the loss, giving gradients for old classes and encouraging global calibration. It retained {pct(old['replay'])}% on earlier tasks and {pct(last['replay'])}% on the last task. Its matched-batch budget trades new-task exposures for rehearsal. The benefit is not uniform across tasks, so replay reduces rather than solves forgetting.")
    text("<b>Limitations.</b> The experiment uses one dataset, a single fixed task order, a deliberately small CNN and a subset of the training split. Only two main seeds were used; the validation choice and ablation rely on one seed. EWC also requires extra Fisher computations and stores parameter/Fisher tensors, whereas replay stores images; equal optimizer-update budgets do not imply equal wall-clock or memory costs.")
    section("6. Conclusion")
    text(f"After five tasks, unprotected fine-tuning lost {pct(forg('finetune'))} percentage points on earlier tasks. EWC lost {pct(forg('ewc'))} points and replay lost {pct(forg('replay'))} points. In this class-incremental setting, {label[winner]} achieved the highest final average accuracy ({pct(acc(winner))}%). The comparison answers the question under the specified dataset, budget and architecture rather than establishing a universal ranking.")
    caption("References: Kirkpatrick et al. (2017), Overcoming catastrophic forgetting in neural networks, PNAS 114(13), 3521–3526. Xiao, Rasul & Vollgraf (2017), Fashion-MNIST, arXiv:1708.07747. PyTorch and torchvision documentation (see repository README).")
    def footer(canvas,doc):
        canvas.setStrokeColor(colors.HexColor("#D6E0E4"))
        canvas.line(50,43,A4[0]-50,43)
        canvas.setFillColor(colors.HexColor("#50616E"));canvas.setFont("Helvetica",8)
        canvas.drawString(50,29,"Catastrophic forgetting  |  Fashion-MNIST")
        canvas.drawRightString(A4[0]-50,29,f"{doc.page}")
    doc=SimpleDocTemplate(str(out/"report.pdf"),pagesize=A4,rightMargin=50,leftMargin=50,
                          topMargin=42,bottomMargin=55,title="Catastrophic forgetting on Split-Fashion-MNIST", author=args.author)
    doc.build(story,onFirstPage=footer,onLaterPages=footer)

if __name__=="__main__":
    main()
