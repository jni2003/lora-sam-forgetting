# LoRA Forgetting and Sharpness-Aware Pretraining

**Contents**
- [Motivation and Central Hypothesis](#central-hypothesis)
- [Main Findings](#results)
- [Experiments](#experiments)
- [Setup/Reproduction](#setup)

<a id="central-hypothesis"></a>

Tests whether models pretrained with sharpness-aware minimization (SAM) forget less after LoRA fine-tuning, and whether that happens through fewer intruder dimensions or through flatter curvature along them. Building on Watts et al. (2026), *Sharpness-Aware Pretraining Mitigates Catastrophic Forgetting*, and Shuttleworth et al. (2025), *LoRA vs Full Fine-tuning: An Illusion of Equivalence*,
I explore:
1. **Does SAM pretraining reduce forgetting after LoRA?**
    - Watts et al. show SAM pretraining reduces forgetting after full finetuning.
    - Does that result hold for LoRA (rank 8 and 64) on the same SAM/AdamW checkpoints and data?
      - Compare at matched finetuning loss, with full finetuning across the same learning rates as reference
2. **Does SAM pretraining change intruder dimensions?**
    - Do LoRA updates on SAM pretrained weight matrices create fewer or weaker intruder dimensions?
3. **Are SAM's intruders in flatter directions?**
    - For SAM and AdamW, compare curvature of the pretraining loss along each intruder direction (with Hessian-vector products) and compare with random directions.
4. **What mechanisms impact forgetting?**
    - less or weaker intruders, the same intruders in flatter directions, both?

### Central Hypothesis

The forgetting caused by an intruder dimension grows with the curvature of the pretraining loss along its direction.

---

<a id="results"></a>

### Main Findings

1. **SAM pretraining reduces forgetting after LoRA, extending Watts et al.'s full finetuning result to adapters (which they leave as an open question).**
    - with LoRA Rank 64 at the same learning rate, the 60M SAM pretrained model forgets about 0.14 nats less than the AdamW pretrained model while also learning slightly more.
    - the SAM pretraining advantage grows with how much a finetuning run forgets
    - at LoRA Rank 8 which forgets little, the advantage is small
    - on the 150M model, the SAM pretrained model also forgets less than the AdamW pretrained model after LoRA Rank 64 while learning slightly more.
2. **SAM pretraining leads to fewer intruder dimensions in LoRA. This effect fades with longer training and at the larger model.**
    - on the 60M model, short LoRA Rank 64 runs form roughly half or less the number of intruders on the SAM pretrained model vs the AdamW pretrained one.
      - as training gets longer, both pretrained models form about as many intruders (even where the SAM pretrained model forgets less than the AdamW pretrained model).
    - on the 150M model, LoRA Rank 64 forms only slightly fewer intruders on the SAM pretrained model vs the AdamW pretrained one.
    - at LoRA Rank 8, both pretrained models get roughly the same number of intruders
3. **On the SAM pretrained model, LoRA's intruders sit in flatter directions of the pretraining loss by the same factor as the rest of that model. They neither escape SAM's flattening nor get extra flattening.**
    - on the 60M model, curvature of the pretraining loss along LoRA's intruders is 2-3 times lower on the SAM pretrained model vs the AdamW pretrained one.
      - random directions are about 2.4 times flatter on the SAM pretrained model than on the AdamW pretrained one, in range of that 2-3 times for intruders.
4. **SAM pretraining reduces forgetting through lower curvature along the whole finetuning update, not through intruders.**
    - on the 60M model, removing every intruder from a finetuned model changes forgetting by at most 0.005 nats on both pretrained models with full finetuning or LoRA Rank 64.
      - at Rank 8, removing intruders lowers forgetting but only by undoing learning (just finetuning less with a lower learning rate forgets even less for the same amount learned).
    - finetuning changes the SAM pretrained model's weights by more than the AdamW pretrained model's, but along directions where curvature of the pretraining loss is 2-6 times lower, so the pretraining loss rises less. 

**Response to Central Hypothesis:**

Forgetting grows with the curvature of the pretraining loss along the whole finetuning update, not along individual intruder dimensions.

The central hypothesis linked forgetting to curvature along each intruder, but intruders cause almost no forgetting so their curvature cannot be the driving factor. SAM pretraining reduces forgetting by lowering curvature along the whole update.

---

<a id="experiments"></a>

### Experiments

60M SAM/AdamW checkpoints from Watts et al., fine-tuned on 10M tokens of StarCoder Python.
Forgetting = change in held-out DCLM loss.

Additionally, 150M SAM/AdamW checkpoints were downloaded and finetuned for follow up experiments. 

Experiments apply full finetuning or LoRA to a base model while varying factors like learning rates, LoRA Rank, training length, and finetuning data. 

#### 1. Negative forgetting at low learning rates (Dec 4)

At low learning rates, finetuning on code lowers held-out DCLM loss, so forgetting comes out negative. 

My converted models give the same outputs as the original OLMo code. Identical loss on a real checkpoint, and logits within 1e-4 on a random model ([`tests/test_convert.py`](tests/test_convert.py)), so it's not a conversion bug.

To then check for a learning rate cooldown, each pretrained model was trained further on DCLM at constant learning rates 3e-5 and 3e-6. Each weight group of those runs then copied back into the pretrained model on its own in the following figure:

![Change in DCLM loss by weight group](results/offsetLocation.png)

Each bar is the change in held out DCLM loss when a weight group from the DCLM trained model is copied into the pretrained model, with everything else left as it was. "All" copies each weight. Below zero means lower DCLM loss. Left panel: training at learning rate 3e-5. Right panel: training at learning rate 3e-6. The attention/ML label shows how much those weights changed.
- Both rates lower DCLM loss by about 0.3 nats. 3e-5 is the checkpoints' final pretraining rate, so it adds no further decay, which means this isn't a cooldown.
- For LR 3e-6, the drop comes from a tiny change (about 0.3%) in the attention and MLP weights. 
- The drop is about the same for both pretrained models

So the released checkpoints can still improve on DCLM, and finetuning on code picks up part of that improvement. At low learning rates, this improvement is more than the increase in DCLM loss that learning code causes, so DCLM loss goes down overall and forgetting comes out negative. 

This doesn't favor either pretrained model since the drop is about the same size for both, but it does make some comparisons ambiguous when both models' forgetting is negative. A lower number could mean learning code raised DCLM loss less, or just that more of the 0.3-nat improvement was picked up. 

##### Is the DCLM improvement the checkpoints relaxing from weight decay? (Dec 10)

The earlier experiment traced negative forgetting to the released checkpoints not sitting at their lowest DCLM loss. Further training on DCLM lowers it by about 0.3 nats, and StarCoder finetuning picks up part of that. A possible reason the checkpoints have this is that pretraining with weight decay keeps pulling weights towards zero as observed in Loshchilov and Hutter's "Decoupled Weight Decay Regularization". Under AdamW, that pull and the gradient settle into a balance (Kosson et al.'s "Rotational Equilibrium"). The checkpoints might sit slightly off their lowest DCLM loss, and further training would let the weights grow back. If that is the case, the DCLM gradient at each checkpoint should point against the weights' signs, and further DCLM training should grow weights along their own sign. 

- **Not weight decay, on both models and at both sizes**
  - DCLM gradient opposes a weight's sign for 50% of weights, chance level
    - in every attention and MLP matrix type
  - further DCLM training grows weights along their own sign for 50% of weights, also chance
  - the test could have detected a pattern if the gradient's direction agreed with high probability of the time between two halves of the data
  - cause of the 0.3 nat drop remains open, weight decay just ruled out as the main cause

Results in [`results/weightDecaySigns.json`](results/weightDecaySigns.json) and [`results/150m/weightDecaySigns.json`](results/150m/weightDecaySigns.json).

##### Does the SAM pretrained model forget less only because it recovers more of the checkpoints' leftover 0.3 nats? (Dec 5 - Dec 10)

The earlier experiment showed that the released checkpoints have ~ 0.3 nats of held out DCLM loss left to lose, and that finetuning recovers part of it. This means that measured forgetting has two parts: recovering some of the 0.3 nats lowers DCLM loss, and learning code raises it. If the SAM pretrained model only recovered more, it would look like it forgets less while learning code raises its loss just as much.

Held out DCLM is 100 files. Each part changes the loss across those files in its own pattern. Recovery's pattern is measured from the DCLM only training. Rise's pattern is measured from learning code from high learning rate full finetuning. Splitting each run's per-file change into these two patterns separates the parts.

| model size | method | learning rate | SAM advantage (AdamW − SAM forgetting) | part from recovering more of the 0.3 nats | part from a smaller rise caused by learning code | reading |
|---|---|---|---|---|---|---|
| 60M | LoRA Rank 64 | 1e-3 | +0.068 | -0.011 [-0.026, +0.003] | +0.078 [+0.064, +0.094] | smaller rise from learning code |
| 60M | Full Finetuning | 2e-4 | +0.085 | -0.011 [-0.036, +0.011] | +0.095 [+0.073, +0.120] | smaller rise from learning code |
| 60M | Full Finetuning | 3e-4 | +0.172 | +0.009 [-0.028, +0.042] | +0.163 [+0.130, +0.200] | smaller rise from learning code |
| 150M | LoRA Rank 64 | 2e-3 | +0.054 | -0.013 [-0.022, -0.001] | +0.068 [+0.055, +0.077] | smaller rise from learning code |
| 150M | Full Finetuning | 2e-4 | +0.066 | -0.008 [-0.017, +0.006] | +0.073 [+0.060, +0.083] | smaller rise from learning code |
| 150M | Full Finetuning | 3e-4 | +0.117 | -0.001 [-0.010, +0.011] | +0.118 [+0.106, +0.127] | smaller rise from learning code |

> Generated by [`scripts/makeFingerprintTable.py`](scripts/makeFingerprintTable.py) from [`results/fingerprintSamVsAdamw.json`](results/fingerprintSamVsAdamw.json) and [`results/150m/fingerprintSamVsAdamw.json`](results/150m/fingerprintSamVsAdamw.json).

Each row is a pair of runs at the same learning rate that reach roughly the same StarCoder loss, with a SAM advantage of atleast 0.05 nats. Brackets are 95% intervals over the 100 files. Negative recovery part means the AdamW pretrained model recovered more.

- **The SAM pretrained model forgets less because learning code raises its DCLM loss less at both sizes**
- **The AdamW base recovers as much of the leftover 0.3 nats as the SAM one, or slightly more**
  - correcting for it makes the SAM advantage slightly larger

#### 2. Forgetting after finetuning: SAM vs AdamW pretrained models (Nov 16)

![Forgetting vs finetuning loss](results/forgetting_panels.png)

Each point is one run, labeled with its learning rate. Repeated seeds are averaged. Higher = more forgetting (increase in held-out DCLM loss). Further left = more learned (lower StarCoder loss). At the same finetuning loss, the lower curve forgets less for the same amount learned, so its smaller forgetting can't come from learning less.
- **Full finetuning:** the SAM pretrained model forgets less than the AdamW pretrained model at every learning rate (1e-4 to 8e-4) with the gap widening with the learning rate, reproducing Watts et al.
  - below 1e-4, both forget a negative amount and about equally. 
- **LoRA rank 8:** the SAM pretrained model forgets only slightly less (0.01–0.03, reproduced on a second seed) than the AdamW pretrained model; Rank 8 learns less and forgets less than Rank 64 or full finetuning matching Biderman et al.'s "LoRA Learns Less and Forgets Less". The SAM pretraining advantage grows with how much a run forgets, so with this little forgetting, the advantage is small too.
- **LoRA rank 64:** at learning rate 2e-3, the SAM pretrained model forgets 0.14 nats less than the AdamW pretrained model while learning slightly more. At 1e-3 the gap is 0.07, but both models' forgetting is negative there. So part of that gap may be the two models picking up different amounts of the DCLM improvement the checkpoints still had left, not learning code costing less.

##### Does the SAM pretrained model forget less than the AdamW base by more than seed noise? (Nov 26 - Dec 4)
A seed changes the order of the data. For LoRA, it also changes the adapter's starting values.

To see if the recorded gaps were just seed noise, I first reran a 2nd seed at a few learning rates for full finetuning and LoRA Rank 64. Every gap in forgetting between the SAM and AdamW bases reproduced. To measure the seed-to-seed spread properly, I eventually ran two more seeds at one learning rate each. 

| setting | SAM-pretrained forgetting | AdamW-pretrained forgetting | gap (AdamW − SAM) | gap / larger seed SD | StarCoder loss SAM / AdamW |
|---|---|---|---|---|---|
| full finetuning, lr 3e-4 | +0.093 ± 0.003 | +0.265 ± 0.009 | +0.172 | 19× | 1.997 / 2.018 |
| LoRA rank 64, lr 2e-3 | +0.042 ± 0.007 | +0.177 ± 0.010 | +0.135 | 14× | 2.265 / 2.293 |

> Generated by [`scripts/makeSeedTable.py`](scripts/makeSeedTable.py) from the run files in [`results/`](results/), saved as [`results/seedTable.md`](results/seedTable.md).

Mean +/- std dev over 4 seeds. The gaps are 14-19 times the seed-to-seed spread. The SAM pretrained model also reaches slightly lower finetuning loss in both settings, so it's not forgetting less by learning less.

##### Does the SAM pretrained model still forget less on the 150M model? (Dec 10)

The 150M base models were finetuned on StarCoder with full finetuning and LoRA Rank 64. Rank 8 didn't show a clear SAM advantage at 60M, so other experiments were prioritized. 

![150M: forgetting vs finetuning loss](results/150m/forgetting_panels.png)

Left is full finetuning. Right is LoRA Rank 64. Each point is one run, labeled with its learning rate (repeated seeds averaged). Higher = more forgetting. Further left = lower StarCoder loss so more learned. Dotted line marks zero forgetting. 

- **150M full finetuning:** from learning rate 2e-4 up, the SAM base model forgets less than the AdamW base. This gap widens with the learning rate, as at 60M.
  - below 2e-4, both forget a negative amount and roughly equally.
- **150M LoRA Rank 64:** the SAM base model forgets slightly less, but both models' forgetting is negative at each learning rate where both were trained. 
  - AdamW base diverged at 3e-3 where the SAM pretrained base trained normally

##### Does the SAM pretrained model still forget less on another task (MusicPile)? (Dec 10)

At this point, all the finetuning was done on code. To see if the SAM pretraining advantage in forgetting was specific to StarCoder, I additionally finetuned on MusicPile (a music dataset where Watts et. al found a large SAM pretraining benefit with full finetuning). Like StarCoder, this used full finetuning and LoRA Rank 64 across a range of learning rates. Rank 8 was left out for the same reason as at the 150M checkpoints.

MusicPile comes as a single set of documents, with no separate held out part for measuring finetuning loss. Watts et al. don't mention how they split it, so the training documents were taken from one file of the dataset and the held out documents from another to keep validation independent from training. The formatting matches Watts et al.'s code. 

MusicPile mixes 19 sources, and only about a quarter of its documents are music notation. The rest is general text that is close to the pretraining data. My finetuning losses (~2.95) doesn't match Watts et al.'s (~1.6). This may be due to which held out documents, which makes the losses hard to compare to theirs. Without seeing how they assembled their MusicPile training and validation data, it's difficult to investigate this much further. 

![MusicPile: forgetting vs finetuning loss](results/musicpile/forgetting.png)

Left is full finetuning. Right is LoRA Rank 64. Each point is one run, labeled with its learning rate. Higher = more forgetting. Further left = lower MusicPile loss so more learned. Dotted line marks zero forgetting. LoRA panel spans only about 0.015 in loss because LoRA Rank 64 barely changes its MusicPile loss across learning rates. 

- **MusicPile full finetuning:** the SAM pretrained model forgets less at each learning rate from 2e-4 - 8e-4.
  - wherever the two base models learn about the same amount, at least one of them forgets a negative amount.
- **MusicPile LoRA Rank 64:** both forget a negative amount and roughly equally.

Negative forgetting means DCLM loss went down, which the earlier experiment traces to the checkpoints still having room to improve on DCLM. A lower forgetting number there doesn't show that learning code or music hurt the model less. The SAM and AdamW base models can only be compared fairly where both forget a positive amount. In the 150M LoRA and MusicPile runs, that's rare at 10M tokens of finetuning. Follow up experiments train on more tokens. 

##### Does the SAM pretraining advantage for forgetting grow with longer finetuning? (Dec 11)

So far, the runs used 10M tokens following Watts et al. Watts et al. only did shorter runs, so I wanted to see if the findings held at longer training lengths. Kalajdzievski's "Scaling Laws for Forgetting When Fine-Tuning Large Language Models" finds that forgetting grows as a power law in the number of finetuning steps, so longer finetuning is where a SAM pretraining advantage might grow. One way to achieve this is by repeating the same tokens for 4 passes following Muennighoff et al.'s "Scaling Data-Constrained Language Models", which found that up to about 4 passes of repeated data trains nearly as well as new data. That finding is for pretraining, though, and it didn't carry over here. The model starts memorizing some of the training documents, learning less on held out code and forgetting more. To see the full effects, I also train longer on 40M and 100M new tokens with full finetuning on the 60M base models. 

![Forgetting by finetuning length](results/long/forgettingByLength.png)

Left is full finetuning on 10M, 40M, and 100M new tokens. Right is 40M new tokens vs the same 10M tokens repeated 4 times. Each point is one run. Higher = more forgetting. Further left = lower StarCoder loss so more learned.

- The SAM pretraining advantage doesn't grow steadily with length. Where both models forget a positive amount, the largest gap is...
  - ~ 0.09 nats at 10M tokens
  - ~ 0.15 nats at 40M tokens
  - ~ 0.16 nats at 100M tokens
- Training on more tokens at a lower learning rate reaches the same StarCoder loss while forgetting much less. This holds for both bases. At a StarCoder loss of 1.78...
  - runs on 40M tokens forget 0.2 - 0.4 nats, and the SAM base forgets 0.14 less
  - runs on 100M tokens forget about nothing, and the gap dissappears with it
- The gap at 40M tokens doesn't depend on which tokens were drawn. A separate set of 40M tokens gives about the same gap.
- On the 150M checkpoints, longer finetuning reaches positive forgetting. There, the SAM base forgets less by...
  - ~ 0.12 - 0.15 nats with 40M tokens
  - ~0.13 - 0.19 nats at 100M tokens
- MusicPile with 40M new tokens still never reaches a point where both bases forget a positive amount at the same finetuning loss. 
- Possible exception:
  - at the same AdamW forgetting, longer runs show a slightly smaller SAM advantage
    - tested with new runs (60M at 140M tokens, 150M at 100M tokens)
    - all new comparisons were smaller as predicted, but only by a tiny margin
    - longer runs also used lower learning rates, so length and learning rate can't be separated

Length matters only through how much forgetting it causes. A run where the AdamW base forgets a little shows a small SAM advantage, and a run where it forgets a lot shows a large one, whether it trained on 10M, 40M or 100M tokens.

##### Does the SAM pretraining advantage for forgetting hold for LoRA with longer finetuning, and does it depend on rank? (Dec 11 - Dec 12)

At 10M tokens, LoRA Rank 64 showed a clear SAM pretraining advantage while Rank 8 only showed a small one. This could mean that rank itself matters, or that Rank 8 forgets too little for the advantage to show. To tell these apart, I finetuned with more LoRA Ranks (8, 16, 32, and 128) with longer LoRA runs (40M and 100M new tokens), where runs forget more. These runs were added after seeing the earlier results.

![SAM advantage vs AdamW forgetting](results/long/gapVsForgetting.png)

Each point is a pair of runs, one per base, at the same learning rate and ending within 0.025 of each other in finetuning loss. The x-axis shows how much the AdamW base forgets. The y-axis shows how much less the SAM base forgets. Color is model size. Shape is finetuning length or rank group. Filled means full finetuning. Open means LoRA.

- **LoRA Rank 64 with longer finetuning:** the SAM base forgets less wherever both bases forget a positive amount.
  - 60M bases:
    - 0.08 - 0.30 nats less with 40M tokens (2 seeds)
    - 0.07 - 0.13 nats less with 100M tokens
  - 150M bases with 40M tokens:
    - ~0.06 - 0.10 nats less, while also learning slightly more (2 seeds)
  - MusicPile with 40M tokens: still no positive forgetting and no SAM advantage. LoRA barely learns MusicPile at any learning rate.
- **Other ranks:** each rank's advantage is about what its amount of forgetting predicts.
  - with 10M tokens, Rank 16, 32, and 128 sit where Rank 64 and full finetuning runs with the same AdamW forgetting sit
  - with 40M tokens, Rank 128 stays within about 0.03 nats of Rank 64 at the same AdamW forgetting
- **Rank 8 with 40M tokens:** once it forgets a positive amount, the SAM base forgets about 0.06 nats less at the same same finetuning loss. That's small because Rank 8 stops learning more above learning rate 3e-3, so it never forgets much. 
  - whether rank matters at the same amount of forgetting couldn't be tested directly: Rank 8 and Rank 128 never forget similar amounts.

Across model sizes, finetuning lengths, LoRA ranks and full finetuning, the more the AdamW base forgets, the more the SAM base forgets less. 

##### Does the SAM base model train stably at higher LoRA learning rates? (Dec 11 - Dec 12)

In the 10M-token sweeps, the AdamW base diverged at some learning rates where the SAM base trained normally (LoRA Rank 64 at 3e-3, on both model sizes). Work on the "edge of stability" (Cohen et al., "Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability", and its follow up for adaptive optimizers like Adam) ties the largest learning rate that trains stably to how sharp the loss is, and the AdamW base is much sharper. I searched for each base's highest stable learning rate. A run counts as diverged if its final StarCoder loss ends up above the base model's own, meaning finetuning it made it worse at code.

| model | LoRA rank | SAM-pretrained: highest stable / first diverged rate | AdamW-pretrained: highest stable / first diverged rate | SAM / AdamW highest stable rate |
|---|---|---|---|---|
| 60M | 8 | 8.5e-3 / 1e-2 | 7e-3 / 8.5e-3 | 1.21× |
| 60M | 16 | 5e-3 / none diverged | 5e-3 / none diverged | limit not found |
| 60M | 32 | 3e-3 / none diverged | 3e-3 / none diverged | limit not found |
| 60M | 64 | 3e-3 / 4e-3 | 2.5e-3 / 3e-3 | 1.20× |
| 60M | 128 | 2e-3 / 3e-3 | 1.5e-3 / 2e-3 | 1.33× |
| 150M | 64 | 3e-3 / 4e-3 | 2e-3 / 2.5e-3 | 1.50× |
| 150M | 128 | 2e-3 / 3e-3 | 1.5e-3 / 2e-3 | 1.33× |

> Generated by [`scripts/makeStabilityTable.py`](scripts/makeStabilityTable.py) from the run files in [`results/`](results/), saved as [`results/stabilityTable.md`](results/stabilityTable.md).

- The SAM base trains stably at higher LoRA learning rates at each rank tested on both model sizes:
  - 60M bases:
    - 1.2 times higher at Rank 8
    - 1.2 times higher at Rank 64
    - 1.3 times higher at Rank 128
- 150M bases:
    - 1.5 times higher at Rank 64
    - 1.3 times higher at Rank 128
- Ranks 16 and 32 only tested up to rates where neither base diverged. 
- Just below its limit, the AdamW base learns less and forgets far more than the SAM base at the same learning rate. At 60M, Rank 64, 2.5e-3, the AdamW base forgets about 0.46 nats and the SAM base about 0.09.
- The AdamW base's top curvature is about 16 times the SAM base's, but its stable learning rates are only 1.2-1.5 times lower. The link is qualitative. Adam's per-weight step sizes and LoRA's restricted updates both break the simple relation between sharpness and the largest stable learning rate. 

#### 3. Intruder Counts (Nov 16 - Dec 13)

Intruder dimensions were found in Shuttleworth et al.'s "LoRA vs Full Fine-tuning: An Illusion of Equivalence". After finetuning, each weight matrix has new top singular vectors, its most important directions. One that doesn't resemble any of the base model's directions for that matrix (cosine similarity below 0.6) is an intruder. I checked the top 10 singular vectors of each attention and MLP matrix. This came out to 560 per run on the 60M model, and 840 on the 150M model. 

**Forgetting vs intruder counts**
![Forgetting vs intruder count](results/intruders_vs_forgetting.png)

Each point is one run (repeated seeds averaged). The x-axis is the number of intruders, the y-axis is forgetting. Lines connect runs of the same base and method in order of learning rate. The LoRA Rank 64 comparison uses learning rate 2e-3. It is the only rate where both models forget a positive amount and train stably. At 1e-3, both forget a negative amount and at 3e-3 the AdamW pretrained model diverges. Diverged runs are left out of the figure and the table below. Diverged run = final StarCoder loss is above its pretrained model's starting loss.

- **At 10M tokens, LoRA Rank 64 forms about half as many intruders on the SAM pretrained model as on the AdamW pretrained model:**
  - 33 vs 70 at learning rate 2e-3 (averaged over 4 seeds)
- **At LoRA Rank 8 the difference in intruders is smaller:**
  - 0.74 times as many at 2e-3
  - about equal at 5e-3
- Diverged runs:
  - LoRA Rank 64:
    - learning rate 3e-3 for AdamW base only
    - learning rate 5e-3 for both bases. 
  - LoRA Rank 8:
    - learning rate 1e-2 for both bases.
- Within each finetuning method, runs with more intruders forget more, but intruder count nor strength predicts forgetting across methods. 
- Full finetuning forms far fewer intruders than LoRA for the same amount learned, as Shuttleworth et al. found. 

##### Does LoRA still form fewer intruders on the SAM pretrained model with longer finetuning and at 150M? (Dec 10 - Dec 13)

At 10M tokens, LoRA Rank 64 formed roughly half the intruders on the SAM pretrained vs the AdamW pretrained model. To see if that held where runs forget more, I counted intruders on the longer LoRA Rank 64 runs (40M and 100M fresh tokens) and on the 150M models.

| model | finetuning tokens | learning rate | seeds | intruders SAM / AdamW | SAM ÷ AdamW intruders | forgetting SAM / AdamW | AdamW − SAM forgetting |
|---|---|---|---|---|---|---|---|
| 60M | 10M | 1e-3 | 2 | 4.5 / 12.0 | 0.38 | -0.079 / -0.011 | +0.068 |
| 60M | 10M | 2e-3 | 4 | 33.2 / 70.2 | 0.47 | +0.042 / +0.177 | +0.135 |
| 60M | 40M | 5e-4 | 1 | 10.0 / 31.0 | 0.32 | -0.016 / +0.048 | +0.064 |
| 60M | 40M | 1e-3 | 2 | 77.0 / 98.5 | 0.78 | +0.129 / +0.211 | +0.082 |
| 60M | 40M | 2e-3 | 2 | 168.0 / 180.5 | 0.93 | +0.329 / +0.430 | +0.101 |
| 60M | 100M | 5e-4 | 1 | 83.0 / 105.0 | 0.79 | +0.138 / +0.207 | +0.069 |
| 60M | 100M | 1e-3 | 1 | 174.0 / 189.0 | 0.92 | +0.326 / +0.395 | +0.068 |
| 150M | 10M | 5e-4 | 1 | 0.0 / 0.0 | no AdamW intruders | -0.224 / -0.198 | +0.026 |
| 150M | 10M | 2e-3 | 2 | 76.5 / 84.5 | 0.91 | -0.095 / -0.040 | +0.054 |
| 150M | 40M | 1e-3 | 1 | 112.0 / 108.0 | 1.04 | -0.044 / +0.001 | +0.046 |
| 150M | 40M | 1.5e-3 | 1 | 219.0 / 233.0 | 0.94 | +0.055 / +0.121 | +0.066 |
| 150M | 40M | 2e-3 | 1 | 314.0 / 351.0 | 0.89 | +0.150 / +0.255 | +0.105 |

> Generated by [`scripts/makeIntruderCountTable.py`](scripts/makeIntruderCountTable.py) from the intruder and run files in [`results/`](results/), saved as [`results/intruderCountTable.md`](results/intruderCountTable.md).

Each row is a learning rate where both pretrained models were finetuned with LoRA Rank 64. Counts are averaged over seeds. The last column is how much more the AdamW pretrained model forgets than the SAM pretrained model. 

- **60M Bases for 10M tokens:** SAM base forms about 0.4 - 0.5 times as many intruders as the AdamW pretrained model.
- **60M Bases for 40M and 100M tokens:** both models form many more intruders. The SAM base forms 0.8 - 0.9 times as many as the AdamW base. One exception is the lowest learning rate on 40M tokens.
- **150M Bases:** the SAM pretrained model forms 0.9 - 1.0 times as many intruders as the AdamW pretrained model at each length tested.
- Where both models forget a positive amount and form nearly the same number of intruders, the SAM pretrained model still forgets 0.07 - 0.10 nats less than the AdamW pretrained model. The gap in forgetting doesn't follow the gap in intruder counts. 
- **Less number of intruders isn't why the SAM base forgets less:** 
  - At the same learning rate, the SAM base has less number of intruders and also forgets less
    - to investigate if this was correlation or causation, I compared runs that forget the same amount instead. 
      - at equal forgetting, SAM base has 1.1 - 1.3 times more the intruder count than the AdamW base at LoRA Ranks 8, 16, 32, and 128 (original checkpoints, 40M tokens).
      - each intruder costs the SAM pretrained model less forgetting, which fits the flatter directions finding of the next main experiment.  
- On the repaired base models, the intruder counts are within ~ 10% of those on the original checkpoints. The SAM pretrained model forms 0.73 times as many intruders as the AdamW pretrained model at learning rate 1e-3, and 0.96 times as many at 2e-3 (LoRA Rank 64, 40M tokens).

#### 4. Curvature along intruders and the whole update (Nov 26 - Dec 13)

The previous experiment/follow-ups ruled out less intruders as the main reason the SAM pretrained model forgets less. The other possibility in the project question is that the intruders sit in flatter directions of the pretraining loss. Curvature along a direction measures how fast the held out DCLM loss rises when the weights move that way (Watts et al.'s Eq. 4 computed with Hessian-vector products on 8 rows of held out DCLM). Watts et al.'s Eq. 3 then estimates the forgetting an update causes from its size and the curvature along it. The share of the estimate coming from the update's pieces along the intruders shows how much the intruders contribute to forgetting. 

![Curvature: SAM vs AdamW](results/curvatureComparison.png)

Curvature axes are logarithmic. Panel a is the flatness of each pretrained model as a whole. This includes the sharpest direction (top Hessian eigenvalue) and its average curvature. Panel b is curvature along each intruder next to random directions in the same matrices. The bar is the median, the line spans the middle 50% of directions. The light dots are single directions. Runs are full finetuning at 8e-4 and LoRA Rank 64 at 2e-3 on 10M tokens. 2e-3 is the comparison rate from the previous experiment, and 8e-4 is the only full finetuning rate where the SAM pretrained model forms more than a few intruders. Panel c is covered in the following subsection.

- **The SAM pretrained model is flatter everywhere:** 
  - its sharpest direction is 15.6 times flatter than the AdamW base's sharpest direction
  - its average curvature is 4.5 times lower than the AdamW base's average curvature
  - its random directions are 2.4 times flatter (median used because a few sharp directions would dominate the average)
- **LoRA's intruders are about 3 times flatter on the SAM pretrained model:**
  - median curvature 0.0017 vs 0.0050 at Rank 64
  - full finetuning's are about 2 times flatter
- **Intruders are flatter only because the SAM pretrained model is:**
  - random directions in the SAM base are 2.4 times flatter than in the AdamW base (median) and intruders are ~ 3 times flatter (very close factors).
  - compared with random directions in the same weight matrices of their own model, the intruders are about equally sharp on both for LoRA Rank 64:
    - 3.1 times sharper on SAM base
    - 3.9 times sharper on AdamW base 
- **Intruders carry only a small share of the curvature estimate, roughly the same on both bases:**
  - For LoRA Rank 64 + 40M tokens, on 2 seeds at learning rates where both models have positive forgetting and learn roughly the same:
    - 60M Base + Learning Rates 5e-4, 1e-3, and 2e-3: 0.1% - 8% on both models
    - 150M Base + Learning Rates 1.5e-3 and 2e-3: 7% - 15% on both models except for one run. 
      - for the 1st seed at 2e-3, the AdamW base's share was 22.5%, half of it from 5 sharp directions.
        - 2nd seed didn't replicate this
- **On the repaired base models, intruders carry 2% - 13% of measured forgetting, about equally on both models:**
  - On the original checkpoints, the updates also moved downhill on DCLM so the curvature estimate didn't match measured forgetting. The 0.1% - 15% shares above are the intruders' part of that estimate, not of the forgetting actually measured.
    - when the original checkpoints were pretrained longer, the estimate does roughly match forgetting:
      - LoRA Rank 64 + 40M tokens, at learning rates 1e-3 and 2e-3:
        - AdamW pretrained 3.0% and 12.6%
        - SAM pretrained 2.2% and 10.7%
- measured but not shown:
  - intruder shares at 10M tokens (under 1.5% on both models): remeasured at 40M tokens, where both models forget a positive amount
  - LoRA Rank 8 at 5e-3: same pattern as Rank 64 (SAM's intruders 2.6 times flatter)

##### Is the whole finetuning update in flatter directions on the SAM pretrained model? (Nov 26 - Dec 13)

Intruders carry only a small part of the curvature estimate, so the rest of the update has to account for the SAM pretrained model forgetting less. Panel c of the figure above measures the whole update.

Each point in the panel is a stable StarCoder finetuning run at 10M tokens. The x-axis is how far finetuning moved the weights (size of update). Y-axis is the curvature along the update. The forgetting estimate grows with both, so points lower and further left have less estimated forgetting.

- **The SAM pretrained model's update is larger, but along flatter directions:**
  - full finetuning:
    - SAM base's update is ~ 10% - 25% larger than AdamW's
    - the curvature along the SAM base's update is 2 - 6 times lower than AdamW's
    - replicates Watts et al.'s section 4.2
  - LoRA Rank 64:
    - SAM base's update is about 2.3 times flatter at 10M tokens.
    - new relative to Watts et al. (they only tested full finetuning)
  - holds where both models forget a positive amount (LoRA Rank 64 for 40M tokens):
    - 60M bases: updates about 20% larger and 2.2 - 2.5 times flatter on the SAM pretrained model (2 seeds)
    - 150M bases: 1.6 - 1.8 times flatter (2 seeds)
- **The SAM pretrained model's update is flatter by about the same factor as the whole model:**
  - 60M: 
    - random directions 2.4 times flatter
    - update 2.2 - 2.5 times flatter
  - 150M:
    - random directions 1.7 times flatter
    - update 1.6 - 1.8 times flatter
  - SAM pretraining doesn't steer the update into especially flat directions. Instead, the update inherits the SAM pretrained model's general flatness like the intruders do.
- **When the base models are pretrained longer, the result holds and the estimate roughly matches measured forgetting:**
  - the update is still 2.2 times flatter on the SAM pretrained model
  - for the largest update, the estimate overshoots since the loss rises slower than the estimate assumes along large updates.

#### 5. Removing Intruders (Dec 4 - Dec 13)

The last few experiments measured intruders. Following Shuttleworth et al.'s technique, I also decided to experiment with removing intruders. The technique is to remove each intruder's piece of the update so the matrix goes back to its pretrained weights along that direction, then measure forgetting and StarCoder loss again. If intruders caused much of the forgetting, removing them should lower those values a lot.

| base | finetuning | intruders | forgetting: with → without | StarCoder loss: with → without | learning lost | lower-lr LoRA r8, same loss |
|---|---|---|---|---|---|---|
| AdamW | full FT, 8e-4 | 90 | +1.489 → +1.484 | 2.195 → 2.215 | 1.7% | – |
| SAM | full FT, 8e-4 | 16 | +0.902 → +0.900 | 2.053 → 2.053 | 0.0% | – |
| AdamW | LoRA r64, 2e-3 | 74 | +0.175 → +0.173 | 2.288 → 2.291 | 0.2% | – |
| SAM | LoRA r64, 2e-3 | 33 | +0.039 → +0.037 | 2.263 → 2.263 | 0.1% | – |
| AdamW | LoRA r8, 5e-3 | 163 | +0.016 → -0.040 | 2.392 → 2.484 | 9.1% | -0.166 |
| SAM | LoRA r8, 5e-3 | 181 | -0.016 → -0.059 | 2.376 → 2.498 | 12.9% | -0.175 |

> Generated by [`scripts/makeIntruderRemovalTable.py`](scripts/makeIntruderRemovalTable.py) from [`results/shrinkIntruders.json`](results/shrinkIntruders.json), saved as [`results/intruderRemovalTable.md`](results/intruderRemovalTable.md).

All runs are on the 60M pair on 10M tokens, with one run per finetuning method. Full finetuning at 8e-4 is the only rate where the SAM pretrained model forms more than a few intruders. LoRA Rank 64 at 2e-3 is the only Rank 64 rate where both models forget a positive amount and train stably. LoRA Rank 8 at 5e-3 has the most intruders of any setting. Learning lost = share of the StarCoder improvement that removal undos. The last column is the forgetting of a Rank 8 run trained at a lower learning rate that ends at the same StarCoder loss as the model after removal.

- **Full finetuning and LoRA Rank 64:**
  - removing each intruder changes forgetting by at most 0.005 nats on both bases
- **LoRA Rank 8:**
  - removal lowers forgetting by undoing learning
    - removal undoes 9% - 13% of the learning
    - just training Rank 8 at a lower learning rate to the same StarCoder loss forgets much less (-0.17 vs -0.04 - -0.06)
- **When the bases are pretrained for longer, removal still barely changes forgetting and closes none of the gap between the two models:**
  - LoRA Rank 64 at 1e-3 and 2e-3, for 40M tokens:
    - removing each intruder lowers forgetting by 1.6% - 4.0% on both models
    - undoes similar share of the learning (0.8% - 3.7%), so intruders carry a bit of both
    - SAM pretrained model still forgets 0.11 - 0.14 nats less after removal

#### 6. Why does LoRA forget more than full finetuning for the same learning? (Dec 5 - Dec 9)

At the same StarCoder loss, LoRA forgets more than full finetuning on both pretrained models. 
- **LoRA's extra forgetting is real damage from finetuning, not a smaller share of the DCLM improvement from section 1**
  - after correcting for that improvement, LoRA still forgets 0.08 - 0.36 nats more.
- **Most of full finetuning's code learning is in the attention and MLP weights**
  - The embeddings and output layer, which LoRA leaves frozen, carry only 16% - 24% of the code learning
- **Training the output layer alongside LoRA adds learning but doesn't remove LoRA's extra forgetting:**

![LoRA with a trained output layer](results/outputLayer.png)
> Generated by [`scripts/plotOutputLayer.py`](scripts/plotOutputLayer.py), numbers in [`results/outputLayerAnalysis.json`](results/outputLayerAnalysis.json).

One panel for each base. X axis is StarCoder loss. Further left = more learned. Y axis is forgetting. Each arrow joins same-rate LoRA Rank 64 runs with/without output layer trained. The line is full finetuning. 

- arrows still point left, not up
  - more learning, almost no extra forgetting
- LoRA still forgets more than full finetuning at the same StarCoder loss
  - extra forgetting comes from the LoRA update itself

#### 7.Does output KL predict forgetting across finetuning methods? (Dec 9 - Dec 13)

Shenfeld et al.'s "RL's Razor" predicts forgetting from how far finetuning shifts the model's predictions on the new task. This is defined as the KL divergence between the pretrained and finetuned models' next-token distributions. In my context, that distribution is from StarCoder. Intruders failed to predict forgetting across methods, so I tested KL on all stable 10M token runs.

![Forgetting vs output KL](results/outputKl.png)

> Generated by [`scripts/plotOutputKl.py`](scripts/plotOutputKl.py) from [`results/outputKlAnalysis.json`](results/outputKlAnalysis.json).

Each point is a run (repeated seeds averaged). X axis is output KL on StarCoder. Y axis is forgetting. Crosses are pretrained models trained further on DCLM instead of on code. Gray band is their KL range. Its upper end comes from the 2 DCLM only runs at a higher learning rate (5e-4) which keeps learning DCLM. 

- **KL couldn't be tested cleanly on these checkpoints**
  - KL measures how much predictions changed, not why
  - training on DCLM along, with no code, changes StarCoder predictions about as much as each LoRA run and low learning rate full finetuning do (DCLM improvement from first experiment)
    - a run's KL may come from the DCLM improvement rather than from learning code
- **Exploratory: KL doesn't predict forgetting across methods either for these checkpoints**
  - at the same KL, LoRA forgets up to 0.33 nats more than full finetuning
- **On base models trained further on DCLM until its loss stopped falling, KL still doesn't predict forgetting across methods**

![Forgetting vs output KL, repaired models](results/repaired/outputKl40m.png)

> Generated by [`scripts/plotOutputKl.py`](scripts/plotOutputKl.py) from [`results/repaired/outputKlAnalysis40m.json`](results/repaired/outputKlAnalysis40m.json).

Same axes as above. Repaired models have no leftover DCLM loss, so there ar no DCLM only runs.

- each method sits in its own KL band
- for LoRA Ranks 4 - 16, forgetting keeps rising within a band while KL barely moves.
- LoRA Rank 64 at 2e-3 has a lower KL than full finetuning at 5e-5 but forgets 3 to 4 times more
- at the same StarCoder loss, the SAM base's KL is as large as the AdamW base's or larger, but it forgets less

#### 8. What does the pretraining loss look like around each model? (Dec 9)

![Loss landscape around each pretrained model](results/lossLandscape.png)

> Generated by [`scripts/plotLossLandscape.py`](scripts/plotLossLandscape.py) from [`results/lossLandscape.json`](results/lossLandscape.json).

Each row is a LoRA run on the 60M models at 10M tokens. Rank 8 at 5e-3 (the most intruders of any setting) and Rank 64 at 2e-3 (only Rank 64 rate where both models forget a positive amount and train stably). Left panel is loss along run's intruders (solid) and a random direction of the same size (dashed). Right panel is loss along the whole finetuning update. The dot is the finetuned model. 

- **Along the whole update, the SAM pretrained model's loss climbs more slowly**
  - both models first dip by about the same amount (DCLM improvement from the first experiment)
  - the SAM base's update goes further and still ends lower
- **Along the intruders, the loss rises more slowly on the SAM base at both ranks**

2D version in the plane of the intruders and a random direction:
![Loss landscape around each pretrained model](results/lossSurfaceContour.png)

> Generated by [`scripts/plotLossSurface.py`](scripts/plotLossSurface.py) from [`results/lossSurface/`](results/lossSurface/).

Same runs. X axis moves along the intruders. Y axis along a random direction. Darker = higher loss. Dot is the finetuned model's intruder part. 

Result files are in [`results/`](results/): one JSON/run, base model evaluations, and intruder counts (`intruders.json`).


---

<a id="setup"></a>

### Setup/Reproduction

<details>
    
<summary><b>Local Setup (development)</b></summary>

- (Python 3.10)
#### Install Dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
hf auth login
```
Login to Hugging Face + Accept Terms for the [StarCoder dataset](https://huggingface.co/datasets/bigcode/starcoderdata).
#### Download Model Checkpoints
Raw OLMo 60M SAM and AdamW checkpoints from Watts et al.
```bash
hf download WattsIshaan/OLMo-60m-192B-sam-cosine config.yaml model.pt --local-dir checkpoints/olmo-60m-sam
hf download WattsIshaan/OLMo-60m-192B-adamw-cosine config.yaml model.pt --local-dir checkpoints/olmo-60m-adamw
```
(Experiments convert to `transformers` Llama models)
#### Build Tiny Data
Tokenize Hugging Face data with `allenai/dolma2-tokenizer` (same as Watts et al.) and save 1024-token rows to `data/` as numpy files with JSON descriptions.
```bash
# held-out DCLM tokens from random files for measuring forgetting
python -m scripts.make_dclm_heldout --tokens 20000 --files 2 --out data/dclm_tiny.npy

# tokens of StarCoder Python for finetuning
python -m scripts.make_starcoder --train-tokens 20000 --val-tokens 5000 --out-dir data/tiny
```
#### Run tests
```bash
python -m pytest -v
```

</details>

---

<details>

<summary><b>Reproduce Figures and Tables (local, from committed results)</b></summary>

Every figure and table in this README is generated from the small result files in `results/`, so they can be rebuilt on a laptop without a GPU.
```bash
# 1. Negative forgetting
python -m scripts.plotOffsetLocation --out results/offsetLocation.png
python -m scripts.makeEstimateVsMeasuredTable --out results/estimateVsMeasuredTable.md
# 2. Forgetting after finetuning
python -m scripts.plot_forgetting --panels --out results/forgetting_panels.png
python -m scripts.makeSeedTable --out results/seedTable.md
python -m scripts.plot_forgetting --results-dir results/150m --panels --out results/150m/forgetting_panels.png
python -m scripts.plotForgettingMusicPile --out results/musicpile/forgetting.png
python -m scripts.plotForgettingByLength --out results/long/forgettingByLength.png
python -m scripts.plotGapVsForgetting --out results/long/gapVsForgetting.png
python -m scripts.makeStabilityTable --out results/stabilityTable.md
# 3. Intruder counts
python -m scripts.plotIntruders --eps 0.6 --out results/intruders_vs_forgetting.png
python -m scripts.makeIntruderCountTable --out results/intruderCountTable.md
# 4. Curvature
python -m scripts.plotCurvature --out results/curvatureComparison.png
# 5. Removing intruders
python -m scripts.makeIntruderRemovalTable --format markdown --out results/intruderRemovalTable.md
```

</details>

---

<details>

<summary><b>Reproduce Results on Cluster</b></summary>

- NYU HPC Cloud Bursting.
- Start a CPU session (`n2c48m24`) on [Open OnDemand](https://ood.burst.hpc.nyu.edu/) and open a terminal.

<blockquote>

<details>

<summary><b>First Time Setup</b></summary>

#### Get the Code
```bash
ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 && cat ~/.ssh/id_ed25519.pub   # add to GitHub: Settings -> SSH keys
git clone git@github.com:jni2003/lora-sam-forgetting.git && cd lora-sam-forgetting
```
#### Install Env
Python runs inside a Singularity container, with packages in an overlay file. The image is set in `scripts/slurm/run_in_env.sh`.
```bash
cp /share/apps/overlay-fs-ext3/overlay-15GB-500K.ext3.gz ~/lora-env.ext3.gz && gunzip ~/lora-env.ext3.gz
singularity exec --overlay ~/lora-env.ext3:rw /scratch/work/public/singularity/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif /bin/bash
# inside the container:
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p /ext3/miniforge3
printf 'unset -f which\nsource /ext3/miniforge3/etc/profile.d/conda.sh\nexport PATH=/ext3/miniforge3/bin:$PATH\nconda activate lora\n' > /ext3/env.sh
source /ext3/miniforge3/etc/profile.d/conda.sh && conda create -y -n lora python=3.10
source /ext3/env.sh && pip install -r requirements.txt && hf auth login
exit
```
#### Download Checkpoints and Build Data (one-time, CPU)
```bash
sbatch scripts/slurm/prepare.sbatch            # 60M checkpoints, held-out DCLM, 10M StarCoder tokens
sbatch scripts/slurm/prepareMusicPile.sbatch   # MusicPile data
bash scripts/slurm/run_in_env.sh hf download WattsIshaan/OLMo-150m-120B-sam-cosine config.yaml model.pt --local-dir checkpoints/olmo-150m-sam
bash scripts/slurm/run_in_env.sh hf download WattsIshaan/OLMo-150m-120B-adamw-cosine config.yaml model.pt --local-dir checkpoints/olmo-150m-adamw
bash scripts/slurm/run_in_env.sh python -m scripts.make_starcoder --train-tokens 40000000 --out-dir data/fresh40m
bash scripts/slurm/run_in_env.sh python -m scripts.make_starcoder --train-tokens 100000000 --out-dir data/fresh100m
```

</details>

<details>

<summary><b>Run Experiments</b></summary>

Finetuning (GPU). Each run is BASE,LR[,RANK[,SEED]]; RANK "full" or left out = full finetuning.
```bash
sbatch scripts/slurm/eval_base.sbatch                                    # base-model losses (add --export=ALL,MODEL_SIZE=150m for 150M)
sbatch scripts/slurm/finetune.sbatch sam 5e-4 8 1                        # one 10M-token run: BASE LR [LORA_RANK] [SEED]
sbatch scripts/slurm/finetuneMany.sbatch sam,2e-4,full,1 adamw,2e-4,full,1   # several 10M-token runs in one job
sbatch --export=ALL,TASK=starcoder,DATA=fresh40m scripts/slurm/finetuneLong.sbatch sam,1e-3,64 adamw,1e-3,64   # 40M new tokens (DATA=fresh100m for 100M; MODEL_SIZE=150m for 150M)
sbatch scripts/slurm/finetuneMusicPile.sbatch sam,5e-5 adamw,5e-5        # MusicPile
sbatch scripts/slurm/repairBases.sbatch                                  # repaired base models -> checkpoints/repaired
sbatch --export=ALL,TASK=starcoder,DATA=fresh40m,BASE_DIR=checkpoints/repaired scripts/slurm/finetuneLong.sbatch sam,1e-3,64 adamw,1e-3,64   # runs on the repaired base models
```
Analysis. Each script also takes `--base-dir`, `--model-size` and `--results-dir` for the 150M, longer and repaired runs.
```bash
sbatch --account=csci_ga_3033-134-2026fa --partition=n2c48m24 --mem=16G --time=00:30:00 --job-name=intruders --output=slurm-%x-%j.out --wrap "bash scripts/slurm/run_in_env.sh python -m scripts.countIntruders --runs checkpoints/finetuned/*_lr*"   # intruder counts (CPU)
sbatch scripts/slurm/flatness.sbatch --out results/flatness.json         # whole-model flatness of both base models (GPU)
sbatch scripts/slurm/curvature.sbatch --runs checkpoints/finetuned/sam_full_lr8e-4 checkpoints/finetuned/adamw_full_lr8e-4 checkpoints/finetuned/sam_lora64_lr2e-3 checkpoints/finetuned/adamw_lora64_lr2e-3 --out results/curvature.json   # curvature along intruders (GPU)
sbatch --account=csci_ga_3033-134-2026fa --partition=c12m85-a100-1 --gres=gpu:1 --time=01:00:00 --job-name=curvatureUpdate --output=slurm-%x-%j.out --wrap "bash scripts/slurm/run_in_env.sh python -u -m scripts.curvatureAlongUpdate --runs checkpoints/finetuned/*_lr* --out results/curvatureUpdate.json"   # curvature along the whole update (GPU)
sbatch --account=csci_ga_3033-134-2026fa --partition=c12m85-a100-1 --gres=gpu:1 --time=01:00:00 --job-name=shrinkIntruders --output=slurm-%x-%j.out --wrap "bash scripts/slurm/run_in_env.sh python -u -m scripts.shrinkIntruders --runs checkpoints/finetuned/*_full_lr8e-4 checkpoints/finetuned/*_lora64_lr2e-3 checkpoints/finetuned/*_lora8_lr5e-3 --out results/shrinkIntruders.json"   # intruder removal (GPU)
squeue --me                                                              # check jobs; scancel <JOB_ID> to cancel
```
Commit the new files in `results/`, then rebuild the figures and tables locally (above). End the session under **My Interactive Sessions** when done (closing the tab doesn't end it).

</details>

</blockquote>

</details>


---

### Joel Indurkar
### Science of Deep Learning (CSCI-GA.3033)
### NYU Courant - Fall 2026
