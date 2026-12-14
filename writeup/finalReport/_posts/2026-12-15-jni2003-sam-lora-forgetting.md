---
layout: distill
title: "Does Sharpness-Aware Pretraining Reduce LoRA Forgetting, and Do Intruder Dimensions Explain How?"
description: "Watts et al. showed that language models pretrained with sharpness aware minimization (SAM) forget less of their pretraining data after full finetuning. I test if this also holds for LoRA, and if it is related to the intruder dimensions Shuttleworth et al. showed that LoRA creates. After LoRA Rank 64 finetuning on Python code, Watts et al.'s 60M SAM pretrained model checkpoint's loss on held out web text rises 0.14 nats less than its AdamW pretrained pair's loss while learning slightly more code. This advantage grows with how much the AdamW model forgets, at both 60M and 150M model checkpoints. Intruder dimensions do not explain it. At equal forgetting, the SAM model has slightly more intruders. The pretraining loss is flatter along these intruders on the SAM model, but because the SAM model's loss landscape is already flatter in general. Removing these intruders barely changes forgetting. Instead, the whole finetuning update lies along flatter directions. "
date: 2026-12-15
future: true
htmlwidgets: true
tags: demo scaling-laws optimization
categories: final-project

mermaid:
  enabled: true
  zoomable: true

authors:
  - name: Joel Indurkar
    affiliations:
      name: SDL26Fall, Group 0

bibliography: 2026-12-15-jni2003-sam-lora-forgetting.bib

toc:
  - name: Motivation
  - name: Introduction
    subsections:
      - name: SAM pretraining and forgetting
      - name: LoRA intruder dimensions
      - name: Forgetting and curvature
      - name: Hypothesis
  - name: Experimental Setup
    subsections:
      - name: Models
      - name: Data
      - name: Finetuning
      - name: Comparing at equal learning
      - name: Intruders and curvature
  - name: Negative Forgetting
    subsections:
      - name: What negative forgetting means
      - name: Training the checkpoints longer removes the leftover loss
  - name: SAM pretraining reduces forgetting after LoRA
    subsections:
      - name: At Rank 64 the SAM model forgets less while learning more
      - name: The advantage grows with how much the AdamW model forgets
      - name: The advantage is not from recovering leftover loss
  - name: Intruder counts do not explain why the SAM model forgets less
    subsections:
      - name: At the same learning rate, the SAM model forms half as many intruders
      - name: The count difference fades with longer finetuning and at 150M
      - name: At equal forgetting, the SAM model has slightly more intruders
  - name: Intruders on the SAM model are flatter only because the whole SAM model is flatter
    subsections:
      - name: the SAM model is flatter overall
      - name: intruders are flatter by the same factor as random directions
  - name: Forgetting comes from the whole update not the intruders
    subsections:
      - name: Removing intruders barely changes forgetting
      - name: The whole update lies along flatter directions
  - name: Discussion of Future Work and Implications
    subsections:
      - name: Follow Up Hypothesis
      - name: Other Future Work
      - name: Predicting Forgetting Across Methods
      - name: Limitations
  - name: Appendix
    subsections:
      - name: A. Theory
      - name: B. Source of leftover loss
      - name: C. 150M models
      - name: D. MusicPile
      - name: E. Longer finetuning
      - name: F. LoRA Ranks 4 to 128
      - name: G. Highest stable learning rates
      - name: H. Full intruder counts
      - name: I. Curvature details
      - name: J. LoRA vs full finetuning
      - name: K. Output KL
      - name: L. Loss surface
      - name: M. Pipeline
  - name: AI Usage
---

{% include figure.liquid path="assets/img/2026-12-15-jni2003-sam-lora-forgetting/lossLandscapeUpdate.gif" class="img-fluid rounded z-depth-1" caption="Figure 1: ..." %}

## Motivation

Watts et al. showed that models pretrained with Sharpness Aware Minimization (SAM) forget less after full finetuning compared to models pretrained with AdamW.

Recently, LoRA (Low-Rank Adaptation) <d-cite key="hu2022lora"></d-cite> has become a popular way to finetune LLMs rather than full finetuning. Deeper investigation into LoRA by Shuttleworth et al. <d-cite key="shuttleworth2025lora"></d-cite> found that LoRA creates *intruder dimensions* (new high-rank singular vectors in the weight matrices completely different from the pretrained model). Furthermore, they noted that LoRA models with intruders forget more of their pretraining data.

Putting these ideas together, I wondered if models trained with Watts et al.'s Sharpness-Aware Pretraining can reduce Shuttleworth et al.'s reported LoRA forgetting. How does SAM pretraining affect intruder dimensions (how many form, how strong, how flat the pretraining loss is along them), and how does that manifest in terms of forgetting. My central hypothesis:

The forgetting caused by an intruder grows with the curvature of the pretraining loss along that intruder's direction.

In this blog post I explore:

1. Does SAM pretraining reduce forgetting after LoRA?
  - Does that result hold for LoRA (rank 8 and 64) on the same SAM/AdamW checkpoints and data?
    - Compare at matched finetuning loss, with full finetuning across the same learning rates as reference
2. Does SAM pretraining change intruder dimensions?
  - Do LoRA updates on SAM pretrained weight matrices create fewer or weaker intruder dimensions?
3. Are SAM's intruders in flatter directions?
  - For SAM and AdamW, compare curvature of the pretraining loss along each intruder direction and compare with random directions.
4. What mechanisms impact forgetting?
  - less or weaker intruders, the same intruders in flatter directions, both? Neither?

Forgetting grows with the curvature of the pretraining loss along the whole finetuning update, not along individual intruder dimensions.

## Introduction

### SAM pretraining and forgetting


### LoRA intruder dimensions


### Forgetting and curvature


### Hypothesis


## Experimental Setup

### Models


### Data


### Finetuning


### Comparing at equal learning


### Intruders and curvature


## Negative Forgetting

### What negative forgetting means


### Training the checkpoints longer removes the leftover loss


## SAM pretraining reduces forgetting after LoRA

### At Rank 64 the SAM model forgets less while learning more


### The advantage grows with how much the AdamW model forgets


### The advantage is not from recovering leftover loss


## Intruder counts do not explain why the SAM model forgets less

### At the same learning rate, the SAM model forms half as many intruders


### The count difference fades with longer finetuning and at 150M


### At equal forgetting, the SAM model has slightly more intruders

## Intruders on the SAM model are flatter only because the whole SAM model is flatter

### the SAM model is flatter overall


### intruders are flatter by the same factor as random directions


## Forgetting comes from the whole update not the intruders

### Removing intruders barely changes forgetting


### The whole update lies along flatter directions


## Discussion of Future Work and Implications

### Follow Up Hypothesis


### Other Future Work

### Predicting Forgetting Across Methods


### Limitations

## Appendix

### A. Theory

#### Forgetting as a second-order expansion, and why it can be negative


#### Splitting the estimate into intruder and remaining parts

#### An update with no preferred direction inherits average curvature


### B. Source of leftover loss

### C. 150M models

### D. MusicPile

### E. Longer finetuning

### F. LoRA Ranks 4 to 128

### G. Highest stable learning rates


### H. Full intruder counts

### I. Curvature details

### J. LoRA vs full finetuning


### K. Output KL


### L. Loss surface


### M. Pipeline


## AI Usage
