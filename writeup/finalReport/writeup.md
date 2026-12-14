---
layout: distill
title: "Demo Submission: Empirical Scaling Laws Under Limited Compute Budgets"
description: A demonstration final project blog post for SDL26Fall illustrating the ICLR 2026 Blogposts (Distill) format, including equations, static figures, interactive HTML charts, BibTeX citations, footnotes, code blocks, and Mermaid diagrams.
date: 2026-12-15
future: true
htmlwidgets: true
tags: demo scaling-laws optimization
categories: final-project

mermaid:
  enabled: true
  zoomable: true

authors:
  - name: Alice Chen
    affiliations:
      name: SDL26Fall, Group 01
  - name: Bob Zhang
    affiliations:
      name: SDL26Fall, Group 01

bibliography: 2026-12-15-group01-demo-scaling-laws.bib

toc:
  - name: Introduction
  - name: Problem Formulation
  - name: Experimental Results
    subsections:
      - name: Interactive Compute-Optimal Explorer
  - name: Implementation Sketch
  - name: Pipeline Overview
  - name: Takeaways
---

> **Note (Demo Post):** This is a simulated student submission for **SDL26Fall Final Project** (`group01`) demonstrating every major feature supported by the ICLR 2026 Blogposts template. Course staff can remove or archive this post once real student submissions arrive.

## Introduction

Neural scaling laws show that validation cross-entropy loss decays smoothly as a power law in model parameter count $$N$$, dataset size $$D$$, and training compute $$C$$ <d-cite key="kaplan2020scaling,hoffmann2022chinchilla"></d-cite>. However, in course-scale experiments where total compute is constrained to a handful of GPU-hours, hyperparameter choices such as batch size and learning-rate schedule can easily dominate the asymptotic trend.<d-footnote>In practice, learning-rate warmup and cosine decay horizon need to be matched to the exact token budget rather than truncated mid-schedule.</d-footnote>

In this demo project, we illustrate how a clean Distill-style blog post presents methodology, figures, interactive plots, and concise takeaways in a single self-contained page.

## Problem Formulation

Following the Chinchilla parametric loss formulation <d-cite key="hoffmann2022chinchilla"></d-cite>, we model expected validation loss as:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
$$

subject to the approximate compute constraint $$C \approx 6 N D$$ for dense Transformer language models. Minimizing $$L(N, D)$$ with a Lagrange multiplier yields the compute-optimal allocation:

$$
N_{\text{opt}}(C) \propto C^{a}, \quad D_{\text{opt}}(C) \propto C^{b}, \quad \text{where } a = \frac{\beta}{\alpha + \beta},\; b = \frac{\alpha}{\alpha + \beta}.
$$

## Experimental Results

Figure 1 compares synthetic isoFLOP curves across three fixed compute budgets using the repository's `figure.liquid` include tag (which automatically handles the `/SDL26Fall-FinalProject` base URL).

<div class="row mt-3">
  <div class="col-sm mt-3 mt-md-0">
    {% include figure.liquid path="assets/img/2026-12-15-group01-demo-scaling-laws/scaling_curve.png" class="img-fluid rounded z-depth-1" caption="Figure 1: Illustrative IsoFLOP validation loss curves across three compute budgets (synthetic demo data)." %}
  </div>
</div>

### Interactive Compute-Optimal Explorer

Students can also embed self-contained interactive HTML charts saved under `assets/html/<SLUG>/`. Adjust the compute budget slider below to inspect how the optimal parameter count $$N_{\text{opt}}$$ shifts as compute scales:

<div class="l-page">
  <iframe
    src="{{ '/assets/html/2026-12-15-group01-demo-scaling-laws/interactive_loss.html' | relative_url }}"
    frameborder="0"
    scrolling="no"
    height="430px"
    width="100%"
    title="Interactive IsoFLOP Curve Explorer"
  ></iframe>
</div>

## Implementation Sketch

Syntax-highlighted code blocks work out of the box with standard fenced Markdown or Liquid `highlight` blocks:

```python
import math

def chinchilla_loss(N: float, D: float, E: float = 1.69, A: float = 406.4, B: float = 410.7,
                    alpha: float = 0.34, beta: float = 0.28) -> float:
    """Parametric scaling law loss L(N, D) from Hoffmann et al. (2022)."""
    return E + A * (N ** -alpha) + B * (D ** -beta)

def optimal_params(C: float, A: float = 406.4, B: float = 410.7,
                   alpha: float = 0.34, beta: float = 0.28) -> tuple[float, float]:
    """Closed-form compute-optimal (N_opt, D_opt) under C = 6 * N * D."""
    G = (alpha * A / (beta * B)) ** (1.0 / (alpha + beta))
    a = beta / (alpha + beta)
    N_opt = G * ((C / 6.0) ** a)
    D_opt = (C / 6.0) / N_opt
    return N_opt, D_opt
```

## Pipeline Overview

Mermaid diagrams can be written directly inside fenced `mermaid` blocks (remember to enable `mermaid.enabled: true` in the front matter):

```mermaid
flowchart LR
  A[Fork Course Repo] --> B[Create _posts/SLUG.md + assets]
  B --> C[Local Preview via Docker]
  C --> D[Open Pull Request with title=SLUG]
  D --> E{PR Validation CI}
  E -- Pass --> F[TA Reviews & Merges]
  E -- Fail --> B
  F --> G[Auto-Deploy to Course Website]
```

## Takeaways

1. **Self-contained assets**: Keeping all figures in `assets/img/<SLUG>/`, interactive charts in `assets/html/<SLUG>/`, and citations in `assets/bibliography/<SLUG>.bib` guarantees zero broken links across all student posts.
2. **Readable exposition**: Combining equations, concise captions, and interactive inspection makes grading and peer reading much faster than static PDF reports.
3. **Reproducibility**: Link your project code repository and clearly document hyperparameters, seeds, and evaluation protocols.
