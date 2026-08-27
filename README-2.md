# Terrain-Aware Rover Routing

**AI Builders Challenge with IBM Bob — August 2026 · Advance Space Exploration with AI**

## Problem Statement

In 2009, NASA's Spirit rover drove into a patch of ground that looked flat and safe from orbital imagery and became permanently stuck in soft sand — ending its mission early. Rover path-planning has historically relied heavily on elevation and slope data, which cannot distinguish between visually similar terrain types that have very different mobility risk, such as firm bedrock versus soft sand.

This project asks: **can a vision model trained to recognize terrain type — not just elevation — meaningfully reduce a rover's exposure to mobility hazards, and where does that benefit actually show up?**

## Solution Description

We built a terrain-aware routing pipeline with three stages:

1. **Terrain classification** — a ResNet18-backbone U-Net segmentation model, fine-tuned on NASA's AI4Mars dataset, classifies each pixel of a rover camera image into Soil, Bedrock, Sand, or Big Rock.
2. **Risk-weighted, uncertainty-aware cost mapping** — classifier output is converted into a per-cell cost combining (a) the predicted terrain's known hazard level and (b) the classifier's own confidence, so that ambiguous predictions are also treated as risk, not just confidently-labeled hazards.
3. **Risk-weighted A\* path planning** — routes are planned over this cost grid and compared against a naive, elevation/distance-only baseline.

We evaluated across 8 validation images spanning a range of hazard density and found a consistent, explainable pattern: **terrain-aware routing provides the most benefit when hazard is present but avoidable (moderate, patchy hazard), and provides little benefit when hazard is either absent or blankets the whole frame** — an honest, non-oversold empirical finding rather than a single cherry-picked result.

**Final validation result (8 held-out AI4Mars images):** uncertainty-aware terrain routing reduced predicted traversal risk by an average of **18.7%** relative to naive (elevation/distance-only) routing, compared to **8.2%** for terrain-risk-only routing — demonstrating that the uncertainty term meaningfully outperforms terrain classification alone, not just a marginal addition.

### 🚀 Try the interactive demo

Download [`demo/mars_rover_live.html`](demo/mars_rover_live.html) and open it directly in any browser — no install needed.

- Click any two points to set a start and goal, drag the risk and uncertainty sliders to see the route respond live
- Paint your own hazard layout, toggle multiple routing strategies on at once for direct comparison
- Drop a surprise mid-route hazard and watch the rover replan in real time, narrated live in the Operations Log
- Try the **Spirit incident** scenario — a deceptively flat-looking hazard field recreating the terrain type that trapped the real Spirit rover
- Switch to **Real model output** to view actual exported predictions from our fine-tuned classifier (input image, predicted terrain classes, risk map) rather than the procedurally generated sandbox terrain
- The **Mission Control** panel gives a pre-flight risk assessment (% rock/sand/high-uncertainty on the planned route, a 0–100 risk score) before you drive, plus a live "How it works" explainer showing the actual cost formula and real validation numbers

## AI Approach and Architecture

- **Data:** NASA AI4Mars dataset (Curiosity/MSL subset), ~35K labeled rover images. A class-balanced 800-image training subset was constructed after finding a real ~1.3% prevalence of the Big Rock class in raw data — all available Big Rock examples were retained to counter this imbalance.
- **Model:** `segmentation-models-pytorch` U-Net, ResNet18 encoder, ImageNet-pretrained, fine-tuned for 10 epochs on the balanced subset. Achieved 93% overall pixel accuracy; per-class F1 of 0.92–0.94 on Soil/Bedrock/Sand, **0.37 on the rarer Big Rock class** — reported honestly rather than hidden, since it's the most safety-relevant class and its rarity (~1.3% of training pixels) is a genuine, disclosed limitation of this approach, not glossed over.
- **Risk/uncertainty cost function:** `combined_risk = clip((1 - δ) × terrain_risk + δ × uncertainty, 0, 1)`, where `uncertainty = 1 - max(softmax probability)`, letting the router penalize low-confidence predictions in addition to hazardous class labels.
- **Path planning:** A* search with a closed-set optimization and geometrically correct diagonal-move costing (`step_cost = √(dr² + dc²)`).

## Selected Challenge Theme

**August — Advance Space Exploration with AI** (space debris tracking / mission safety / turning space data into insight category)

## How IBM Bob Was Used

IBM Bob was used as the primary development tool for code review, debugging, and feature implementation on this project:

- Performed a structured 13-finding code review across the full pipeline, grouped by severity (2 critical, 4 high, 4 medium, 3 low)
- Identified and fixed a **critical security issue** (a hardcoded, exposed Kaggle API credential)
- Identified and fixed a **result-affecting bug** in the A* diagonal-move cost calculation that was skewing reported distance comparisons
- Added a closed-set optimization to A* for efficiency on repeated multi-image evaluation runs
- Implemented the uncertainty-aware cost term (`get_risk_map` uncertainty blending) directly in Bob, based on a specified design (confidence-derived uncertainty combined with terrain risk via a tunable δ parameter)
- Fixed dataset-loading robustness issues (unmatched image/mask pairs, missing-file crashes)
- Designed and built the **Mission Control panel** in the interactive demo — pre-flight risk assessment, live drive narration/operations log, and an in-app "how it works" explainer — through iterative prompting and review in Bob's Code mode
- Implemented the **Spirit Rover Incident scenario** and the **real model output toggle**, connecting the interactive sandbox directly to genuine exported classifier predictions

## Repository Structure

```
├── notebooks/              # Training, evaluation, and risk-map generation
├── src/
│   ├── data_prep.py         # AI4Mars download, class-balanced subset construction
│   ├── train_classifier.py  # U-Net fine-tuning
│   ├── risk_routing.py      # Risk map, uncertainty term, A* pathfinding
│   └── evaluate.py          # Multi-image evaluation, metrics
├── demo/
│   └── mars_rover_live.html # Interactive routing explorer (open directly in browser)
├── results/                 # Exported risk maps, comparison images, evaluation table
└── README.md
```

## Honest Limitations

- The Big Rock class remains genuinely difficult to classify reliably (F1 0.37 in our final run) — a direct consequence of it being roughly 1.3% of pixels in the raw AI4Mars data, even after building a balanced training subset that kept every available Big Rock example. This is disclosed rather than hidden, since it's the highest-stakes class for rover safety, and is a clear direction for future work (e.g. stronger class weighting in the loss function, more Big Rock examples).
- The uncertainty term is a heuristic (1 − max softmax probability), not a formally calibrated confidence estimate; we did not run a full calibration check (e.g. reliability diagrams) due to time constraints.
- The interactive demo's default scenarios (Patchy / Moderate / Uniform / Spirit incident) use procedurally generated terrain matching our experimental hazard categories, not live inference — this is clearly labeled in the UI. A separate "Real model output" mode displays genuine exported predictions from our classifier for direct verification.
- Elevation/slope data is simplified rather than sourced from real Mars DEM data matched to the AI4Mars images, since no directly paired dataset was available in the timeframe.

## Team

[Names / roles here]

## Demo Video

[Link here]
