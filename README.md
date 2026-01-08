Temporal-Anchor3DLane
Enhanced 3D Lane Detection with Multi-Task Losses and LSTM Fusion
Paper (arXiv): https://arxiv.org/abs/2512.11869

📌 Overview
Temporal-Anchor3DLane is a research-oriented framework for monocular 3D lane detection that extends the Anchor3DLane paradigm with improved multi-task loss design and temporal modeling.

The method addresses key challenges in 3D lane detection:

Regression instability and sensitivity to outliers

Weak global geometric supervision

Imbalanced multi-task optimization

Temporal inconsistency across video frames

By integrating Balanced L1 loss, Chamfer point-set distance, uncertainty-based loss weighting, and a lightweight per-anchor LSTM fusion module, the proposed approach significantly improves robustness and temporal smoothness without increasing inference complexity.

On the OpenLane benchmark, Temporal-Anchor3DLane achieves:

+6.2 F1 improvement over the Anchor3DLane baseline

Smoother temporal lane trajectories

Real-time inference capability

✨ Key Contributions
Temporal LSTM Fusion
A lightweight per-anchor LSTM that aggregates features across consecutive frames, replacing heavy Transformer-based temporal modeling.

Multi-Task Loss Suite

Balanced L1 loss for stable regression

Chamfer curve loss for global geometric alignment

Uncertainty-based task weighting

Focal loss for classification

Dice loss for visibility and masking

ESCOP-Based Training Refinement
Progressive weighting of geometric and temporal losses to stabilize optimization and enforce curve-level consistency.

🗂️ Repository Structure
Temporal-Anchor3DLane/
├── Anchor3DLane/ # Base Anchor3DLane code (flattened)
├── configs/ # Training and evaluation configs
├── datasets/ # Dataset loaders (OpenLane)
├── models/ # Network architectures and heads
├── losses/ # Multi-task loss implementations
├── temporal/ # LSTM fusion modules
├── scripts/
│ ├── train.sh
│ └── eval.sh
├── tools/ # Utility scripts
├── requirements.txt
├── README.md
└── LICENSE

Note: Dataset files and trained checkpoints are intentionally excluded.

🧪 Dataset
This project uses the OpenLane dataset.

Please follow the official OpenLane instructions to download and prepare the dataset:

https://github.com/OpenPerceptionX/OpenLane

After downloading, organize the dataset as required by the provided dataloader.

⚙️ Installation
1. Create conda environment
conda create -n temporal_lane python=3.8 -y
conda activate temporal_lane

2. Install dependencies
pip install -r requirements.txt

Typical dependencies include:

PyTorch

torchvision

numpy

opencv-python

matplotlib

tqdm

scipy

🚀 Training
Run training using the provided script:

bash scripts/train.sh

Or directly via Python:

python tools/train.py --config configs/temporal_anchor3dlane.yaml

Key training settings:

Sequence length: T = 3

Losses: Balanced L1 + Chamfer + uncertainty weighting

Temporal fusion: per-anchor LSTM

📊 Evaluation
Run evaluation on the validation set:

bash scripts/eval.sh

Or:

python tools/eval.py --config configs/temporal_anchor3dlane.yaml --checkpoint path/to/checkpoint.pth

Metrics:

F1 score

Accuracy (Acc)

Temporal smoothness (qualitative)

📈 Results (OpenLane Validation)
Method | F1 | Acc
Baseline Anchor3DLane | 80.1 | 89.5

Balanced L1 | 81.7 | 90.6

Chamfer Loss | 83.4 | 91.2

Uncertainty Weighting | 84.0 | 92.1

Temporal LSTM Fusion | 86.3 | 93.8

🔬 Method Summary
For each anchor, features from multiple frames are aggregated and passed through an LSTM to obtain a temporally fused representation, which is then used by the detection heads. This enforces temporal smoothness while remaining computationally efficient.

📄 Paper
Temporal-Anchor3DLane: Enhanced 3D Lane Detection with Multi-Task Losses and LSTM Fusion
CVPR 2026 (under review)

Code and pretrained models will be released publicly upon publication.

🧠 Acknowledgements
This project builds upon Anchor3DLane and Anchor3DLane++.
We thank the authors for making their work publicly available.

📚 Citation
If you find this work useful, please cite:

@article{temporalanchor3dlane2026,
title={Temporal-Anchor3DLane: Enhanced 3D Lane Detection with Multi-Task Losses and LSTM Fusion},
author={Shainu Suhas, D. and Rahul, G. and Muni, K.},
journal={CVPR},
year={2026}
}

📬 Contact
Shainu Suhas D. — suhas.221cs121@nitk.edu.in
Rahul G. — gantarahul.221cs121@nitk.edu.in
Muni K. — kethavathmuni.221cs131@nitk.edu.in

If you want, next I can:

Add a CITATION.cff

Prepare a camera-ready public release

Review your repo structure before CVPR submission
