# OD_Image_Quant_PTQ

**Phase 2 item `PostTrainingQuantization` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled FL36 data; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| PostTrainingQuantization | M01 perception.detection | none (no training) | inference only | pass | 0.589 mean over 2 seeds (range 0.577 - 0.601) |

## Method

Simulated W8A8: per-channel symmetric INT8 weights, per-tensor asymmetric INT8 activations, min/max calibration on 256 training images, applied to the fp32 reference (weights in the summary repository).

Paper: Jacob et al., Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference, CVPR 2018 (arXiv:1712.05877)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| ptq_int8 | 777 | pass | mAP50_FL36_36cls | 0.577 | - -> - | 0.01 | map50_fp32=0.578, drop=0.001, peak_vram_gb=0.270 |
| ptq_int8_s778 | 778 | pass | mAP50_FL36_36cls | 0.601 | - -> - | 0.01 | map50_fp32=0.607, drop=0.006, peak_vram_gb=0.270 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

No trained weights for this item; it is applied to the fp32 reference CenterNet released in [OD_Wave1_FL36](https://github.com/Statera-Workshop/OD_Wave1_FL36).

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python det_train.py --method ptq --name ptq_int8 --epochs 30 --lr 0.0001 --init $P2_ROOT/results/base_fp32/model.pth
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- FL36 is synthetic and controlled; nothing here is a robot, Jetson or driving-stack result.
- Quantisation is simulated (fake-quant); it measures accuracy, not INT8 speed.
