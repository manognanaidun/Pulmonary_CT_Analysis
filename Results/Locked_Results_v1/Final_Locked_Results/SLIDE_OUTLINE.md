# Presentation content

1. **Objective:** segment lung opacities in CT and assess a constrained refinement method. COVID data provide real labels; synthetic insertions permit controlled response checks.
2. **Data:** CoronaCases train 001–006, development 007–008. Synthetic benchmark: six variants per development patient. No independent test claim until wider split history is audited.
3. **Pipeline:** normalized CT + supplied lung + distance → frozen 3D model → fixed connectivity/intensity/distance refinement.
4. **DIP concepts:** clipping and normalization; bilinear image versus nearest-neighbor mask resizing; erosion/dilation; Gaussian smoothing; connected components; distance transforms; thresholding; overlap measurement.
5. **Synthetic results:** show Figure 1. Mean coverage 40.23% → 53.22%; added Dice 0.469 → 0.591. All 12 improve on both measures, but worst refined coverage is 16.67%.
6. **Qualitative illustration:** show case overlays. Explicitly call them initial synthetic development examples, separate from the robustness bank.
7. **Automatic-pipeline limitation:** show Figure 2. Lung Dice 0.961; infection Dice drops 0.688 → 0.495 with automatic masks in the separate 2D experiment.
8. **Conclusion:** promising controlled refinement; two-patient development evidence. Real hemorrhage, clinical volumes and complication prediction remain untested.

Use the final report's figure captions. Do not label synthetic insertion as real hemorrhage or describe model-grid dimensions as physical sizes.
