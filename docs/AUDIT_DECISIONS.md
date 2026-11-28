# Scientific Audit and Review Decisions

## 1. Purpose

This document records the scientific interpretation and
verification decisions for the Pulmonary CT Analysis project.

It distinguishes demonstrated experimental findings from
unverified assumptions and future clinical objectives.

## 2. Dataset and split decisions

- CoronaCases 001-006: training allocation in the synthetic
  adaptation configuration.
- CoronaCases 007-008: development validation.
- CoronaCases 009-010: reserved allocation in that configuration.
- Historical access to reserved cases has not been conclusively
  established across all earlier experiments.
- No independent test-set claim is made without further review.
- Slice-level leakage experiments are methodological controls,
  not evidence of independent patient-level generalization.

## 3. Synthetic experiment decisions

- Source CT images are real COVID chest CT volumes.
- Inserted opacities and insertion support masks are synthetic.
- Synthetic opacity response is not clinical hemorrhage detection.
- Twelve robustness examples represent six variants per patient
  across two development patients.
- These examples must not be treated as twelve independent patients.
- All twelve paired examples are retained in the principal summary.
- No statistical significance or population-level confidence
  interval is claimed from two development patients.

## 4. Model selection decisions

- The frozen CompactSwin3D baseline was retained at epoch 0.
- Adapted checkpoints did not improve the specified development
  selection criterion.
- No successful adaptation-training improvement is claimed.
- Fixed refinement is evaluated separately from model training.
- Supplied lung masks remain an input to the 3D synthetic pipeline.
- The 3D pipeline is not established as fully automatic.

## 5. Refinement decisions

The refinement combines:

- Probability thresholding.
- CT intensity constraints.
- Euclidean distance transforms.
- Six-connected region growth.
- Anatomical containment.

All original positive predictions are retained.

Improved insertion coverage must be interpreted alongside
additional predictions outside the insertion support.

Outside-insertion changes are not automatically false positives.

Distance constraints are expressed in model-grid voxels,
not physical millimetres.

## 6. Automatic lung segmentation

The separate 2D experiment reported:

- Automatic lung Dice: 0.961.
- Infection Dice with supplied lung masks: 0.688.
- Infection Dice with automatic lung masks: 0.495.

High lung segmentation overlap did not guarantee preservation
of downstream infection segmentation performance.

These findings must not be merged with the 3D synthetic
refinement experiment.

## 7. External dataset status

RICORD preparation was reported for two eligible patients,
comprising 497 CT slices and 294 annotated slices.

Preparation does not establish external model validation.

Unannotated slices must remain unknown reference rather than
being automatically treated as negative labels.

No RICORD performance claim is made.

## 8. Completed evidence checks

The November 27, 2026 locked evidence audit reported:

- 203 evidence files collected.
- Zero reported audit errors.
- Prepared input hashes verified for cases 007 and 008.
- Exact synthetic insertion support verified.
- Saved refinement masks matched recomputed refinement masks
  for both audited development examples.

## 9. Outstanding verification

- Historical training access and split interpretation.
- Independent model inference reproduction.
- Verification of all historical figures.
- Independent patient-level generalization.
- External clinical validation.
- Fresh-environment reproducibility.
- Dataset and third-party redistribution permissions.

## 10. Supported scientific conclusion

Constrained digital image processing refinement improved
controlled synthetic-opacity response within a small
development benchmark.

The experiments demonstrate methodological feasibility,
not clinically validated pulmonary hemorrhage detection
or respiratory-complication prediction.

## Evidence references

- [Methods and results](RESULTS_AND_METHODS.md)
- [Locked audit summary](../Results/Locked_Evidence_20261127_174607_584185/audit_summary.json)
- [Split review evidence](../Results/Locked_Evidence_20261127_174607_584185/split_mentions_REVIEW_ONLY.json)
- [Master 3D results](../Publication/Main_Tables/MASTER_FINAL_3D_RESULTS.csv)
