# Lung Opacity Segmentation and Refinement in Chest CT

## Locked experimental release

This package consolidates the available COVID CT and synthetic-opacity results. Model weights, thresholds, generator and refinement are frozen. It is a course-project results supplement, not evidence of clinically validated hemorrhage detection. It does not replace the earlier complete research archive or contain all earlier model comparisons.

## Data and evaluation scope

The source images are real COVID patient CT scans. Supplied lung and infection masks are used in the existing prepared arrays. The inserted opacity and exact changed-voxel mask are synthetic. The generator cannot establish that inserted opacities resemble traumatic contusion or hemorrhage clinically.

CoronaCases 001–006 were assigned to training, 007–008 to development validation and 009–010 to a reserved set in the synthetic adaptation configuration. This release reports only development patients 007 and 008. Prior use of 009–010 across the wider project has not been independently audited; no independent test claim is made. The two development patients were already inspected during method development. Six variants per patient are repeated measurements, not twelve independent patients.

A separate project log reports successful RICORD preparation for patients 000082 and 000906 (497 CT slices; 294 annotated slices). Patients 000421 and 000800 failed series eligibility. The RICORD target is infectious opacity. Preparation is not completed model evaluation, and no RICORD performance scores are reported here. Unannotated slices must remain unknown reference and excluded from scoring.

## Methods

### Separate 2D automatic-lung downstream experiment

The existing CompactUNet lung model receives CT alone. A separate two-channel infection model receives CT and either a supplied or predicted lung mask. Both predictions are thresholded at 0.5 on the 128×128 in-plane model grid. The infection model was trained using supplied lung masks. Scores are whole-volume Dice averaged across two development patients. The lung model was selected on these same patients. Thus this is a development sensitivity check, not independent automatic-pipeline validation.

### Frozen 3D synthetic experiment

The selected baseline is CompactSwin3D with CT, supplied lung and distance channels; dimension 16; inference patches 32×64×64. CT is clipped to [-1000,400] and normalized by (HU+1000)/1400. Gaussian-weighted overlapping patch inference produces probabilities, thresholded at 0.5. The preceding adaptation run selected baseline epoch 0 because adapted checkpoints did not improve the specified development selection score. No adaptation improvement is claimed.

Insertion is performed on the prepared model grid, not on physical-space isotropic CT. Candidate regions are within the supplied lung, eroded by one grid voxel, outside a two-voxel dilation of existing infection, and within the specified aerated CT range. Random ellipsoidal supports, smoothed boundaries and blended intensities create opacity variants; the exact changed CT voxels define insertion support. Lung and distance channels remain unchanged. Reference infection masks are used to place synthetic insertions away from existing labels and to define evaluation targets; they are not passed into refinement.

Six seeds (1103, 2207, 3301, 4409, 5501, 6607) were fixed before this robustness run. They jointly vary generator draws. This is not a balanced factorial study of size, contrast and location, nor an independent generator-family test.

### Fixed refinement

Seeds are original predictions with probability ≥0.5 inside the supplied lung and reconstructed CT intensity [-750,50] HU. Candidate growth requires probability ≥0.15, intensity within the same range, distance at most two model-grid voxels from an eligible seed, intensity difference at most 200 HU from the nearest seed and six-connected reachability. All original positive predictions are retained. The parameters are experimental choices, not clinically calibrated thresholds. The distance limit is in array voxels, not millimetres. CT intensity reconstruction assumes the original preparation normalization.

Refinement is run separately on original and modified scans, without insertion or infection labels as inference inputs. Existing false positives are preserved and additional unwanted regions are possible. The lung mask is supplied reference anatomy; the 3D pipeline has not been established as fully automatic.

## Metrics

For original prediction A, modified prediction B, insertion support I and existing infection label T:

- Insertion coverage: |B ∩ I| / |I|.
- Added prediction: B ∩ complement(A).
- Added-prediction Dice: Dice(B ∩ complement(A), I).
- Synthetic-union Dice: Dice(B, T ∪ I).
- Added predictions outside insertion: |B ∩ complement(A) ∩ complement(I)|.

Added-prediction Dice measures response to the controlled insertion; it is not a standalone hemorrhage-segmentation score. Added predictions outside the insertion are not automatically false positives because real infection is also present. Original insertion coverage can be nonzero and is retained in the full table. Means give equal weight to each variant, with six variants per patient; therefore both patients have equal overall weight. No significance tests or patient-level confidence intervals are asserted for two patients.

## Results

### Synthetic robustness: all 12 examples

| Metric (mean) | Baseline | Fixed refinement |
| --- | ---: | ---: |
| Insertion coverage | 40.23% | 53.22% |
| Added-prediction Dice | 0.469 | 0.591 |
| Synthetic-union Dice | 0.607 | 0.621 |
| Added predictions outside insertion, voxels | 121.08 | 131.75 |

Coverage increased by 13.00 percentage points. Coverage and added-prediction Dice improved in all 12 paired examples. Refined coverage ranged from 16.67% to 77.66%, demonstrating substantial remaining misses. These broader results are less favorable than the two initial synthetic examples and should be the principal synthetic summary.

| Patient | Baseline coverage | Refined coverage | Baseline added Dice | Refined added Dice |
| --- | ---: | ---: | ---: | ---: |
| 007 | 45.86% | 58.92% | 0.512 | 0.619 |
| 008 | 34.60% | 47.53% | 0.426 | 0.563 |

### Automatic-lung downstream check: separate 2D model

| Metric | Mean Dice |
| --- | ---: |
| Automatic lung | 0.961 |
| Infection using supplied lung | 0.688 |
| Infection using automatic lung | 0.495 |

Replacing supplied masks reduced mean infection Dice by 0.192. High overall lung overlap did not ensure preserved downstream infection performance. Possible contributors include missed diseased lung regions and the training/inference mask distribution change. These possibilities are not established causal findings. This result must not be merged with the 3D synthetic model as though they were the same experiment.

## Figure captions

**Figure 1 — All paired synthetic examples.** Each line connects baseline and fixed refinement for one synthetic insertion. Blue identifies patient 007 and orange patient 008. Twelve variants are clustered within two patients. All planned examples are shown; no performance-based exclusion was applied. Outside-insertion counts are changes relative to each method's original-scan prediction, not total false-positive counts.

**Figure 2 — Automatic-lung downstream check.** Mean Dice on two development patients for automatic lung segmentation and the separate 2D infection model using supplied versus automatic lung input. Lung and infection Dice concern different targets. The chart illustrates the downstream performance drop and is not a comparison of the 3D synthetic models.

**Case overlays — Initial development examples.** The two provided overlay figures show the earlier single insertion per patient, not the twelve-example robustness bank. Cyan denotes known synthetic support; red denotes all predicted lesions, including existing infection. Three slices are illustrated per case. Images use model-grid array coordinates without verified anatomical orientation. They support illustration, not independent voxel-level validation. Full-resolution detail lost during downsampling is not restored.

## Discussion and supported conclusion

The fixed refinement improved controlled synthetic insertion response consistently within this small development benchmark, while remaining incomplete and increasing mean outside-insertion changes. Its value is as a reproducible digital image processing experiment combining probability thresholding, connectivity, intensity constraints and distance transforms. The automatic-lung experiment separately shows that strong anatomy overlap may not preserve downstream lesion performance.

The supported conclusion is: constrained refinement improved synthetic-opacity segmentation on two development CT volumes across twelve generated examples. Generalization to new patients, other synthesis methods and real pulmonary hemorrhage or contusion has not been established. Respiratory-complication prediction is not evaluated because linked clinical outcomes were not supplied.

## Evidence and checks

Tables were reconstructed from the user-supplied robustness console log; 24 method rows form 12 complete paired examples. Arithmetic and record completeness were checked. The automatic means were transcribed from the supplied summary and are marked as such. Model inference and saved patient-level arrays were not independently rerun in this workspace. Existing overlay PNGs were preserved, not regenerated or corrected. A saved-prediction audit on the user's machine remains necessary before claiming voxel-level figure verification.

The supplied code snapshots are included for reproducibility of these extensions. Original model definitions, checkpoints, source datasets, earlier ablations, environment details and original licenses remain in the user's existing project. This release adds no new redistribution permissions for source data, checkpoints or third-party code.

## Subsequent saved-prediction verification

A subsequent locked evidence audit dated November 27, 2026,
collected 203 evidence files and reported zero audit errors.

For CoronaCases 007 and 008:

- Prepared input hashes were verified.
- Exact synthetic insertion support was verified.
- Saved refinement masks matched recomputed refinement masks.

| Metric | Case 007 | Case 008 |
| --- | ---: | ---: |
| Original Dice | 0.540705 | 0.696982 |
| Synthetic-union Dice | 0.562331 | 0.697414 |
| Insertion coverage | 77.5841% | 72.2598% |
| Added-prediction Dice | 0.800771 | 0.709248 |

These are two audited development examples, not the complete
twelve-example robustness benchmark or an independent test set.

The audit did not rerun model inference, establish historical
training access, resolve all split mentions, or regenerate
all historical figures.

The saved-prediction audit partially addresses the outstanding
verification requirement described in the earlier release.

Evidence:
[Locked audit summary](../Results/Locked_Evidence_20261127_174607_584185/audit_summary.json)
