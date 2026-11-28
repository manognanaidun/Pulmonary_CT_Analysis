from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root / "Code/audit_mask_robustness.py"
destination = root / "Code/audit_channel_ablation.py"

text = source.read_text(encoding="utf-8-sig")


def replace_once(old, new):
    global text
    count = text.count(old)
    if count != 1:
        raise RuntimeError(
            f"Expected exactly one matching section, found {count}. "
            "Original script has not been changed."
        )
    text = text.replace(old, new, 1)


replace_once(
    'CONDITIONS = ("reference", "eroded_1voxel", "dilated_1voxel")',
    '''CONDITIONS = (
    "reference",
    "lung_only_eroded",
    "lung_only_dilated",
    "distance_only_eroded",
    "distance_only_dilated",
)'''
)

replace_once(
    '"validation_mask_robustness_" +',
    '"validation_channel_ablation_" +'
)

replace_once(
    'elif condition == "eroded_1voxel":',
    'elif condition.endswith("_eroded"):'
)

replace_once(
    '''        lung = resize(changed, nearest=True) > 0.5
        distance = distance_input(changed, spacing)''',
    '''        perturbed_lung = resize(changed, nearest=True) > 0.5
        perturbed_distance = distance_input(changed, spacing)

        # Deliberately isolate the input channels.
        if condition.startswith("lung_only_"):
            lung = perturbed_lung
            distance = saved_distance
        elif condition.startswith("distance_only_"):
            lung = saved_lung
            distance = perturbed_distance
        else:
            lung = perturbed_lung
            distance = perturbed_distance'''
)

replace_once(
    '''            "condition": condition,
            "source_lung_voxels": int(changed.sum()),''',
    '''            "condition": condition,
            "lung_channel_changed": condition.startswith("lung_only_"),
            "distance_channel_changed": condition.startswith("distance_only_"),
            "source_lung_voxels": int(changed.sum()),'''
)

replace_once(
    '"scope": "Exploratory validation-only mask sensitivity test",',
    '"scope": "Exploratory validation-only channel ablation",'
)

replace_once(
    '"Mask and distance change together in the three-channel model",',
    '''"Lung and distance inputs are intentionally inconsistent in ablations",
        "These are diagnostic interventions, not realistic deployment inputs",
        "Source-mask changes in input_checks describe the perturbation used "
        "to construct the changed channel",'''
)

replace_once(
    '''    "ct_and_infection_reference": "Unchanged",''',
    '''    "ct_and_infection_reference": "Unchanged",
    "channel_intervention": (
        "lung_only: change binary lung, retain saved distance; "
        "distance_only: retain saved lung, change distance"
    ),'''
)

# Check syntax before writing or executing the generated script.
compile(text, str(destination), "exec")
destination.write_text(text, encoding="utf-8")
print("Created:", destination)
print("Original robustness script preserved.")
