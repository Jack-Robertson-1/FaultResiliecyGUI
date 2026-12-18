import torch
from models import models
from decode import load_image_tensor, decode_output
from methods.ecc import (
    compute_ecc_overhead,
    inject_weight_fault,
    apply_sec,
    apply_secded,
    apply_dec,
    restore_weight,
)

IMAGE_PATH = r"C:\Users\218ro\rareplanes\test\PS-RGB_tiled\108_10400100457A8A00_tile_68.png"
N_TRIALS = 500   # bump to 1000+ for cleaner poster numbers

ECC_VARIANTS = {"SEC": apply_sec, "SECDED": apply_secded, "DEC": apply_dec}

img_tensor = load_image_tensor(IMAGE_PATH)

# golden baseline from an unmodified model
with torch.no_grad():
    raw_golden = models[1](img_tensor)
golden = decode_output(raw_golden, models[1])
golden_classes = sorted([g[0] for g in golden])

compute_ecc_overhead(models[0])

stats = {
    name: {"corrected": 0, "miscorrected": 0, "detected_uncorrected": 0,
           "undetected": 0, "sdc": 0, "masked": 0}
    for name in ECC_VARIANTS
}

print(f"\nRunning {N_TRIALS} trials of random multi-bit (2-7) weight faults...")
for trial in range(N_TRIALS):
    # "multi" fault type is random 2-7 bits, same definition faults.py has used all along
    param, idx, orig_val, corrupted_val, diff = inject_weight_fault(models[0], fault_type="multi")

    for variant_name, apply_fn in ECC_VARIANTS.items():
        final_val, status = apply_fn(orig_val, corrupted_val, diff)
        param.data.view(-1)[idx] = final_val

        with torch.no_grad():
            raw = models[0](img_tensor)
        result = decode_output(raw, models[0])
        result_classes = sorted([r[0] for r in result])

        if status in stats[variant_name]:
            stats[variant_name][status] += 1

        if result_classes == golden_classes:
            stats[variant_name]["masked"] += 1
        else:
            stats[variant_name]["sdc"] += 1

        restore_weight(param, idx, orig_val)

    if (trial + 1) % 50 == 0:
        print(f"  {trial + 1}/{N_TRIALS} trials done")

print("\n" + "=" * 70)
print("RESULTS - Random Multi-Bit Flip (2-7 bits), per ECC variant")
print("=" * 70)
print(f"{'Variant':<10} {'SDC%':>8} {'Corrected':>10} {'Miscorr':>8} {'Det-NC':>8} {'Undet':>8}")
print("-" * 70)
for name, s in stats.items():
    total = s["sdc"] + s["masked"]
    sdc_pct = (s["sdc"] / total * 100) if total else 0
    print(f"{name:<10} {sdc_pct:>7.1f}% {s['corrected']:>10} {s['miscorrected']:>8} "
          f"{s['detected_uncorrected']:>8} {s['undetected']:>8}")

print("\n" + "=" * 70)
print("Paste these directly into chart1_outcomes.py:")
print("=" * 70)
print("corrected =", [stats[v]["corrected"] for v in ECC_VARIANTS])
print("miscorrected =", [stats[v]["miscorrected"] for v in ECC_VARIANTS])
print("detected_uncorrected =", [stats[v]["detected_uncorrected"] for v in ECC_VARIANTS])
print("undetected =", [stats[v]["undetected"] for v in ECC_VARIANTS])
print("\nAnd for chart2_tradeoff.py:")
print("sdc_pct =", [round((stats[v]["sdc"] / (stats[v]["sdc"] + stats[v]["masked"]) * 100), 1) for v in ECC_VARIANTS])
