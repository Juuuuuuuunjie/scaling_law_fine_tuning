import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("downstream_scaling_results.csv")

plt.figure()
plt.plot(df["data_fraction"], df["best_val_acc"], marker="o")
plt.xscale('log')
plt.xlabel("Pretraining Data Fraction (Log)")
plt.ylabel("Best Val Accuracy")
plt.title("Downstream Scaling Curve")
# plt.grid(True)
plt.show()
# plt.savefig("/mnt/tos/LargeScaleScalingLawResults/results/downstream_scaling_curve.png", dpi=200)
