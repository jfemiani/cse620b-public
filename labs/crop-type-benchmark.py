# %% [markdown]
# # Crop-type mapping with pretrained models
#
# Compare two pretrained classifiers on the same 512 fields from Belle-Île, a
# small island subset of the BreizhCrops benchmark. The classifiers use 2017
# Sentinel-2 time series averaged over each field, and predict one of nine
# crop or meadow classes. This is **field classification**, not pixel-wise
# segmentation or field-boundary detection.
#
# The authors trained the supplied models on FRH01–FRH03 and held out FRH04;
# the island field IDs are contained in FRH04. This small, nonrepresentative
# subset is useful for class discussion, not for claiming a benchmark-wide score.
# See the [lab](https://jfemiani.github.io/cse620b-public/labs/agricultural-remote-sensing.html)
# for instructions, what to hand in, other benchmarks, and the optional PASTIS
# extension. Complete the code and written responses marked **Your turn**.
#
# **Partners:** Replace this text with your names.

# %%
%pip -q install breizhcrops==0.0.4.1

# %%
import breizhcrops as bzh
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

print("PyTorch:", torch.__version__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# %% [markdown]
# ## Load one shared sample
#
# The initial download is approximately 11 MB of compressed imagery, plus
# metadata and model weights. BreizhCrops' default preprocessing scales the
# 13 L1C bands and samples 45 observations per field. We seed that random
# sampling and prepare the inputs **once**, so the models see identical fields
# and identical observations.

# %%
seed = 42
np.random.seed(seed)
dataset = bzh.BreizhCrops("belle-ile", root="breizhcrops_data", year=2017, level="L1C")
class_names = dataset.classname.tolist()
indices = np.random.default_rng(seed).choice(len(dataset), size=512, replace=False)
samples = [dataset[int(index)] for index in indices]
inputs = torch.stack([sample[0] for sample in samples])
truth = np.array([sample[1].item() for sample in samples])
field_ids = [sample[2] for sample in samples]

print(f"Selected {len(truth)} fields from {len(dataset)} labeled island fields.")
print("Input shape: fields × observations × spectral bands =", tuple(inputs.shape))
print(pd.Series(truth).map(dict(enumerate(class_names))).value_counts().to_string())

# %% [markdown]
# ## Inspect a time series
#
# These L1C inputs are top-of-atmosphere reflectance: the measured light
# includes atmospheric effects and has not been corrected to surface
# reflectance. The index below uses B8 near-infrared and B4 red; it is an
# illustrative top-of-atmosphere NDVI, not a crop-health diagnosis.
# Observations were sampled and ordered by the dataset loader, so the
# horizontal axis is an observation index, not a calendar date.

# %%
model_bands = ["B1", "B10", "B11", "B12", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9"]
red = inputs[0, :, model_bands.index("B4")].numpy()
nir = inputs[0, :, model_bands.index("B8")].numpy()
ndvi = np.divide(nir - red, nir + red, out=np.full_like(red, np.nan), where=(nir + red) != 0)
fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(ndvi, marker=".", linewidth=1)
ax.set(title=f"Field {field_ids[0]} — reference: {class_names[truth[0]]}",
       xlabel="Ordered observation index", ylabel="Top-of-atmosphere NDVI")
ax.grid(alpha=0.3)
plt.show()

# %% [markdown]
# ## Run the pretrained Transformer
#
# No model is trained or fine-tuned here. The benchmark's package downloads its
# published weights. Report overall accuracy and macro F1: macro F1 averages
# class F1 scores equally over the classes present in this sample. Also inspect
# the confusion matrix; its rows are reference classes and columns are predictions.

# %%
present_classes = np.unique(truth)

def report(name, prediction):
    accuracy = accuracy_score(truth, prediction)
    macro_f1 = f1_score(truth, prediction, labels=present_classes, average="macro", zero_division=0)
    print(f"{name}: accuracy = {accuracy:.1%}; macro F1 on present classes = {macro_f1:.1%}")
    return accuracy, macro_f1

majority = np.bincount(truth, minlength=len(class_names)).argmax()
print("Most common reference class:", class_names[majority])
report("All-fields majority reference baseline", np.full_like(truth, majority))

model = bzh.models.pretrained("Transformer", device=device)
with torch.inference_mode():
    transformer_predictions = torch.cat([
        model(batch.to(device)).argmax(dim=1).cpu()
        for batch in inputs.split(64)
    ]).numpy()
report("Transformer", transformer_predictions)

# %%
matrix = confusion_matrix(truth, transformer_predictions, labels=np.arange(len(class_names)))
fig, ax = plt.subplots(figsize=(9, 6))
im = ax.imshow(matrix, cmap="Blues")
ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
ax.set_yticks(range(len(class_names)), class_names)
ax.set(xlabel="Predicted class", ylabel="Reference class", title="Transformer: field counts")
for row in range(len(class_names)):
    for col in range(len(class_names)):
        if matrix[row, col]:
            ax.text(col, row, matrix[row, col], ha="center", va="center",
                    color="white" if matrix[row, col] > matrix.max() / 2 else "black")
fig.colorbar(im, ax=ax, label="Fields")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Compare a second pretrained model
#
# Run the published LSTM on the same prepared fields. Compare the scores and
# look at examples where the predictions differ.

# %%
model = bzh.models.pretrained("LSTM", device=device)
with torch.inference_mode():
    lstm_predictions = torch.cat([
        model(batch.to(device)).argmax(dim=1).cpu()
        for batch in inputs.split(64)
    ]).numpy()
report("LSTM", lstm_predictions)

comparison = pd.DataFrame({
    "field_id": field_ids,
    "reference": [class_names[i] for i in truth],
    "Transformer": [class_names[i] for i in transformer_predictions],
    "LSTM": [class_names[i] for i in lstm_predictions],
})

# %% [markdown]
# ## Your turn 1: Compare crop classes
#
# Compute precision, recall, F1, and support (number of reference fields) for
# each class present in `truth`, for **both** models. You can use
# `sklearn.metrics.classification_report`: pass `truth`, a model's predictions,
# `labels=present_classes`, `target_names=[class_names[i] for i in present_classes]`,
# and `zero_division=0`. Print both reports.
#
# Which class has the fewest reference fields? Identify one class for which
# the models' recall differs and report both values. Why is the result for a
# class with very few fields uncertain?

# %%
# YOUR CODE: print a per-class report for each model.

# %% [markdown]
# **Your answer:** Replace this text with your findings.

# %% [markdown]
# ## Your turn 2: Investigate disagreements
#
# Use `comparison` to select the fields where the two predicted labels differ.
# Count those fields. For that subset, count how many times the Transformer is
# correct, how many times the LSTM is correct, and how many times both are
# wrong. Hint: compare `comparison["Transformer"]` and
# `comparison["LSTM"]` with `comparison["reference"]`; Boolean values can be
# summed. Display a few rows of the subset.
#
# What do these counts tell you that the overall accuracy does not?

# %%
# YOUR CODE: select disagreements and count which model is correct.

# %% [markdown]
# **Your answer:** Replace this text with your findings.

# %% [markdown]
# ## Your turn 3: Test a different sample
#
# Record both models' accuracy and macro F1 and the class counts for seed 42.
# Change `seed` in the sampling cell to 7, then rerun every cell from that
# sampling cell through this section, including the model and your analysis
# cells. Record the new scores and class counts separately, labeled seed 7.
# Did the model ranking change? Explain why comparing these
# results is useful, but does not establish performance in a new region or
# year. The samples can overlap, and changing the seed also changes which
# observations are selected for each field.
#
# **Your answer:** Replace this text with a table of both seeds and your conclusion.
#
# Stop here if time is short. The following PASTIS section is optional.

# %% [markdown]
# ## Optional: inspect a PASTIS image and reference map
#
# This downloads one 14 MB Sentinel-2 time series and its pixel-level labels
# from [IGN's PASTIS-HD distribution](https://huggingface.co/datasets/IGNF/PASTIS-HD).
# Patch 10003 belongs to the benchmark's fifth fold. Unlike a BreizhCrops
# field-average input, this time series retains spatial detail. This is a
# visualization of the reference labels, **not** a model prediction. If the
# download fails, skip this optional section.

# %%
from io import BytesIO
from urllib.request import urlopen

pastis_base = "https://huggingface.co/datasets/IGNF/PASTIS-HD/resolve/094ef818db3e826ac5ed611cd2ca11106fac7ed3"
with urlopen(f"{pastis_base}/DATA_S2/S2_10003.npy") as response:
    pastis_images = np.load(BytesIO(response.read()))
with urlopen(f"{pastis_base}/ANNOTATIONS/TARGET_10003.npy") as response:
    pastis_labels = np.load(BytesIO(response.read()))[0]

print("PASTIS input shape: observations × bands × height × width =", pastis_images.shape)
rgb = np.moveaxis(pastis_images[len(pastis_images) // 2, [2, 1, 0]], 0, -1)
rgb = np.clip(rgb / 3000, 0, 1)
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(rgb)
axes[0].set_title("Sentinel-2, one observation")
label_image = axes[1].imshow(pastis_labels, cmap="tab20", vmin=-0.5, vmax=19.5)
axes[1].set_title("Reference crop classes")
for ax in axes:
    ax.axis("off")
fig.colorbar(label_image, ax=axes[1], ticks=np.unique(pastis_labels), label="Class ID")
plt.show()
print("Pixel counts by class ID:", dict(zip(*np.unique(pastis_labels, return_counts=True))))

# %% [markdown]
# Class 0 is background and 19 marks void pixels. The
# [PASTIS documentation](https://github.com/VSainteuf/pastis-benchmark)
# lists the crop-class names. What information is visible in this image and
# label map that a field-average time series discards? How would you score
# a predicted map? The lab links pretrained PASTIS models for further work;
# this visualization does not run one.
