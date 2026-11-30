# Rare-image sampling for five-class segmentation

## What the notebook investigates

`Dawood-rare-image-sampling.ipynb` trains a five-class semantic segmentation model (background, person, car, chair, clock) and asks one question: does drawing the training images that contain a rare class more often improve clock segmentation, and what does it cost the common classes?

I compare three sampling arms. The first draws every training image with the same probability. In the other two, an image gets a weight that grows with the rarity of the rarest target class it contains, and that weight is capped at 3 in one arm and at 6 in the other. The cap is the only setting that differs between arms. All arms share the split, the network (MobileNetV2 encoder from torchvision with a U-Net style decoder), the three seeds, the number of updates, the crop recipe and the evaluation. The loss is plain cross-entropy without class weights, so the sampler is the only thing that changes how often a class is seen.

The split is 70/15/15 by image with a duplicate screen first. Model choice uses validation only, the test split is scored after the choice is saved, and the generated images are opened last.

## Where the data goes

The notebook needs `RMDS_segmentation_dataset_semA_2026.zip`, which holds an `images` folder and `annotations.json`. Put the zip, or the extracted folder, next to the notebook. On Colab that means the `/content` folder. If the notebook finds neither, it opens an upload dialog on Colab, and anywhere else it stops with a message that says what is missing.

The ten generated test images are in the `gemini` folder together with `prompts.txt`. `Gemini-images.zip` holds the same files in one archive, which is easier to upload to Colab. The notebook accepts either the folder or the zip and asks for the zip if it finds neither.

## Running it on Colab

1. Open the notebook in Google Colab and choose a T4 GPU under Runtime, Change runtime type.
2. Upload the dataset zip and `Gemini-images.zip` to the Files panel, or wait for the two upload dialogs.
3. Choose Runtime, Run all. The cells are meant to run once, from top to bottom, in the order they appear.
4. When the last cell finishes, the browser downloads `rare_image_sampling_evidence.zip`. Keep that file, because Colab deletes the working folder when the runtime is recycled.

The expected runtime is printed by the timing cell before training starts. That cell trains for a few updates, scores a few validation images and projects the total for all nine runs. If the projection is above the budget in the configuration, lower `epochs` in the configuration cell, which shortens every arm equally. In the saved run on a Tesla T4 the timing cell projected 79.8 minutes in total, and the nine runs printed 7.6 to 7.8 minutes each, 69.3 minutes together.

`START_CLEAN` at the top of the first code cell is `True` by default. The `evidence` folder is then emptied before anything else happens, so every file in it comes from the current run. If Colab disconnects in the middle of training, set it to `False` and run all cells again. Runs that finished are reused only when the configuration hash saved with them equals the current one, and their saved log is printed again in full. Everything else is recomputed.

## Order of the notebook

| Part | What it does |
|---|---|
| Set-up | Imports, the configuration dictionary, output folders, device and package versions |
| Data and labels | Reads the annotations into pandas tables, audits the categories and paints the label maps |
| Duplicate screen and split | Difference-hash screen, 70/15/15 split with the clock images placed first, manifests and the per-split class table |
| Training split | Class rarity, object size at network input, co-occurrence, and the images with the smallest and largest clock |
| Sampler | Image weights for the three arms and what they imply before training |
| Model, crops, evaluation, timing | Network definition, crop stream, scoring functions and the timing pilot |
| Training and selection | Nine runs with a per-epoch log, curves, and the validation-only choice of arm and checkpoint |
| Test results | Per-class scores, seed mean and standard deviation, paired bootstrap, delivered exposure against clock IoU, confusion matrices |
| Numbers for the discussion | Effect against seed spread and interval, breakdown of clock predictions, images that gained and lost most |
| Outside reference | `lraspp_mobilenet_v3_large` from torchvision scored on the same test images without training |
| Inference and generated images | `segment_image` and its output for the ten generated images |
| Packaging | File listing, zip and download |

## What the run writes

Everything is written under `evidence` in the working folder.

| File or folder | Content |
|---|---|
| `config.json` | The configuration dictionary and its hash |
| `environment.json` | Python and package versions, device and GPU name |
| `manifests/duplicate_screen.json` | Hash size, threshold, any pairs found and the closest pair |
| `manifests/split_image_ids.json` | Image IDs of the training, validation and test splits and the split seed |
| `manifests/sampler_weights.csv` | The weight of every training image in each arm |
| `tables/category_audit.csv` | Every category in the annotation file with its counts and the label it was given |
| `tables/split_class_table.csv` | Images and pixel share per class in each split, and the clock pixel concentration |
| `tables/train_class_rarity.csv`, `train_object_size.csv`, `train_cooccurrence_percent.csv` | The tables behind the training-split figures |
| `tables/sampler_plan.csv` | Expected exposure, empty-batch chance and effective sample size per arm |
| `tables/timing_pilot.json` | Measured seconds per update and per evaluated image, and the projected total |
| `tables/training_curves.csv`, `validation_by_run.csv` | Per-epoch log in table form and the validation scores at each run's best epoch |
| `selection.json`, `selected_model.pt` | The selection rule, the chosen arm and seed, and the weights of that checkpoint |
| `runs/uniform_seed61/history.json` and the same file in the other eight run folders | Per-epoch loss, learning rate, clock images drawn, label pixel shares shown and validation IoU |
| `val_confusions.npy`, `test_confusions.npy` in each run folder | One 5x5 confusion matrix per image at original size, rows are the truth |
| `tables/test_per_class_by_run.csv`, `test_by_run.csv`, `test_seed_mean_sd.csv` | Test IoU, Dice, precision and recall per run, and the seed summary |
| `tables/test_paired_bootstrap.csv` | Difference of each capped arm to uniform sampling with its 95% interval |
| `tables/exposure_vs_clock_iou.csv`, `exposure_vs_clock_iou_by_run.csv` | Clock images the sampler delivered next to validation and test clock IoU |
| `tables/test_confusion_counts_by_arm.csv` | Summed test confusion counts per arm |
| `tables/hypothesis_facts.csv`, `test_clock_decomposition.csv`, `test_per_image_change.csv` | The numbers printed in the discussion cells |
| `tables/comparator.csv` | The pretrained reference next to my models |
| `tables/gemini_predicted_shares.csv` | Predicted class share of each generated image |
| `gemini/` | A label PNG and an overlay with legend for every generated image |
| `figures/` | Every figure shown in the notebook as a PNG |

`rare_image_sampling_evidence.zip` in the working folder is the same folder without the nine per-run checkpoints.

## Inference on a new image

After the notebook has run, add a cell with the two lines below and replace the file name with the image to segment.

```python
model = restore(OUT / "selected_model.pt")
labels = segment_image("my_photo.jpg", model, "predictions")
```

`labels` is an array with the height and width of the original file and the values 0 to 4 for background, person, car, chair and clock. The same map is saved as `predictions/my_photo_labels.png`, and `predictions/my_photo_overlay.png` shows it over the picture with a class legend.

## Requirements

`requirements.txt` lists the packages the notebook imports, with lower bounds. Colab already has all of them except `pycocotools`, which the first code cell installs when it is missing.
