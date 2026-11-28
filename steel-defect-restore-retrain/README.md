# Restore, Retrain, or Neither?

Does cleaning up a degraded image before classification actually help? This repository holds the code, results and figures of a study on **steel surface defect images (NEU-CLS)** classified by a **ResNet-18**. Eight kinds of damage (noise, uneven lighting, hard shadow, under-exposure and two combinations) are compared with eight kinds of restoration, including an **LMS/NLMS adaptive filter** learned against clean images. Every method is judged **two ways**: pixel by pixel against the clean image (MSE, PSNR, SSIM) and by classification accuracy.

![Pipeline](figures/diagram_pipeline_and_judges.png)

## Main findings

| Question | Finding |
|---|---|
| How much does damage hurt a clean-trained model? | Accuracy falls from 100.0% to between 89.4% and 41.6%. Shadow plus mild noise gives 44.6%, far worse than either part alone. |
| Does restoring the image at test time help? | Out of 32 (method, damage) pairs it significantly helped in 6, significantly hurt in 23 and made no significant difference in 3. |
| Does restoration harm images that were fine? | Yes. Applied to clean images, 27 of 32 tuned methods cost the model more than 11 percentage points (worst case 56.1). |
| Does a pixel-fidelity gain predict an accuracy gain? | Across damage families yes (Spearman 0.53), but not within a family, so PSNR/SSIM cannot choose the best filter. |
| Is retraining on damaged images better? | Yes. 99.0% to 99.9% in every condition, 4.3 to 55.0 points above the best restoration. |
| What does the LMS filter cost? | 0.18 to 0.29 ms per image, about 160 to 260 times faster than non-local means, but with no reliable accuracy gain. |

![Protocols](figures/diagram_protocols_P1_P2_P3.png)

| Accuracy per condition | Pixel fidelity vs accuracy |
|---|---|
| ![P2](figures/fig_P2_accuracy.png) | ![Fidelity](figures/fig_fidelity_vs_accuracy.png) |

![Retraining versus restoration](figures/chart_retraining_vs_restoration.png)

## Repository layout

```
notebooks/   the seven Jupyter notebooks (Kaggle-style paths, see below)
scripts/     export_results_cell.py: standalone copy of the export cell of Notebook 05
results/     result tables (CSV), restoration_params.json, lms_kernels.npz, results_report.txt,
             cls_predictions.zip (per-image predictions of all 105 trained models)
figures/     result figures and explanatory diagrams (PNG)
```

## Run order

The notebooks were written and run on **Kaggle**. Each notebook starts with a table that lists what it needs and produces. Run them in the **same Kaggle session** or keep the files in `/kaggle/working/` between sessions.

| Step | Notebook | Role | Hardware |
|---|---|---|---|
| 1 | `01_data_foundation` | Builds the image index and the 5 stratified folds (removes one duplicate image) | CPU |
| 2 | `04_restoration_pixel_metrics` | Generates the 8 final conditions, tunes and applies all restoration methods, computes MSE/PSNR/SSIM and latency | CPU, about 15 to 25 min |
| 3 | `04b_restore_clean_images` | Applies every tuned method to the **clean** images (the harm check) | CPU, about 5 to 10 min |
| 4 | `05_classification_experiments` | Trains the models (P1, P2, P3), runs the statistics, writes tables, figures and a results zip | GPU, Internet on |
| optional | `02`, `03`, `03b` | Pilot used to choose the severity levels | 03 and 03b need a GPU |

Notebook 05 is **resumable**: every model is saved as soon as it finishes and finished models are skipped on re-run.
It ships with `QUICK = True` (fold 0 only) for a fast first check. **The paper's numbers use `QUICK = False`** (5 folds, 5 clean seeds, 2 retraining seeds, 105 models in total).

### Re-running only the analysis (no GPU)

Cells 6 and 7 of Notebook 05 read only saved files. Run Notebook 01, copy `results/pixel_metrics.csv` and `results/pixel_metrics_per_image.csv` to `/kaggle/working/`, and unzip `results/cls_predictions.zip` there so that `/kaggle/working/cls/` exists. Then run Cells 6 and 7.

## Data

The NEU-CLS images are **not included**. NEU-CLS has 1,800 grayscale 200 x 200 images, 300 for each of six defect types (crazing, inclusion, patches, pitted surface, rolled-in scale, scratches). The notebooks read it from the Kaggle dataset `chinmoydeb785/neu-cls`; the path is the `ROOT` variable in Cell 1 of Notebook 01. Please check the dataset's own terms of use and cite the original authors (Song and Yan, 2013).

## Reproducibility notes

* Fixed seed 42 for the data split and the degradations. Degradations use common random numbers, so conditions differ only in their parameters.
* Training uses deterministic cuDNN settings, but exact GPU results can still differ slightly between hardware and library versions. Expect small differences in the last digits.
* Restoration parameters are tuned **once**, on 150 training images of fold 0, by minimising the aligned MSE to the clean image (no labels, no classifier), then reused for all folds.
* Latency is measured on one CPU thread and depends on the machine.
* The last cell of Notebook 05 prints the exact package and GPU versions of your session.

## Limitations

One dataset and one network, synthetic degradations, restoration parameters tuned once on fold 0 for pixel fidelity, only classical restoration methods (no learned denoisers such as DnCNN), and bootstrap intervals that cover image sampling but not training randomness. The retraining result assumes the damage is known and stable.

## Authors

Emmanuel Otieno and Muhammed Ali PALA (supervisor), Sakarya University of Applied Sciences, Sakarya, Türkiye.

The accompanying paper is in preparation; a link will be added here.

## License

The code is released under the MIT License (see `LICENSE`). The NEU-CLS dataset has its own terms and is not covered by this licence.

## Reference

K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, vol. 285, pp. 858-864, 2013.
