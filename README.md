# ALFF-based classification of resting-state fMRI

Undergraduate project supervised by Prof. Bindiya A R. It classifies two groups (labels 1 and 2) from pre-extracted Amplitude of Low-Frequency Fluctuation (ALFF) features, using classical classifiers and a small dense network.

## Data

`Alff_features_WCL.mat` holds a `Features` matrix of 2,380 rows × 47,637 columns: 47,636 ALFF voxel values plus the label in the last column. The data is **not** in this repository, because it may be identifiable clinical data (see `.gitignore`). Only the analysis code is shared.

## Contents

| File | What it does |
|---|---|
| `ALFF(Bindhya_mam_project).ipynb` | The original Colab exploration: a single 80/20 split, a dense network, Naive Bayes variants, SVM, random forest and MLP |
| `alff_cv.py` | A stricter evaluation: repeated stratified cross-validation with all preprocessing fitted inside each training fold, a majority-class baseline, optional subject grouping and an optional permutation test |

## Results so far

From the notebook's single stratified split (476 test rows: 255 vs 221), where always predicting the larger class scores 53.6%:

| Model | Test accuracy |
|---|---|
| MLP | 0.595 |
| SVM (RBF, 500 selected voxels) | 0.569 |
| Random forest | 0.561 |
| MultinomialNB | 0.538 (predicts almost only one class) |
| BernoulliNB | 0.527 |
| GaussianNB | 0.523 |

These are only slightly above chance. With far more features than samples, a single split is not enough to claim the features carry a usable signal. The dense network reached 98–100% training accuracy while validation stayed around 55–59%, which is overfitting.

## Run the cross-validated evaluation

```bash
pip install -r requirements.txt
python alff_cv.py --mat path/to/Alff_features_WCL.mat
python alff_cv.py --mat path/to/Alff_features_WCL.mat --groups subject_ids.csv --permutations 200
```

The script prints ROC-AUC, balanced accuracy and accuracy (mean ± SD across folds) for a majority-class baseline, L2 logistic regression, an RBF SVM and a random forest, and saves them to `cv_results.json`. Pass `--groups` if any subject contributes more than one row, so that the same subject never appears in both a training and a test fold. The script was checked on synthetic data: it recovers a planted signal and stays at chance on pure noise, so no test information leaks into training.

## Fixes in this version

1. **Double scaling:** the notebook's final comparison cell re-applied the fitted scaler to a test set that was already standardized, so its table disagreed with the training cell and was not valid. Fixed; re-run the cell to regenerate it.
2. **Unused PCA** removed. A 200-component PCA was fitted and saved but never used by any model.
3. **Random-input "prediction" demo** removed. It predicted on `np.random.rand` values, which are not a meaningful ALFF sample.
4. **Colab Drive mount** moved to the top of the notebook, where it has to run first.
5. Misleading comments corrected (the random forest was trained on standardized features, not unscaled ones).
6. Added `alff_cv.py` and this README.

## Known limitations

- The dense network uses an unstratified split while the other models use a stratified one, so their numbers aren't directly comparable.
- The meaning of labels 1 and 2, and whether each row is a separate subject, should be confirmed from the original dataset documentation.
- Next steps: atlas/ROI-level features instead of raw voxels, and nested cross-validation for hyperparameter tuning.
