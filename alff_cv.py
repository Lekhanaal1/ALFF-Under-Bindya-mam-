"""Cross-validated evaluation of ALFF-based classifiers.

Every preprocessing step (removing constant voxels, standardizing and
selecting features) is fitted inside each training fold, so nothing from the
test fold leaks into training. Results are reported as the mean and standard
deviation over repeated stratified folds, next to a majority-class baseline,
with an optional permutation test for the best model.

Usage:
    python alff_cv.py --mat Alff_features_WCL.mat
    python alff_cv.py --mat Alff_features_WCL.mat --groups subject_ids.csv --permutations 200

The .mat file must hold a "Features" matrix whose last column is the label
(1 or 2) and whose other columns are ALFF voxel values. If a subject can
contribute more than one row, pass --groups (one subject ID per row, in the
same order) so that rows from the same subject never fall into both a
training fold and a test fold.
"""

import argparse
import json

import numpy as np
from scipy.io import loadmat
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedGroupKFold,
                                     cross_validate, permutation_test_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def load_features(path):
    features = loadmat(path)["Features"].astype(np.float32)
    X, labels = features[:, :-1], features[:, -1]
    if set(np.unique(labels)) != {1.0, 2.0}:
        raise ValueError(f"Expected labels 1 and 2 in the last column, got {np.unique(labels)}")
    return X, (labels - 1).astype(int)


def load_groups(path, n_rows):
    groups = np.loadtxt(path, dtype=str, delimiter=",").ravel()
    if len(groups) != n_rows:
        raise ValueError(f"{path} has {len(groups)} IDs but the feature matrix has {n_rows} rows")
    return groups


def make_models(k, seed):
    def pipe(clf):
        return Pipeline([
            ("drop_constant", VarianceThreshold(0.0)),
            ("scale", StandardScaler()),
            ("select", SelectKBest(f_classif, k=k)),
            ("clf", clf),
        ])
    return {
        "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression (L2)": pipe(LogisticRegression(C=0.01, max_iter=2000)),
        "SVM (RBF)": pipe(SVC(kernel="rbf", C=1.0, gamma="scale")),
        "Random forest": pipe(RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)),
    }


def make_cv(groups, folds, repeats, seed):
    if groups is not None:
        # Group-aware folds cannot be repeated with different shuffles in one object,
        # so run one shuffled StratifiedGroupKFold.
        return StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    return RepeatedStratifiedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat", required=True, help="path to Alff_features_WCL.mat")
    ap.add_argument("--groups", help="CSV/text file with one subject ID per row (optional)")
    ap.add_argument("--k", type=int, default=500, help="number of voxels kept by SelectKBest")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--permutations", type=int, default=0,
                    help="label permutations for the best model's significance test (e.g. 200); 0 skips it")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="cv_results.json")
    args = ap.parse_args()

    X, y = load_features(args.mat)
    groups = load_groups(args.groups, len(y)) if args.groups else None
    counts = np.bincount(y)
    print(f"{X.shape[0]} rows x {X.shape[1]} features; class counts {counts.tolist()}; "
          f"majority-class accuracy {counts.max() / counts.sum():.3f}")

    cv = make_cv(groups, args.folds, args.repeats, args.seed)
    scoring = {"roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy"}
    results = {}
    for name, model in make_models(args.k, args.seed).items():
        scores = cross_validate(model, X, y, groups=groups, cv=cv, scoring=scoring, n_jobs=1)
        results[name] = {m: {"mean": float(np.mean(scores[f"test_{m}"])), "std": float(np.std(scores[f"test_{m}"]))}
                         for m in scoring}
        r = results[name]
        print(f"{name:28s} ROC-AUC {r['roc_auc']['mean']:.3f} ± {r['roc_auc']['std']:.3f}   "
              f"balanced acc {r['balanced_accuracy']['mean']:.3f} ± {r['balanced_accuracy']['std']:.3f}   "
              f"acc {r['accuracy']['mean']:.3f}")

    if args.permutations > 0:
        candidates = {n: r for n, r in results.items() if n != "Majority-class baseline"}
        best = max(candidates, key=lambda n: candidates[n]["roc_auc"]["mean"])
        perm_cv = (StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed) if groups is not None
                   else RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=1, random_state=args.seed))
        score, _, p = permutation_test_score(make_models(args.k, args.seed)[best], X, y, groups=groups, cv=perm_cv,
                                             scoring="roc_auc", n_permutations=args.permutations,
                                             random_state=args.seed, n_jobs=1)
        results["permutation_test"] = {"model": best, "roc_auc": float(score), "p_value": float(p),
                                       "n_permutations": args.permutations}
        print(f"Permutation test ({best}): ROC-AUC {score:.3f}, p = {p:.4f} ({args.permutations} permutations)")

    results["settings"] = vars(args)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
