"""New implementation of documented PCE-MixNet protocol, not historical source."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import random
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import train_test_split, StratifiedKFold, ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
            "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_MISSING = [1, 2, 3, 4, 5]
BASE = ["Random Forest", "XGBoost", "LightGBM", "KNN", "MLP"]
ENSEMBLE = "PCE-MixNet"
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"]


def save_json(file, data):
    Path(file).write_text(json.dumps(data, indent=2, default=lambda x: x.item()
                                    if hasattr(x, "item") else str(x)), encoding="utf-8")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_raw(csv):
    df = pd.read_csv(csv)
    required = FEATURES + ["Outcome"]
    if set(df.columns) != set(required):
        raise ValueError("Use the original 8-column Pima predictors plus Outcome; "
                         "do not use an augmented or polynomial CSV.")
    df = df[required].apply(pd.to_numeric, errors="raise")
    if len(df) != 768 or df.Outcome.isna().any() or set(df.Outcome.unique()) != {0, 1}:
        raise ValueError("Expected the original 768 labeled Pima records.")
    if df.Outcome.value_counts().to_dict() != {0: 500, 1: 268}:
        raise ValueError("Expected original class counts 500 negative / 268 positive.")
    if np.isinf(df[FEATURES].to_numpy()).any():
        raise ValueError("Infinite predictor values are not supported.")
    return df[FEATURES].to_numpy(dtype=float), df.Outcome.to_numpy(dtype=int)


def original_split(y, cfg):
    idx = np.arange(len(y))
    rem, te = train_test_split(idx, test_size=cfg["test_fraction"],
                               stratify=y, random_state=cfg["seed"])
    tr, va = train_test_split(rem, test_size=cfg["validation_fraction_of_remainder"],
                              stratify=y[rem], random_state=cfg["seed"])
    assert len(set(tr) | set(va) | set(te)) == len(y)
    assert not (set(tr) & set(va) or set(tr) & set(te) or set(va) & set(te))
    return tr, va, te


def mark_missing(X):
    X = np.asarray(X, dtype=float).copy()
    if X.ndim != 2 or X.shape[1] != 8:
        raise ValueError("Expected original eight predictors in FEATURES order.")
    for col in ZERO_MISSING:
        X[X[:, col] == 0, col] = np.nan
    return X


class Preprocessor:
    """Every learned parameter is fitted from original training rows only."""
    def __init__(self, cfg):
        self.cfg = cfg

    def fit(self, X):
        X = mark_missing(X)
        if np.isnan(X).all(axis=0).any():
            raise ValueError("A training feature has no observed values.")
        self.imputer = SimpleImputer(strategy="median").fit(X)
        imputed = self.imputer.transform(X)
        self.lo, self.hi = np.percentile(imputed, self.cfg["cap_percentiles"], axis=0)
        capped = np.clip(imputed, self.lo, self.hi)
        self.poly = PolynomialFeatures(self.cfg["polynomial_degree"], include_bias=False).fit(capped)
        self.scaler = StandardScaler().fit(self.poly.transform(capped))
        return self

    def transform(self, X):
        capped = np.clip(self.imputer.transform(mark_missing(X)), self.lo, self.hi)
        return self.scaler.transform(self.poly.transform(capped)).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)

    def clinical_imputed(self, X):
        return self.imputer.transform(mark_missing(X))


def mixup(X, y, target_size, alpha, rng):
    """Reconstructed label policy (not recovered): threshold interpolated target at .5."""
    n = len(X)
    count = max(0, target_size - n)
    i = rng.integers(0, n, count)
    j = rng.integers(0, n, count)
    lam = rng.beta(alpha, alpha, size=count)
    xm = lam[:, None] * X[i] + (1 - lam[:, None]) * X[j]
    soft = lam * y[i] + (1 - lam) * y[j]
    hard = (soft >= .5).astype(int)
    out_x = np.concatenate([X, xm.astype(np.float32)])
    out_y = np.concatenate([y, hard])
    lineage = pd.DataFrame({"augmented_index": np.arange(n, n + count),
                            "parent_a_adasyn_pool_index": i,
                            "parent_b_adasyn_pool_index": j,
                            "lambda": lam, "soft_target": soft, "hard_target": hard})
    return out_x, out_y, lineage


def augment(X, y, cfg, seed, adasyn=True, use_mixup=True):
    n_original = len(X)
    if adasyn:
        from imblearn.over_sampling import ADASYN
        sampler = ADASYN(random_state=seed, n_neighbors=cfg["adasyn_neighbors"])
        # Fail loudly if ADASYN cannot construct samples; no hidden fallback.
        X, y = sampler.fit_resample(X, y)
        X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=int)
    n_pool = len(X)
    if use_mixup:
        X, y, lineage = mixup(X, y, cfg["augmented_training_target"],
                              cfg["mixup_alpha"], np.random.default_rng(seed))
    else:
        lineage = pd.DataFrame(columns=["augmented_index", "parent_a_adasyn_pool_index",
                                       "parent_b_adasyn_pool_index", "lambda",
                                       "soft_target", "hard_target"])
    return X, y, lineage, {"original_train": n_original, "adasyn_pool": n_pool,
                           "adasyn_generated": n_pool - n_original,
                           "mixup_generated": len(X) - n_pool, "total_train": len(X),
                           "class_counts": {str(k): int(v) for k, v in
                                            zip(*np.unique(y, return_counts=True))}}


def train_encoder(X, cfg, seed):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import TensorDataset, DataLoader
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = nn.Sequential(nn.Linear(X.shape[1], cfg["encoder_hidden"]), nn.ReLU(),
                        nn.Linear(cfg["encoder_hidden"], cfg["embedding_dim"]))
    loader = DataLoader(TensorDataset(torch.as_tensor(X, dtype=torch.float32)),
                        batch_size=cfg["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(net.parameters(), lr=cfg["learning_rate"])
    history = []
    net.train()
    for epoch in range(cfg["encoder_epochs"]):
        total = 0.; seen = 0
        for (x,) in loader:
            if len(x) < 2: continue
            z1 = F.normalize(net(x), dim=1)
            z2 = F.normalize(net(x + cfg["noise_std"] * torch.randn_like(x)), dim=1)
            loss = F.cross_entropy(z1 @ z2.T / cfg["temperature"],
                                   torch.arange(len(x)))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(x); seen += len(x)
        if not seen: raise ValueError("No valid contrastive batch.")
        history.append(total / seen)
    net.eval()
    for p in net.parameters(): p.requires_grad_(False)
    return net, history


@dataclass(frozen=True)
class Variant:
    adasyn: bool = True
    mixup: bool = True
    encoder: bool = True
    pca: bool = True


class Representation:
    def __init__(self, cfg, seed, variant=Variant()):
        self.cfg, self.seed, self.variant = cfg, seed, variant

    def fit(self, X, y):
        self.pre = Preprocessor(self.cfg)
        scaled = self.pre.fit_transform(X)
        aug, self.y, self.mix_lineage, self.augmentation_counts = augment(
            scaled, y, self.cfg, self.seed, self.variant.adasyn, self.variant.mixup)
        self.net, self.history = (train_encoder(aug, self.cfg, self.seed)
                                  if self.variant.encoder else (None, []))
        self.z = self.embed(aug)
        self.pca = PCA(n_components=self.cfg["pca_variance"], svd_solver="full").fit(self.z) \
            if self.variant.pca else None
        return self

    def embed(self, X):
        if self.net is None: return X
        import torch
        with torch.no_grad():
            return self.net(torch.as_tensor(X, dtype=torch.float32)).cpu().numpy()

    def transform(self, X):
        return self.embed(self.pre.transform(X))

    def for_model(self, name, z):
        return self.pca.transform(z) if self.pca is not None and name in ("KNN", "MLP") else z


def make_model(name, parameters, cfg, seed):
    if name == "Random Forest":
        # Equivalent to balanced sample weighting in the standalone recovered RF.
        return RandomForestClassifier(class_weight="balanced", random_state=seed,
                                      n_jobs=1, **parameters)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(eval_metric="logloss", scale_pos_weight=cfg["scale_pos_weight"],
                             random_state=seed, n_jobs=1, **parameters)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(scale_pos_weight=cfg["scale_pos_weight"], random_state=seed,
                              n_jobs=1, verbosity=-1, deterministic=True,
                              force_col_wise=True, **parameters)
    if name == "KNN":
        return KNeighborsClassifier(n_jobs=1, **parameters)
    if name == "MLP":
        return MLPClassifier(random_state=seed, activation="relu", **parameters)
    raise ValueError(name)


def positive_probability(model, X):
    col = list(model.classes_).index(1)
    return model.predict_proba(X)[:, col]


def fit_model(name, params, cfg, seed, rep):
    return make_model(name, params, cfg, seed).fit(rep.for_model(name, rep.z), rep.y)


def score(y, p, threshold=.5):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, p),
                average_precision=average_precision_score(y, p),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), n=len(y))


def tune(X, y, row_ids, cfg, seed, variant=Variant()):
    """Grid search equivalent: one independently fitted representation per fold;
    all candidates share only that fold's training-derived features."""
    grids = {n: list(ParameterGrid(cfg["grids"][n])) for n in BASE}
    splitter = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=seed)
    rows, splits, aug = [], [], []
    for fold, (a, b) in enumerate(splitter.split(X, y), 1):
        assert not np.intersect1d(row_ids[a], row_ids[b]).size
        print(f"  tuning fold {fold}/{cfg['cv_folds']}", flush=True)
        rep = Representation(cfg, seed + fold, variant).fit(X[a], y[a])
        aug.append({"fold": fold, "fit_seed": seed + fold, **rep.augmentation_counts})
        splits.extend({"fold": fold, "row_id": int(i), "role": role}
                      for role, ids in [("fit", row_ids[a]), ("assessment", row_ids[b])]
                      for i in ids)
        zb = rep.transform(X[b])
        for name, candidates in grids.items():
            for candidate, params in enumerate(candidates):
                m = fit_model(name, params, cfg, seed+fold, rep)
                p = positive_probability(m, rep.for_model(name, zb))
                rows.append({"model": name, "candidate": candidate, "fold": fold,
                             "parameters": json.dumps(params), **score(y[b], p, cfg["threshold"])})
    table = pd.DataFrame(rows)
    selected = {}
    for name, candidates in grids.items():
        means = table[table.model == name].groupby("candidate")[cfg["selection_metric"]].mean()
        best = int(means.idxmax())  # stable first candidate wins exact ties
        selected[name] = candidates[best]
    return selected, table, pd.DataFrame(splits), aug


def write_tuning(directory, result):
    directory.mkdir(parents=True, exist_ok=True)
    selected, table, splits, aug = result
    table.to_csv(directory/"candidate_fold_scores.csv", index=False)
    splits.to_csv(directory/"tuning_partitions.csv", index=False)
    save_json(directory/"selected_parameters.json", selected)
    save_json(directory/"augmentation_counts.json", aug)


class FittedEnsemble:
    def fit(self, X, y, params, cfg, seed, variant=Variant()):
        self.cfg = cfg
        self.rep = Representation(cfg, seed, variant).fit(X, y)
        self.models = {n: fit_model(n, params[n], cfg, seed, self.rep) for n in BASE}
        return self

    def predict_all(self, X):
        z = self.rep.transform(X)
        out = {n: positive_probability(m, self.rep.for_model(n, z))
               for n, m in self.models.items()}
        out[ENSEMBLE] = np.stack(list(out.values())).mean(axis=0)
        return out

    def predict_proba(self, X):
        p = self.predict_all(X)[ENSEMBLE]
        return np.column_stack([1-p, p])


def prediction_records(y, ids, predictions, threshold, **extra):
    return pd.DataFrame([{"row_id": int(i), "y_true": int(t), "model": n,
                          "probability": float(p), "y_pred": int(p >= threshold), **extra}
                         for n, ps in predictions.items() for i, t, p in zip(ids, y, ps)])


def metric_records(y, predictions, threshold, **extra):
    return pd.DataFrame([{"model": n, **score(y, ps, threshold), **extra}
                         for n, ps in predictions.items()])


def nested_cv(X, y, ids, cfg, output, variant=Variant()):
    """Outer folds assess fresh models tuned only on the corresponding inner training folds."""
    outer = StratifiedKFold(cfg["cv_folds"], shuffle=True, random_state=cfg["seed"])
    scores, predictions, split_rows = [], [], []
    for k, (a,b) in enumerate(outer.split(X,y), 1):
        print(f"Outer fold {k}/{cfg['cv_folds']}", flush=True)
        seed = cfg["seed"] + 100*k
        inner = tune(X[a], y[a], ids[a], cfg, seed, variant)
        write_tuning(output/f"outer_{k:02d}_tuning", inner)
        model = FittedEnsemble().fit(X[a], y[a], inner[0], cfg, seed, variant)
        ps = model.predict_all(X[b])
        scores.append(metric_records(y[b], ps, cfg["threshold"], fold=k))
        predictions.append(prediction_records(y[b], ids[b], ps, cfg["threshold"], fold=k))
        split_rows.extend({"fold": k, "row_id": int(i), "role": role}
                          for role, arr in [("fit", ids[a]), ("assessment", ids[b])] for i in arr)
        del model
    output.mkdir(parents=True, exist_ok=True)
    folds = pd.concat(scores, ignore_index=True)
    folds.to_csv(output/"outer_fold_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(output/"outer_predictions.csv", index=False)
    pd.DataFrame(split_rows).to_csv(output/"outer_partitions.csv", index=False)
    folds.groupby("model")[METRICS].agg(["mean","std"]).to_csv(output/"outer_summary.csv")
    paired_statistics(folds).to_csv(output/"exploratory_paired_statistics.csv", index=False)
    return folds


def paired_statistics(folds):
    rows = []
    for metric in METRICS:
        wide = folds.pivot(index="fold", columns="model", values=metric)
        for n in BASE:
            d = (wide[ENSEMBLE] - wide[n]).to_numpy()
            if not np.isfinite(d).all() or len(d) < 2: raise ValueError("Incomplete matched folds")
            mean, sd = d.mean(), d.std(ddof=1)
            if sd > 0:
                se = sd / np.sqrt(len(d))
                t = mean / se
                raw = float(2*stats.t.sf(abs(t), df=len(d)-1))
                margin = stats.t.ppf(.975, len(d)-1)*se
                low, high, dz = mean-margin, mean+margin, mean/sd
            else:
                # Do not fabricate a finite test or CI for zero dispersion.
                t = raw = low = high = dz = np.nan
            rows.append(dict(metric=metric, baseline=n, n_pairs=len(d),
                             mean_difference=mean, sd_difference=sd, t=t, df=len(d)-1,
                             raw_p=raw, bonferroni_p=min(1., raw*len(BASE)) if np.isfinite(raw) else np.nan,
                             ci95_lower=low, ci95_upper=high, paired_dz=dz,
                             correction_family="five baselines per metric",
                             interpretation="exploratory; CV folds have dependent training sets"))
    return pd.DataFrame(rows)


def plot_evaluation(y, predictions, output, threshold):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
    for curve, filename, title in [
        (RocCurveDisplay, "test_roc.png", "Held-out ROC curves"),
        (PrecisionRecallDisplay, "test_precision_recall.png", "Held-out precision–recall curves")]:
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, p in predictions.items():
            curve.from_predictions(y, p, name=name, ax=ax)
        ax.set_title(title); fig.tight_layout(); fig.savefig(output/filename, dpi=300)
        plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (name, p) in zip(axes.ravel(), predictions.items()):
        ConfusionMatrixDisplay.from_predictions(y, (p>=threshold).astype(int),
                                              labels=[0,1], cmap="Blues", ax=ax,
                                              colorbar=False)
        ax.set_title(name)
    fig.tight_layout(); fig.savefig(output/"test_confusion_matrices.png", dpi=300)
    plt.close(fig)


def representation_artifacts(model, X_train, X_test, y_test, output):
    import joblib
    import torch
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    rep = model.rep
    pd.DataFrame({"feature": FEATURES, "median": rep.pre.imputer.statistics_,
                  "cap_lower": rep.pre.lo, "cap_upper": rep.pre.hi}).to_csv(
                      output/"preprocessing_parameters.csv", index=False)
    poly_names = rep.pre.poly.get_feature_names_out(FEATURES)
    pd.DataFrame({"derived_feature": poly_names, "scaler_mean": rep.pre.scaler.mean_,
                  "scaler_scale": rep.pre.scaler.scale_}).to_csv(output/"polynomial_feature_mapping.csv", index=False)
    if rep.pca is not None:
        cols = [f"latent_{i+1}" for i in range(rep.pca.components_.shape[1])]
        pd.DataFrame(rep.pca.components_, columns=cols).assign(
            component=np.arange(1, rep.pca.n_components_+1)).to_csv(output/"pca_latent_loadings.csv", index=False)
        pd.DataFrame({"component": np.arange(1, rep.pca.n_components_+1),
                      "explained_variance_ratio": rep.pca.explained_variance_ratio_}).to_csv(
                          output/"pca_variance.csv", index=False)
    pd.DataFrame({"epoch": np.arange(1,len(rep.history)+1),
                  "training_contrastive_loss": rep.history}).to_csv(output/"encoder_loss.csv", index=False)
    if rep.history:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.plot(np.arange(1,len(rep.history)+1),rep.history,marker="o")
        ax.set(xlabel="Epoch",ylabel="Mean cross-view loss")
        fig.tight_layout(); fig.savefig(output/"encoder_loss.png",dpi=300); plt.close(fig)
    ztest = rep.transform(X_test)
    # Visualization only: PCA display basis fitted on training embeddings;
    # t-SNE fitted on test embeddings for descriptive plotting only, not model inputs.
    vis_pca = PCA(n_components=2).fit(rep.transform(X_train))
    views = {"pca_2d": vis_pca.transform(ztest),
             "tsne_2d": TSNE(n_components=2, random_state=model.cfg["seed"],
                             init="pca", learning_rate="auto",
                             perplexity=min(30, len(ztest)-1)).fit_transform(ztest)}
    for name, coords in views.items():
        fig, ax = plt.subplots(figsize=(6,5))
        for c in [0,1]:
            ax.scatter(coords[y_test==c,0],coords[y_test==c,1],label=str(c),alpha=.7)
        ax.set_title(name+" (descriptive visualization)")
        ax.legend(title="Outcome"); fig.tight_layout(); fig.savefig(output/(name+".png"),dpi=300); plt.close(fig)
    # Save fitted components, not any data. Pickled artifacts must not be loaded
    # from untrusted sources. They are generated locally and ignored by Git.
    bundle = output/"fitted_components"; bundle.mkdir()
    joblib.dump({"imputer":rep.pre.imputer, "caps":(rep.pre.lo,rep.pre.hi),
                 "polynomial":rep.pre.poly,"scaler":rep.pre.scaler,
                 "pca":rep.pca,"classifiers":model.models}, bundle/"components.joblib")
    if rep.net is not None: torch.save(rep.net.state_dict(), bundle/"encoder.pt")
    save_json(output/"augmentation_counts.json", rep.augmentation_counts)
    rep.mix_lineage.to_csv(output/"mixup_lineage.csv",index=False)


def explain(model, X_train, X_test, ids, output, cfg, selected_model=ENSEMBLE):
    """Explain raw clinical variables via full preprocessing-to-probability wrapper.
    No inference of individual original-variable effects from latent coordinates."""
    import shap
    from lime.lime_tabular import LimeTabularExplainer
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(cfg["seed"])
    raw_train = model.rep.pre.clinical_imputed(X_train)
    raw_test = model.rep.pre.clinical_imputed(X_test)
    train_bg = raw_train[rng.choice(len(raw_train), min(40,len(raw_train)), replace=False)]
    cases_i = rng.choice(len(raw_test), min(20,len(raw_test)), replace=False)
    cases = raw_test[cases_i]
    def positive(X):
        return model.predict_all(np.asarray(X))[selected_model]
    def binary(X):
        p = positive(X); return np.column_stack([1-p,p])
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    explainer = shap.KernelExplainer(positive, train_bg)
    vals = np.asarray(explainer.shap_values(cases, nsamples=2**len(FEATURES)))
    if vals.shape != cases.shape: raise RuntimeError(f"Unexpected SHAP shape {vals.shape}")
    mean_abs = np.abs(vals).mean(axis=0)
    pd.DataFrame({"feature":FEATURES,"mean_absolute_shap":mean_abs}).sort_values(
        "mean_absolute_shap",ascending=False).to_csv(output/"shap_global.csv",index=False)
    pd.DataFrame(vals,columns=FEATURES).assign(row_id=ids[cases_i]).to_csv(output/"shap_local_values.csv",index=False)
    expected = float(np.asarray(explainer.expected_value).reshape(-1)[0])
    pd.DataFrame({"row_id": ids[cases_i], "expected_probability":expected,
                  "predicted_probability":positive(cases),
                  "shap_sum":vals.sum(axis=1),
                  "additivity_residual":positive(cases)-expected-vals.sum(axis=1)}).to_csv(
                      output/"shap_additivity.csv",index=False)
    order=np.argsort(mean_abs); fig,ax=plt.subplots(figsize=(7,4))
    ax.barh(np.array(FEATURES)[order],mean_abs[order]); ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title(selected_model+" — original-feature explanations")
    fig.tight_layout(); fig.savefig(output/"shap_global.png",dpi=300); plt.close(fig)

    lime = LimeTabularExplainer(raw_train,feature_names=FEATURES,class_names=["No diabetes","Diabetes"],
                              mode="classification", discretize_continuous=True,random_state=cfg["seed"])
    # Deterministically selected held-out case, not chosen by its prediction.
    local = lime.explain_instance(raw_test[cases_i[0]],binary,labels=(1,),num_features=8,num_samples=5000)
    weights = local.as_list(label=1)
    pd.DataFrame(weights,columns=["feature_interval","local_weight"]).assign(
        row_id=int(ids[cases_i[0]])).to_csv(output/"lime_local.csv",index=False)
    save_json(output/"explanation_metadata.json",{"model":selected_model,"shap_background_rows":len(train_bg),
               "shap_case_row_ids":ids[cases_i].tolist(), "lime_row_id":int(ids[cases_i[0]]),
               "lime_surrogate_r2":float(local.score),"lime_model_probability":float(positive(raw_test[cases_i[:1]])[0]),
               "interpretation":"exploratory associations in imputed original-variable space; not causality or clinical cutoffs"})
    local.save_to_file(str(output/"lime_local.html"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, help="Original Pima CSV with exact FEATURES and Outcome header")
    p.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    p.add_argument("--out", default="outputs/reconstruction")
    p.add_argument("--skip-nested-cv",action="store_true",help="Skip independent outer CV; final inner tuning still runs")
    p.add_argument("--xai",action="store_true",help="Run exploratory SHAP and LIME on held-out cases")
    p.add_argument("--xai-model",choices=BASE+[ENSEMBLE],default=ENSEMBLE)
    p.add_argument("--ablation",action="store_true",help="Optional NEW leakage-controlled outer-CV ablations (slow)")
    args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    if cfg["mixup_classifier_label_rule"]!="threshold_at_0.5":
        raise ValueError("Only the documented reconstruction label policy is supported.")
    X,y=read_raw(args.data)
    out=Path(args.out)
    # Prevent silently overwriting previously generated run evidence.
    if out.exists() and any(out.iterdir()): raise FileExistsError(f"Choose a new output directory: {out}")
    out.mkdir(parents=True,exist_ok=True)
    packages=["numpy","pandas","scipy","scikit-learn","imbalanced-learn","torch",
              "xgboost","lightgbm","matplotlib","shap","lime","joblib"]
    versions={}
    for pkg in packages:
        try: versions[pkg]=metadata.version(pkg)
        except metadata.PackageNotFoundError: versions[pkg]="not installed"
    save_json(out/"run_manifest.json",{"status":"started", "kind":"NEW reconstruction, not historical run",
              "dataset_sha256":sha256(args.data),"python":platform.python_version(),
              "packages":versions,"config":cfg,"options":vars(args),"device":"CPU",
              "row_id":"zero-based original CSV row index; not patient identifier"})
    tr,va,te=original_split(y,cfg)
    pd.DataFrame([{"row_id":int(i),"partition":name,"y_true":int(y[i])}
                  for name,rows in [("train",tr),("validation",va),("test",te)] for i in rows]).to_csv(
                      out/"original_partitions.csv",index=False)
    print("Original partition counts:",len(tr),len(va),len(te),flush=True)
    # Row IDs alone establish index disjointness, not patient-level identity.
    hashes = pd.util.hash_pandas_object(pd.DataFrame(X, columns=FEATURES),index=False).to_numpy()
    duplicate_checks = []
    parts = {"train":tr,"validation":va,"test":te}
    for k1,k2 in [("train","validation"),("train","test"),("validation","test")]:
        a,b=parts[k1],parts[k2]
        duplicate_checks.append({"partition_a":k1,"partition_b":k2,
            "shared_exact_feature_row_hashes":int(len(set(hashes[a]) & set(hashes[b]))),
            "rows_a_matching_b":int(np.isin(hashes[a],hashes[b]).sum()),
            "rows_b_matching_a":int(np.isin(hashes[b],hashes[a]).sum())})
    pd.DataFrame(duplicate_checks).to_csv(out/"raw_duplicate_checks.csv",index=False)
    if any(item["shared_exact_feature_row_hashes"] for item in duplicate_checks):
        print("WARNING: exact raw-feature duplicates across partitions; assess identity leakage before interpretation.",flush=True)
    if not args.skip_nested_cv or args.ablation:
        full_cv=nested_cv(X[tr],y[tr],tr,cfg,out/"nested_cv")
    if args.ablation:
        combined=[full_cv.assign(variant="full")]
        variants={"no_adasyn":Variant(adasyn=False),"no_mixup":Variant(mixup=False),
                  "no_encoder":Variant(encoder=False),"no_selective_pca":Variant(pca=False)}
        for name,variant in variants.items():
            f=nested_cv(X[tr],y[tr],tr,cfg,out/"ablation"/name,variant)
            combined.append(f.assign(variant=name))
        pd.concat(combined).to_csv(out/"ablation_cv_metrics.csv",index=False)
    print("Final training-partition grid search",flush=True)
    tuning=tune(X[tr],y[tr],tr,cfg,cfg["seed"])
    write_tuning(out/"final_tuning",tuning)
    model=FittedEnsemble().fit(X[tr],y[tr],tuning[0],cfg,cfg["seed"])
    for name,rows in [("validation",va),("test",te)]:
        ps=model.predict_all(X[rows])
        metric_records(y[rows],ps,cfg["threshold"]).to_csv(out/(name+"_metrics.csv"),index=False)
        prediction_records(y[rows],rows,ps,cfg["threshold"]).to_csv(out/(name+"_predictions.csv"),index=False)
        if name=="test": plot_evaluation(y[rows],ps,out,cfg["threshold"])
    representation_artifacts(model,X[tr],X[te],y[te],out)
    if args.xai: explain(model,X[tr],X[te],te,out,cfg,args.xai_model)
    manifest=json.loads((out/"run_manifest.json").read_text())
    manifest["status"]="completed"
    save_json(out/"run_manifest.json",manifest)
    print("Finished NEW reconstruction. Historical manuscript metrics have not been verified.",flush=True)


if __name__=="__main__":
    main()
