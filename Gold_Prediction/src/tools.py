"""tools.py - every library call of the project lives here (pandas, numpy, scikit-learn, matplotlib).

The step files (step1 ... step8) do not import any library. They only call the functions below,
so the step files show the experiment logic and this file shows how each piece is computed.
"""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ===================================================================== folders and settings
ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "XAU_1m_data.csv"
OUT = ROOT / "outputs"        # created automatically: printed results, tables, chosen settings
FIG = ROOT / "figures"        # created automatically: all figures
OUT.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

SEED = 42
MIN_MINUTES = 100             # a day with fewer one-minute rows is treated as incomplete
EPS = 1e-6                    # probabilities are clipped to [EPS, 1 - EPS] before computing BCE

FEATURE_GROUPS = {
    "lagged returns": ["ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4", "ret_lag5"],
    "averages": ["ret_mean_5", "ret_mean_10", "ret_mean_20",
                 "avg_ratio_5", "avg_ratio_10", "avg_ratio_20", "avg_ratio_50"],
    "variation": ["ret_std_5", "ret_std_20", "range_pct"],
    "day shape": ["body_pct", "close_pos"],
}
FEATURES = []
for group in FEATURE_GROUPS.values():
    FEATURES = FEATURES + group

DARK, TEAL, LIGHT, ORANGE = "#1F4E5F", "#3EACA8", "#A9D8D5", "#E08A1E"
plt.rcParams.update({"figure.dpi": 200, "font.size": 9, "axes.titlesize": 9.5,
                     "axes.spines.top": False, "axes.spines.right": False})


# ===================================================================== small utilities
class Log:
    """Prints a line and also writes it to outputs/<name>.txt."""

    def __init__(self, name):
        self.path = OUT / f"{name}.txt"
        self.path.write_text("")

    def write(self, text=""):
        print(text)
        with open(self.path, "a") as f:
            f.write(str(text) + "\n")


def save_params(name, params):
    (OUT / f"{name}.json").write_text(json.dumps(params, indent=2))


def load_params(name):
    return json.loads((OUT / f"{name}.json").read_text())


def save_rows(rows, name):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


def table_text(rows):
    """Turns a list of dicts into an aligned text table."""
    return pd.DataFrame(rows).round(5).to_string(index=False)


def run_steps(names):
    """Runs the step files one after another (used by run_all.py)."""
    for name in names:
        print(f"\n========== {name} ==========")
        result = subprocess.run([sys.executable, str(ROOT / "src" / name)])
        if result.returncode != 0:
            print(f"{name} failed - stopping.")
            return


# ===================================================================== data
def read_raw():
    return pd.read_csv(RAW_FILE, parse_dates=["Date"]).sort_values("Date")


def raw_checks(raw):
    prices = raw[["Open", "High", "Low", "Close"]]
    bad_rows = (raw.High < raw[["Open", "Close"]].max(axis=1)) | (raw.Low > raw[["Open", "Close"]].min(axis=1))
    return {"rows": len(raw), "first": str(raw.Date.min()), "last": str(raw.Date.max()),
            "missing": int(raw.isna().sum().sum()), "duplicates": int(raw.Date.duplicated().sum()),
            "non_positive": int((prices <= 0).sum().sum()), "invalid_rows": int(bad_rows.sum())}


def make_daily(raw):
    """One-minute rows -> one row per day (Open first, High max, Low min, Close last)."""
    daily = raw.groupby(raw.Date.dt.normalize()).agg(Open=("Open", "first"), High=("High", "max"),
                                                     Low=("Low", "min"), Close=("Close", "last"),
                                                     minutes=("Close", "size"))
    n_partial = int((daily.minutes < MIN_MINUTES).sum())
    daily = daily[daily.minutes >= MIN_MINUTES].iloc[:-1]       # also drop the cut-off last day
    return daily, n_partial


def make_model_table(daily):
    """17 features from data up to day t, and the target: 1 if Close(t+1) > Close(t)."""
    close = daily.Close
    ret = close.pct_change()
    f = pd.DataFrame(index=daily.index)
    for k in range(1, 6):
        f[f"ret_lag{k}"] = ret.shift(k - 1)                       # ret_lag1 is today's return
    for w in (5, 10, 20):
        f[f"ret_mean_{w}"] = ret.rolling(w).mean()
    for w in (5, 10, 20, 50):
        f[f"avg_ratio_{w}"] = close / close.rolling(w).mean() - 1
    for w in (5, 20):
        f[f"ret_std_{w}"] = ret.rolling(w).std()
    f["range_pct"] = (daily.High - daily.Low) / close
    f["body_pct"] = (close - daily.Open) / daily.Open
    f["close_pos"] = (close - daily.Low) / (daily.High - daily.Low + 1e-9)
    f["target"] = (close.shift(-1) > close).astype(int)
    f["Close"] = close
    return f.iloc[:-1].dropna()                                   # last day has no next day


def save_table(table, name):
    table.to_csv(OUT / f"{name}.csv")


def load_table(name):
    return pd.read_csv(OUT / f"{name}.csv", index_col=0, parse_dates=True)


def load_train_val():
    """Chronological 70/15/15 split. Only the first two blocks are returned here."""
    table = load_table("model_table")
    i, j = int(0.70 * len(table)), int(0.85 * len(table))
    return table.iloc[:i], table.iloc[i:j]


def load_test():
    """The locked test block (last 15%). Only step8_final_test.py calls this."""
    table = load_table("model_table")
    return table.iloc[int(0.85 * len(table)):]


def get_xy(block, features=None):
    if features is None:
        features = FEATURES
    return block[features].values, block["target"].values


def block_info(block):
    return f"{block.index[0]:%Y-%m-%d} to {block.index[-1]:%Y-%m-%d}, {len(block):,} days"


# ===================================================================== EDA
def eda_numbers(train, val, daily):
    out = {}
    ret = daily.Close.pct_change().dropna()
    out["ret_mean"], out["ret_std"] = float(ret.mean()), float(ret.std())
    out["ret_min"], out["ret_max"] = float(ret.min()), float(ret.max())
    out["beyond_3std"] = float((ret.abs() > 3 * ret.std()).mean())
    for name, block in (("train", train), ("val", val)):
        today_up = block.ret_lag1 > 0
        out[f"{name}_up"] = float(block.target.mean())
        out[f"{name}_up_after_up"] = float(block.target[today_up].mean())
        out[f"{name}_up_after_down"] = float(block.target[~today_up].mean())
    both = pd.concat([train, val])
    per_year = both.groupby(both.index.year).target.mean() * 100
    out["year_min"], out["year_min_value"] = int(per_year.idxmin()), float(per_year.min())
    out["year_max"], out["year_max_value"] = int(per_year.idxmax()), float(per_year.max())
    return out


def correlated_pairs(train, limit=0.8):
    corr = train[FEATURES].corr().abs()
    pairs = []
    for i in range(len(FEATURES)):
        for j in range(i + 1, len(FEATURES)):
            value = corr.iloc[i, j]
            if value > limit:
                pairs.append((FEATURES[i], FEATURES[j], round(float(value), 3)))
    return pairs


def open_equals_prev_close(daily):
    gap = (daily.Open / daily.Close.shift(1) - 1).abs()
    return float((gap < 5e-4).mean())


# ===================================================================== models
class Constant:
    """Intercept-only baseline: always predicts the training UP rate."""

    def fit(self, X, y):
        self.p = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.p)
        return np.column_stack([1 - p, p])


class LogRegLambda(ClassifierMixin, BaseEstimator):
    """Logistic regression minimizing  mean BCE + lam * sum(w^2)  (L2)  or  mean BCE + lam * sum|w|  (L1).
    scikit-learn uses C instead of lam, so C is computed from lam and the number of rows n."""

    def __init__(self, lam=1.0, penalty="l2"):
        self.lam = lam
        self.penalty = penalty

    def fit(self, X, y):
        n = len(y)
        if self.penalty == "l2":
            self.model_ = LogisticRegression(C=1 / (2 * n * self.lam), l1_ratio=0, solver="lbfgs", max_iter=5000)
        else:
            self.model_ = LogisticRegression(C=1 / (n * self.lam), l1_ratio=1, solver="saga", max_iter=100000,
                                             tol=1e-8, random_state=SEED)
        self.model_.fit(X, y)
        if self.penalty == "l1" and not self.model_.coef_.any():   # all weights zero -> exact intercept-only
            rate = np.mean(y)
            self.model_.intercept_[:] = np.log(rate / (1 - rate))
        self.classes_ = self.model_.classes_
        self.coef_ = self.model_.coef_[0]
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class MLP(ClassifierMixin, BaseEstimator):
    """One-hidden-layer neural network written with NumPy only.
    Forward:  z1 = W1 x + b1,  a1 = ReLU(z1),  s = W2 a1 + b2,  p = sigmoid(s)
    Loss:     mean BCE + lam * (sum W1^2 + sum W2^2)   (biases not penalized)
    Training: full-batch gradient descent, gradients by backpropagation, He initialization."""

    def __init__(self, hidden=16, lam=1e-3, lr=0.1, epochs=500, seed=SEED):
        self.hidden = hidden
        self.lam = lam
        self.lr = lr
        self.epochs = epochs
        self.seed = seed

    def forward(self, X):
        z1 = X @ self.W1.T + self.b1
        a1 = np.maximum(0, z1)
        s = a1 @ self.W2.T + self.b2
        p = 1 / (1 + np.exp(-s.ravel()))
        return z1, a1, p

    def loss(self, X, y):
        p = np.clip(self.forward(X)[2], 1e-12, 1 - 1e-12)
        data_loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
        return data_loss + self.lam * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2))

    def gradients(self, X, y):
        n = len(y)
        z1, a1, p = self.forward(X)
        delta2 = (p - y)[:, None] / n                     # dLoss/ds for a sigmoid output with BCE
        g_W2 = delta2.T @ a1 + 2 * self.lam * self.W2
        g_b2 = delta2.sum(axis=0)
        delta1 = (delta2 @ self.W2) * (z1 > 0)            # back through ReLU (derivative 1 if z > 0)
        g_W1 = delta1.T @ X + 2 * self.lam * self.W1
        g_b1 = delta1.sum(axis=0)
        return {"W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2}

    def start(self, n_inputs):
        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(0, np.sqrt(2 / n_inputs), (self.hidden, n_inputs))
        self.b1 = np.zeros(self.hidden)
        self.W2 = rng.normal(0, np.sqrt(2 / self.hidden), (1, self.hidden))
        self.b2 = np.zeros(1)

    def fit(self, X, y, X_val=None, y_val=None):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        self.start(X.shape[1])
        self.history = []
        for epoch in range(self.epochs):
            g = self.gradients(X, y)
            self.W1 -= self.lr * g["W1"]
            self.b1 -= self.lr * g["b1"]
            self.W2 -= self.lr * g["W2"]
            self.b2 -= self.lr * g["b2"]
            if X_val is not None:
                self.history.append((bce(y, self.forward(X)[2]), bce(y_val, self.forward(X_val)[2])))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.forward(np.asarray(X, float))[2]
        return np.column_stack([1 - p, p])


def make_model(kind, params=None):
    """Builds a fresh, untrained model. Scaling is inside the pipeline, so it is fitted on training rows only."""
    if params is None:
        params = {}
    if kind == "constant":
        return Constant()
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogRegLambda(**params))
    if kind == "tree":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if kind == "forest":
        settings = {"random_state": SEED}
        settings.update(params)
        return RandomForestClassifier(**settings)
    if kind == "boosting":
        return GradientBoostingClassifier(random_state=SEED, **params)
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(**params))
    if kind == "mlp":
        return make_pipeline(StandardScaler(), MLP(**params))
    raise ValueError(kind)


def train(kind, params, X, y):
    return make_model(kind, params).fit(X, y)


def up_probability(model, X):
    return model.predict_proba(X)[:, 1]


def svm_score(model, X):
    return model.decision_function(X)


def weights(model):
    """Logistic-regression weights (on scaled features)."""
    return model[-1].coef_


def count_nonzero(values):
    return int(np.sum(np.abs(values) > 1e-8))


def sum_abs(values):
    return float(np.sum(np.abs(values)))


def tree_size(model):
    return {"leaves": int(model.get_n_leaves()), "depth": int(model.get_depth())}


def root_split(model):
    t = model.tree_
    return FEATURES[t.feature[0]], float(t.threshold[0])


# ===================================================================== metrics
def bce(y, p):
    return float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1]))


def hinge(y, score):
    sign = 2 * np.asarray(y) - 1                      # DOWN -> -1, UP -> +1
    return float(np.mean(np.maximum(0, 1 - sign * score)))


def class_metrics(y, pred):
    """Accuracy, and precision / recall / F1 for the UP class."""
    return {"accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "share_pred_up": float(np.mean(pred))}


def evaluate(kind, model, X, y):
    """BCE + class metrics for probability models; hinge loss + class metrics for SVMs."""
    if kind == "svm":
        score = svm_score(model, X)
        result = {"bce": None, "hinge": hinge(y, score)}
        result.update(class_metrics(y, (score >= 0).astype(int)))
        return result
    p = up_probability(model, X)
    result = {"bce": bce(y, p), "hinge": None}
    result.update(class_metrics(y, (p >= 0.5).astype(int)))
    return result


def mean(values):
    return float(np.mean(values))


def std(values):
    return float(np.std(values, ddof=1))


def constant_bce(y, p):
    return bce(y, np.full(len(y), p))


# ===================================================================== cross-validation (inside training block)
def time_folds(n_rows):
    """Expanding window: 5 folds; every check fold is later in time than the rows used to fit."""
    return list(TimeSeriesSplit(n_splits=5).split(np.zeros(n_rows)))


def kfold_folds(n_rows):
    """Plain 5-fold KFold (consecutive blocks). Used ONLY to show the mid-semester choice; it can leak."""
    return list(KFold(n_splits=5).split(np.zeros(n_rows)))


def fold_dates(block):
    lines = []
    for k, (fit_rows, check_rows) in enumerate(time_folds(len(block)), start=1):
        lines.append(f"  fold {k}: fit {block.index[fit_rows[0]]:%Y-%m-%d}..{block.index[fit_rows[-1]]:%Y-%m-%d}"
                     f" ({len(fit_rows)} days) -> check {block.index[check_rows[0]]:%Y-%m-%d}.."
                     f"{block.index[check_rows[-1]]:%Y-%m-%d} ({len(check_rows)} days)")
    return lines


def cv_bce(kind, params, X, y, folds=None):
    """Mean BCE over the check folds."""
    if folds is None:
        folds = time_folds(len(y))
    scores = []
    for fit_rows, check_rows in folds:
        model = train(kind, params, X[fit_rows], y[fit_rows])
        scores.append(bce(y[check_rows], up_probability(model, X[check_rows])))
    return float(np.mean(scores))


def cv_accuracy(kind, params, X, y):
    """Mean accuracy over the check folds (used for SVMs, which give scores, not probabilities)."""
    scores = []
    for fit_rows, check_rows in time_folds(len(y)):
        model = train(kind, params, X[fit_rows], y[fit_rows])
        pred = (svm_score(model, X[check_rows]) >= 0).astype(int)
        scores.append(accuracy_score(y[check_rows], pred))
    return float(np.mean(scores))


def always_up_cv_accuracy(y):
    scores = []
    for fit_rows, check_rows in time_folds(len(y)):
        scores.append(np.mean(y[check_rows] == 1))
    return float(np.mean(scores))


# ===================================================================== analysis helpers for single models
def pruning_alphas():
    return [0.0] + [float(a) for a in np.logspace(-5, -2, 31)]


def bootstrap_rows(n_rows, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_rows, n_rows)


def agreement(pred_a, pred_b):
    return float(np.mean(pred_a == pred_b))


def forest_tree_curve(params, X_tr, y_tr, X_va, y_va):
    """Validation BCE as trees are averaged one by one, and the mean correlation between tree predictions."""
    forest = train("forest", params, X_tr, y_tr)
    per_tree = np.array([tree.predict_proba(X_va)[:, 1] for tree in forest.estimators_])
    running_mean = np.cumsum(per_tree, axis=0) / np.arange(1, len(per_tree) + 1)[:, None]
    curve = [bce(y_va, running_mean[b]) for b in range(len(per_tree))]
    corr = np.corrcoef(per_tree[:100])
    rho = float(corr[np.triu_indices(100, 1)].mean())
    single = float(np.mean([bce(y_va, p) for p in per_tree[:100]]))
    return {"curve": curve, "rho": rho, "single_tree_val_bce": single, "forest_val_bce": curve[-1],
            "train_bce": bce(y_tr, up_probability(forest, X_tr))}


def cv_boosting_curve(params, X, y, stages):
    """CV BCE after every boosting stage (one fit per fold gives the whole curve)."""
    curve = np.zeros(stages)
    folds = time_folds(len(y))
    for fit_rows, check_rows in folds:
        model = train("boosting", dict(params, n_estimators=stages), X[fit_rows], y[fit_rows])
        for m, p in enumerate(model.staged_predict_proba(X[check_rows])):
            curve[m] += bce(y[check_rows], p[:, 1])
    return list(curve / len(folds))


def boosting_curves(params, X_tr, y_tr, X_va, y_va, stages):
    model = train("boosting", dict(params, n_estimators=stages), X_tr, y_tr)
    train_curve = [bce(y_tr, p[:, 1]) for p in model.staged_predict_proba(X_tr)]
    val_curve = [bce(y_va, p[:, 1]) for p in model.staged_predict_proba(X_va)]
    return train_curve, val_curve


def best_position(values):
    return int(np.argmin(values))


def svm_details(model, n_rows):
    svc = model[-1]
    n_support = int(svc.n_support_.sum())
    at_bound = int(np.isclose(np.abs(svc.dual_coef_), svc.C).sum())
    return {"support_vectors": n_support, "share": n_support / n_rows, "at_C": at_bound}


def mlp_curves(params, X_tr, y_tr, X_va, y_va):
    scaler = StandardScaler().fit(X_tr)
    net = MLP(**params).fit(scaler.transform(X_tr), y_tr, scaler.transform(X_va), y_va)
    history = np.array(net.history)
    p_va = up_probability(net, scaler.transform(X_va))
    return {"train": list(history[:, 0]), "val": list(history[:, 1]), "best_epoch": int(history[:, 1].argmin()) + 1,
            "best_val": float(history[:, 1].min()), "p_min": float(p_va.min()), "p_max": float(p_va.max()),
            "share_up": float(np.mean(p_va >= 0.5))}


# ===================================================================== test-block analysis (step 8 only)
def confusion(y, pred):
    return {"down_pred_down": int(np.sum((y == 0) & (pred == 0))), "down_pred_up": int(np.sum((y == 0) & (pred == 1))),
            "up_pred_down": int(np.sum((y == 1) & (pred == 0))), "up_pred_up": int(np.sum((y == 1) & (pred == 1)))}


def subgroup_rows(train_block, test_block, y, p_final, p_base):
    cuts = np.quantile(train_block.ret_std_20, [1 / 3, 2 / 3])      # volatility cut-offs from training only
    groups = {
        "year": test_block.index.year.astype(str).values,
        "volatility": pd.cut(test_block.ret_std_20, [-np.inf, cuts[0], cuts[1], np.inf],
                             labels=["low", "medium", "high"]).astype(str).values,
        "today": np.where(test_block.ret_lag1.values > 0, "after UP day", "after DOWN day"),
    }
    rows = []
    for group, labels in groups.items():
        levels = sorted(set(labels))
        if group == "volatility":
            levels = ["low", "medium", "high"]
        for level in levels:
            mask = labels == level
            rows.append({"group": group, "level": level, "days": int(mask.sum()), "P(UP)": float(y[mask].mean()),
                         "bce_final": bce(y[mask], p_final[mask]), "bce_base": bce(y[mask], p_base[mask]),
                         "gain_x1000": 1000 * (bce(y[mask], p_base[mask]) - bce(y[mask], p_final[mask]))})
    return rows


# ===================================================================== figures
def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)


def plot_data_overview(daily, train, val, name="data_overview.png"):
    daily = daily[:val.index[-1]]                                  # the test period is not shown
    ret = daily.Close.pct_change().dropna() * 100
    both = pd.concat([train, val])
    per_year = both.groupby(both.index.year).target.mean() * 100
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.5))
    ax[0].plot(daily.Close, color=DARK, lw=0.8)
    ax[0].axvspan(daily.index[0], train.index[-1], color=LIGHT, alpha=0.5, label="training")
    ax[0].axvspan(train.index[-1], val.index[-1], color=ORANGE, alpha=0.3, label="validation")
    ax[0].set(title="(a) Daily close (USD/oz)")
    ax[0].legend(frameon=False, fontsize=7)
    years = [2005, 2010, 2015, 2020]
    ax[0].set_xticks([pd.Timestamp(f"{y}-01-01") for y in years], [str(y) for y in years])
    ax[1].bar(per_year.index, per_year, color=TEAL)
    ax[1].axhline(50, color="black", ls="--", lw=1)
    ax[1].set(title="(b) UP days per year (%)", ylim=(40, 62))
    x = np.linspace(-6, 6, 300)
    m, s = ret.mean(), ret.std()
    ax[2].hist(ret, bins=100, density=True, color=DARK)
    ax[2].plot(x, np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)), color=ORANGE, lw=1.6)
    ax[2].set(title="(c) Daily return (%) vs Gaussian", xlim=(-6, 6), yticks=[])
    save_figure(fig, name)


def plot_correlation(train, name="feature_correlation.png"):
    corr = train[FEATURES].corr().values
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(corr, cmap="BrBG", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(FEATURES)), FEATURES, fontsize=6.5)
    fig.colorbar(image, ax=ax, shrink=0.8)
    ax.set_title("Feature correlation (training block)")
    save_figure(fig, name)


def plot_logreg(lambdas, l2_kfold, l2_time, l1_nonzero, baseline, name="logreg_lambda.png"):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax[0].plot(lambdas, l2_kfold, "o--", color=LIGHT, label="K-fold (mid-sem)")
    ax[0].plot(lambdas, l2_time, "s-", color=DARK, label="Time-ordered (end-sem)")
    ax[0].set(xscale="log", xlabel="lambda", ylabel="CV BCE", title="(a) L2: CV BCE vs lambda")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].plot(lambdas, l1_nonzero, "o-", color=TEAL)
    ax[1].set(xscale="log", xlabel="lambda", ylabel="non-zero weights", title="(b) L1 removes features",
              ylim=(-0.8, 18))
    save_figure(fig, name)


def plot_learning_curve(sizes, train_bce, val_bce, baseline_bce, name="learning_curve.png"):
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.plot(sizes, train_bce, "o-", color=TEAL, ms=4, label="training")
    ax.plot(sizes, val_bce, "s-", color=DARK, ms=4, label="validation")
    ax.axhline(baseline_bce, color=ORANGE, ls="--", lw=1, label="intercept-only (val.)")
    ax.set(xlabel="training days (most recent)", ylabel="BCE", title="Learning curve, L2 logistic regression")
    ax.legend(frameon=False, fontsize=7)
    save_figure(fig, name)


def plot_tree_depth(rows, baseline_bce, always_up_acc, name="tree_depth.png"):
    depths = [r["depth"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax[0].plot(depths, [r["train_bce"] for r in rows], "o-", color=TEAL, ms=3, label="training")
    ax[0].plot(depths, [r["val_bce"] for r in rows], "s-", color=DARK, ms=3, label="validation")
    ax[0].axhline(baseline_bce, color=ORANGE, ls="--", lw=1, label="intercept-only")
    ax[0].set(xlabel="max_depth", ylabel="BCE", title="(a) BCE vs depth", ylim=(0, 2))
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].plot(depths, [r["train_acc"] for r in rows], "o-", color=TEAL, ms=3, label="training")
    ax[1].plot(depths, [r["val_acc"] for r in rows], "s-", color=DARK, ms=3, label="validation")
    ax[1].axhline(always_up_acc, color=ORANGE, ls="--", lw=1, label="always UP")
    ax[1].set(xlabel="max_depth", ylabel="accuracy", title="(b) Accuracy vs depth")
    ax[1].legend(frameon=False, fontsize=7)
    save_figure(fig, name)


def plot_ensembles(forest_curves, boost_curves, baseline_bce, name="ensembles.png"):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    colors = [ORANGE, TEAL, DARK]
    k = 0
    for label, curve in forest_curves.items():
        ax[0].plot(range(1, len(curve) + 1), curve, color=colors[k], lw=1.3, label=f"m = {label}")
        k += 1
    ax[0].axhline(baseline_bce, color="grey", ls="--", lw=1, label="intercept-only")
    ax[0].set(xscale="log", xlabel="number of trees", ylabel="validation BCE", ylim=(0.688, 0.71),
              title="(a) Random forest")
    ax[0].legend(frameon=False, fontsize=7)
    k = 0
    for rate, (train_curve, val_curve) in boost_curves.items():
        ax[1].plot(train_curve, color=colors[k], lw=1, ls=":")
        ax[1].plot(val_curve, color=colors[k], lw=1.4, label=f"learning rate {rate}")
        k += 1
    ax[1].axhline(baseline_bce, color="grey", ls="--", lw=1)
    ax[1].set(xlabel="boosting stages", ylabel="BCE", ylim=(0.60, 0.78),
              title="(b) Gradient boosting (dotted: training)")
    ax[1].legend(frameon=False, fontsize=7)
    save_figure(fig, name)


def plot_svm_grid(grid, c_values, gammas, name="svm_grid.png"):
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    values = np.array(grid)
    ax.imshow(values, cmap="BuGn", aspect="auto", vmin=0.50, vmax=0.53)
    ax.set_xticks(range(len(gammas)), gammas)
    ax.set_yticks(range(len(c_values)), c_values)
    ax.set(xlabel="gamma", ylabel="C", title="RBF SVM: CV accuracy")
    for i in range(len(c_values)):
        for j in range(len(gammas)):
            ax.text(j, i, f"{values[i, j]:.3f}", ha="center", va="center", fontsize=7.5)
    save_figure(fig, name)


def plot_mlp(selected, large, baseline_bce, selected_label, name="mlp_curves.png"):
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for a, run, place in zip(ax, (selected, large), ("upper right", "lower left")):
        a.plot(run["train"], color=TEAL, lw=1.3, label="training")
        a.plot(run["val"], color=DARK, lw=1.3, label="validation")
        a.axhline(baseline_bce, color=ORANGE, ls="--", lw=1, label="intercept-only")
        a.set(xlabel="gradient descent step", ylabel="BCE")
        a.legend(frameon=False, fontsize=7, loc=place)
    ax[0].set(title=f"(a) Chosen network ({selected_label})", ylim=(0.685, 0.74))
    ax[1].set(title="(b) Big network: 64 neurons, lambda 0", ylim=(0.60, 0.82))
    save_figure(fig, name)


def plot_final(names, val_bce, test_bce, name="final_comparison.png"):
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    pos = np.arange(len(names))
    ax.bar(pos - 0.2, val_bce, 0.4, color=DARK, label="validation")
    ax.bar(pos + 0.2, test_bce, 0.4, color=TEAL, label="test")
    ax.axhline(val_bce[0], color=ORANGE, ls="--", lw=1)
    ax.axhline(test_bce[0], color=ORANGE, ls=":", lw=1)
    ax.set_xticks(pos, names, fontsize=7)
    ax.set(ylim=(0.685, 0.695), ylabel="BCE (lower is better)",
           title="Validation and test BCE (orange: intercept-only)")
    ax.legend(frameon=False, ncol=2, fontsize=7)
    save_figure(fig, name)


def plot_subgroups(rows, name="test_subgroups.png"):
    years = [r for r in rows if r["group"] == "year"]
    others = [r for r in rows if r["group"] != "year"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for a, part, title in ((ax[0], years, "(a) By year"), (ax[1], others, "(b) By volatility and today's direction")):
        gains = [r["gain_x1000"] for r in part]
        colors = [TEAL if g > 0 else ORANGE for g in gains]
        a.bar(range(len(part)), gains, color=colors)
        a.axhline(0, color="black", lw=0.8)
        labels = [f"{r['level'].replace(' day', chr(10) + 'day')}{chr(10)}({r['days']} d)" for r in part]
        a.set_xticks(range(len(part)), labels, fontsize=7)
        a.set(ylabel="BCE gain x 1000", title=title)
    save_figure(fig, name)
