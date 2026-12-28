"""Step 3: intercept-only baseline and logistic regression (L2 and L1).
lambda is chosen by expanding-window cross-validation inside the training block.
KFold (the mid-semester method) is also run, only to show how the choice changed."""
import tools

log = tools.Log("step3_logistic")

train, val = tools.load_train_val()
X_tr, y_tr = tools.get_xy(train)
X_va, y_va = tools.get_xy(val)
lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]

log.write("Expanding-window folds inside the training block:")
for line in tools.fold_dates(train):
    log.write(line)

# baseline
base = tools.train("constant", {}, X_tr, y_tr)
base_val = tools.bce(y_va, tools.up_probability(base, X_va))
log.write(f"\nIntercept-only: P(UP) = {base.p:.3f}, train BCE {tools.bce(y_tr, tools.up_probability(base, X_tr)):.5f}, "
          f"validation BCE {base_val:.5f}")
log.write(f"Intercept-only expanding-window CV BCE: {tools.cv_bce('constant', {}, X_tr, y_tr):.5f} "
          f"(the reference for every CV score below and in steps 4-7)")

# choose lambda for L2 and L1
chosen = {}
kfold_choice = {}
curves = {}
for penalty in ("l2", "l1"):
    kfold_scores = []
    time_scores = []
    for lam in lambdas:
        params = {"lam": lam, "penalty": penalty}
        kfold_scores.append(tools.cv_bce("logreg", params, X_tr, y_tr, tools.kfold_folds(len(y_tr))))
        time_scores.append(tools.cv_bce("logreg", params, X_tr, y_tr))
    best_kfold = lambdas[kfold_scores.index(min(kfold_scores))]
    best_time = lambdas[time_scores.index(min(time_scores))]
    chosen[penalty] = best_time
    kfold_choice[penalty] = best_kfold
    curves[penalty] = (kfold_scores, time_scores)
    log.write(f"\n{penalty.upper()}: lambda by KFold (mid-sem) = {best_kfold:g}; "
              f"lambda by expanding window = {best_time:g}")
    for lam, k, t in zip(lambdas, kfold_scores, time_scores):
        log.write(f"  lambda {lam:<7g} KFold CV BCE {k:.5f}   expanding-window CV BCE {t:.5f}")

# the mid-semester model (lambda chosen by KFold), refitted only to show the mid-semester result
mid_model = tools.train("logreg", {"lam": kfold_choice["l2"], "penalty": "l2"}, X_tr, y_tr)
log.write(f"\nMid-semester model (L2, lambda {kfold_choice['l2']:g} chosen by KFold): validation BCE "
          f"{tools.bce(y_va, tools.up_probability(mid_model, X_va)):.5f}")

# refit the chosen models (and a nearly unregularized one) on the whole training block
log.write("\nModels refitted on the training block:")
rows = []
for label, params in (("L2 (chosen)", {"lam": chosen["l2"], "penalty": "l2"}),
                      ("L1 (chosen)", {"lam": chosen["l1"], "penalty": "l1"}),
                      ("L2, lambda ~ 0", {"lam": 1e-8, "penalty": "l2"})):
    model = tools.train("logreg", params, X_tr, y_tr)
    p_va = tools.up_probability(model, X_va)
    rows.append({"model": label, "lambda": f"{params['lam']:g}", "train_bce": tools.bce(y_tr, tools.up_probability(model, X_tr)),
                 "val_bce": tools.bce(y_va, p_va), "nonzero_w": tools.count_nonzero(tools.weights(model)),
                 "share_pred_up": tools.mean(p_va >= 0.5)})
log.write(tools.table_text(rows))

# shrinkage (L2) and sparsity (L1) along the lambda grid
log.write("\nEffect of lambda on the weights (scaled features):")
l1_nonzero = []
for lam in lambdas:
    w2 = tools.weights(tools.train("logreg", {"lam": lam, "penalty": "l2"}, X_tr, y_tr))
    w1 = tools.weights(tools.train("logreg", {"lam": lam, "penalty": "l1"}, X_tr, y_tr))
    l1_nonzero.append(tools.count_nonzero(w1))
    log.write(f"  lambda {lam:<7g} L2 sum|w| = {tools.sum_abs(w2):.3f}   L1 non-zero weights = {l1_nonzero[-1]}/17")

# feature-group ablation: remove one group, re-choose lambda with expanding-window CV, check validation BCE
log.write("\nAblation (L2, lambda re-chosen by expanding-window CV in every run):")
ablation = []
full_bce = None
runs = [("all features", tools.FEATURES)]
for group, cols in tools.FEATURE_GROUPS.items():
    kept = []
    for f in tools.FEATURES:
        if f not in cols:
            kept.append(f)
    runs.append((f"without {group}", kept))
for label, cols in runs:
    Xa_tr, _ = tools.get_xy(train, cols)
    Xa_va, _ = tools.get_xy(val, cols)
    scores = []
    for lam in lambdas:
        scores.append(tools.cv_bce("logreg", {"lam": lam, "penalty": "l2"}, Xa_tr, y_tr))
    lam = lambdas[scores.index(min(scores))]
    model = tools.train("logreg", {"lam": lam, "penalty": "l2"}, Xa_tr, y_tr)
    value = tools.bce(y_va, tools.up_probability(model, Xa_va))
    if full_bce is None:
        full_bce = value
    ablation.append({"run": label, "features": len(cols), "lambda": lam, "val_bce": value, "delta": value - full_bce})
log.write(tools.table_text(ablation))

# learning curve: the chosen L2 model trained on the most recent k training days (so every subset ends just
# before the validation block, and size is not mixed up with the age of the data)
log.write(f"\nLearning curve (L2, lambda {chosen['l2']:g}, most recent training days):")
sizes = []
lc_train = []
lc_val = []
for share in (0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
    k = int(share * len(y_tr))
    model = tools.train("logreg", {"lam": chosen["l2"], "penalty": "l2"}, X_tr[-k:], y_tr[-k:])
    sizes.append(k)
    lc_train.append(tools.bce(y_tr[-k:], tools.up_probability(model, X_tr[-k:])))
    lc_val.append(tools.bce(y_va, tools.up_probability(model, X_va)))
    log.write(f"  {k:5d} days: train BCE {lc_train[-1]:.5f}, validation BCE {lc_val[-1]:.5f}")
tools.plot_learning_curve(sizes, lc_train, lc_val, base_val)

tools.save_params("logreg_params", chosen)
tools.plot_logreg(lambdas, curves["l2"][0], curves["l2"][1], l1_nonzero, base_val)
log.write("\nSaved outputs/logreg_params.json, figures/logreg_lambda.png and figures/learning_curve.png")
