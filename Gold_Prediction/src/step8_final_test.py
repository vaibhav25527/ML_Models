"""Step 8: compare all tuned models on the validation block, pick the final model with the rule
'lowest validation BCE' (fixed in advance), then open the locked test block ONCE and analyse the errors."""
import tools

log = tools.Log("step8_final_test")

train, val = tools.load_train_val()
test = tools.load_test()
X_tr, y_tr = tools.get_xy(train)
X_va, y_va = tools.get_xy(val)
X_te, y_te = tools.get_xy(test)
log.write(f"Training {tools.block_info(train)}; validation {tools.block_info(val)}; test {tools.block_info(test)}")
log.write(f"P(UP): training {tools.mean(y_tr):.3f}, validation {tools.mean(y_va):.3f}, test {tools.mean(y_te):.3f}")

logreg = tools.load_params("logreg_params")
trees = tools.load_params("tree_params")
svm = tools.load_params("svm_params")
models = [
    ("Intercept-only", "constant", {}),
    ("Logistic regression L2", "logreg", {"lam": logreg["l2"], "penalty": "l2"}),
    ("Decision tree (pre-pruned)", "tree", trees["pre"]),
    ("Decision tree (post-pruned)", "tree", trees["post"]),
    ("Random forest", "forest", tools.load_params("forest_params")),
    ("Gradient boosting", "boosting", tools.load_params("boosting_params")),
    ("Neural network", "mlp", tools.load_params("mlp_params")),
    ("Linear SVM", "svm", svm["linear"]),
    ("RBF SVM", "svm", svm["rbf"]),
]

# fit every model on the training block and score it on validation
fitted = {}
val_rows = []
for name, kind, params in models:
    fitted[name] = tools.train(kind, params, X_tr, y_tr)
    row = {"model": name}
    row.update(tools.evaluate(kind, fitted[name], X_va, y_va))
    val_rows.append(row)
log.write("\nVALIDATION block (all choices are made here):")
log.write(tools.table_text(val_rows))

final = None
for row in val_rows:
    if row["bce"] is not None and (final is None or row["bce"] < final["bce"]):
        final = row
final_name = final["model"]
log.write(f"\nSelection rule (fixed before opening the test block): lowest validation BCE -> {final_name}")
log.write(f"  validation BCE {final['bce']:.5f} vs intercept-only {val_rows[0]['bce']:.5f}")

# ---------------------------------------------------------------- the single test evaluation
test_rows = []
for name, kind, params in models:
    row = {"model": name}
    row.update(tools.evaluate(kind, fitted[name], X_te, y_te))
    test_rows.append(row)
log.write("\nTEST block (opened once, after the selection above):")
log.write(tools.table_text(test_rows))
tools.save_rows(val_rows, "final_validation_table")
tools.save_rows(test_rows, "final_test_table")

final_test = None
for row in test_rows:
    if row["model"] == final_name:
        final_test = row
base_test = test_rows[0]
log.write(f"\nFinal model on test: BCE {final_test['bce']:.5f} vs intercept-only {base_test['bce']:.5f} "
          f"(gain {base_test['bce'] - final_test['bce']:.5f}); accuracy {final_test['accuracy']:.4f} vs "
          f"always UP {base_test['accuracy']:.4f}")

# ---------------------------------------------------------------- error analysis
p_final = tools.up_probability(fitted[final_name], X_te)
p_base = tools.up_probability(fitted["Intercept-only"], X_te)
pred = (p_final >= 0.5) * 1
cm = tools.confusion(y_te, pred)
log.write(f"\nConfusion matrix on test: true DOWN -> predicted DOWN {cm['down_pred_down']}, predicted UP "
          f"{cm['down_pred_up']}; true UP -> predicted DOWN {cm['up_pred_down']}, predicted UP {cm['up_pred_up']}")
log.write(f"Final-model P(UP) on test: min {p_final.min():.3f}, max {p_final.max():.3f}, "
          f"share predicted UP {tools.mean(pred):.3f}")

# is the gain a shifted average, or day-to-day signal?
level_bce = tools.constant_bce(y_te, tools.mean(p_final))
log.write(f"\nLevel check: mean P(UP) of the final model on test {tools.mean(p_final):.4f}. A constant at that value "
          f"gives BCE {level_bce:.5f}:")
log.write(f"  gain from the average level {base_test['bce'] - level_bce:+.5f}; "
          f"gain from day-to-day variation {level_bce - final_test['bce']:+.5f}")

# subgroups
sub_rows = tools.subgroup_rows(train, test, y_te, p_final, p_base)
log.write("\nSubgroups on test (gain_x1000 > 0 means the final model beats intercept-only):")
log.write(tools.table_text(sub_rows))
tools.save_rows(sub_rows, "final_subgroups")

# robustness to the random seed (no choice depends on this)
if final_name == "Random forest":
    log.write("\nRandom forest refitted with 5 other seeds:")
    forest_params = tools.load_params("forest_params")
    val_scores = []
    test_scores = []
    for seed in range(1, 6):
        params = dict(forest_params, random_state=seed)
        model = tools.train("forest", params, X_tr, y_tr)
        val_scores.append(tools.bce(y_va, tools.up_probability(model, X_va)))
        test_scores.append(tools.bce(y_te, tools.up_probability(model, X_te)))
        log.write(f"  seed {seed}: validation BCE {val_scores[-1]:.5f}, test BCE {test_scores[-1]:.5f}")
    below = 0
    for value in test_scores:
        if value < base_test["bce"]:
            below += 1
    log.write(f"  test BCE {tools.mean(test_scores):.5f} +/- {tools.std(test_scores):.5f}; "
              f"below intercept-only in {below} of 5")

names = []
val_bce = []
test_bce = []
for v, t in zip(val_rows, test_rows):
    if v["bce"] is not None:
        names.append(v["model"].replace(" (", "\n(").replace("Logistic regression", "Logistic reg.")
                     .replace("Intercept-only", "Intercept-\nonly"))
        val_bce.append(v["bce"])
        test_bce.append(t["bce"])
tools.plot_final(names, val_bce, test_bce)
tools.plot_subgroups(sub_rows)
log.write("\nSaved outputs/final_*.csv, figures/final_comparison.png and figures/test_subgroups.png")
