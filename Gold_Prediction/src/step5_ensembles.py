"""Step 5: random forest / bagging (feature randomness, tree correlation) and gradient boosting
(learning rate, number of stages). All choices by expanding-window CV BCE inside the training block."""
import tools

log = tools.Log("step5_ensembles")

train, val = tools.load_train_val()
X_tr, y_tr = tools.get_xy(train)
X_va, y_va = tools.get_xy(val)
base_val = tools.constant_bce(y_va, tools.mean(y_tr))

# ---------------------------------------------------------------- random forest
# max_features: 1 feature, sqrt(17) ~ 4 features, or all 17 (= bagging)
feature_options = {"1": 1, "4 (sqrt)": "sqrt", "17 (bagging)": None}
log.write("Random forest (200 trees), expanding-window CV BCE:")
best = None
for label, m in feature_options.items():
    for leaf in (10, 50, 100, 200, 400):
        params = {"n_estimators": 200, "max_features": m, "min_samples_leaf": leaf}
        score = tools.cv_bce("forest", params, X_tr, y_tr)
        log.write(f"  m = {label:12s} min_samples_leaf {leaf:3d}: CV BCE {score:.5f}")
        if best is None or score < best["cv_bce"]:
            best = {"label": label, "max_features": m, "min_samples_leaf": leaf, "cv_bce": score}
forest_params = {"n_estimators": 500, "max_features": best["max_features"], "min_samples_leaf": best["min_samples_leaf"]}
log.write(f"Selected: m = {best['label']}, min_samples_leaf {best['min_samples_leaf']} (CV BCE {best['cv_bce']:.5f}); "
          f"final forest uses 500 trees")
tools.save_params("forest_params", forest_params)

log.write("\nTree correlation and averaging (500 trees, selected leaf size, validation block):")
forest_curves = {}
rows = []
for label, m in feature_options.items():
    params = {"n_estimators": 500, "max_features": m, "min_samples_leaf": best["min_samples_leaf"]}
    result = tools.forest_tree_curve(params, X_tr, y_tr, X_va, y_va)
    forest_curves[label] = result["curve"]
    rows.append({"m": label, "rho": result["rho"], "rho+(1-rho)/500": result["rho"] + (1 - result["rho"]) / 500,
                 "single_tree_val_bce": result["single_tree_val_bce"], "forest_val_bce": result["forest_val_bce"]})
log.write(tools.table_text(rows))

# ---------------------------------------------------------------- gradient boosting
stages = 500
log.write("\nGradient boosting, expanding-window CV BCE at the best number of stages:")
best_gb = None
for rate in (0.01, 0.05, 0.1):
    for depth in (1, 2, 3):
        curve = tools.cv_boosting_curve({"learning_rate": rate, "max_depth": depth}, X_tr, y_tr, stages)
        position = tools.best_position(curve)
        log.write(f"  eta {rate:<5} depth {depth}: best stages {position + 1:3d}, CV BCE {curve[position]:.5f} "
                  f"(at 500 stages {curve[-1]:.5f})")
        if best_gb is None or curve[position] < best_gb["cv_bce"]:
            best_gb = {"learning_rate": rate, "max_depth": depth, "n_estimators": position + 1, "cv_bce": curve[position]}
boost_params = {"learning_rate": best_gb["learning_rate"], "max_depth": best_gb["max_depth"],
                "n_estimators": best_gb["n_estimators"]}
log.write(f"Selected: {boost_params} (CV BCE {best_gb['cv_bce']:.5f})")
tools.save_params("boosting_params", boost_params)

log.write("\nOverfitting with more stages (selected depth, trained on the whole training block):")
boost_curves = {}
for rate in (0.01, 0.05, 0.1):
    train_curve, val_curve = tools.boosting_curves({"learning_rate": rate, "max_depth": boost_params["max_depth"]},
                                                   X_tr, y_tr, X_va, y_va, stages)
    boost_curves[rate] = (train_curve, val_curve)
    log.write(f"  eta {rate}: after 500 stages train BCE {train_curve[-1]:.5f}, validation BCE {val_curve[-1]:.5f}")

tools.plot_ensembles(forest_curves, boost_curves, base_val)
log.write("\nSaved outputs/forest_params.json, outputs/boosting_params.json and figures/ensembles.png")
