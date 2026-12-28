"""Step 4: decision trees - Gini vs entropy, depth (bias-variance), pre-pruning, cost-complexity post-pruning,
and instability under small changes of the training data."""
import tools

log = tools.Log("step4_trees")

train, val = tools.load_train_val()
X_tr, y_tr = tools.get_xy(train)
X_va, y_va = tools.get_xy(val)
base_val = tools.constant_bce(y_va, tools.mean(y_tr))
log.write(f"Intercept-only validation BCE: {base_val:.5f}")

# 1. pre-pruning: grid chosen by expanding-window CV BCE (trees need no scaling)
log.write("\nPre-pruning grid (best setting for each criterion):")
best = None
for criterion in ("gini", "entropy"):
    best_here = None
    for depth in (1, 2, 3, 4, 5, 6, 8, 10):
        for leaf in (1, 20, 50, 100, 200, 400):
            params = {"criterion": criterion, "max_depth": depth, "min_samples_leaf": leaf}
            score = tools.cv_bce("tree", params, X_tr, y_tr)
            if best_here is None or score < best_here["cv_bce"]:
                best_here = {"params": params, "cv_bce": score}
    model = tools.train("tree", best_here["params"], X_tr, y_tr)
    val_bce = tools.bce(y_va, tools.up_probability(model, X_va))
    feature, threshold = tools.root_split(model)
    log.write(f"  {criterion:7s}: depth {best_here['params']['max_depth']}, min_samples_leaf "
              f"{best_here['params']['min_samples_leaf']}, CV BCE {best_here['cv_bce']:.5f}, "
              f"validation BCE {val_bce:.5f}, root split {feature} <= {threshold:.5f}")
    if best is None or best_here["cv_bce"] < best["cv_bce"]:
        best = best_here
criterion = best["params"]["criterion"]
log.write(f"Selected pre-pruned tree: {best['params']} (CV BCE {best['cv_bce']:.5f})")

# 2. depth curve with no leaf-size limit
log.write("\nDepth curve (no leaf-size limit):")
depth_rows = []
for depth in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20):
    model = tools.train("tree", {"criterion": criterion, "max_depth": depth}, X_tr, y_tr)
    p_tr = tools.up_probability(model, X_tr)
    p_va = tools.up_probability(model, X_va)
    depth_rows.append({"depth": depth, "leaves": tools.tree_size(model)["leaves"],
                       "train_bce": tools.bce(y_tr, p_tr), "val_bce": tools.bce(y_va, p_va),
                       "train_acc": tools.mean((p_tr >= 0.5) == y_tr), "val_acc": tools.mean((p_va >= 0.5) == y_va)})
log.write(tools.table_text(depth_rows))

# 3. post-pruning: grow the full tree, choose alpha by expanding-window CV BCE
full = tools.train("tree", {"criterion": criterion}, X_tr, y_tr)
size = tools.tree_size(full)
log.write(f"\nCost-complexity pruning: the full tree has {size['leaves']} leaves, depth {size['depth']}")
prune_rows = []
best_alpha = None
for alpha in tools.pruning_alphas():
    params = {"criterion": criterion, "ccp_alpha": alpha}
    score = tools.cv_bce("tree", params, X_tr, y_tr)
    model = tools.train("tree", params, X_tr, y_tr)
    row = {"alpha": alpha, "leaves": tools.tree_size(model)["leaves"], "cv_bce": score,
           "val_bce": tools.bce(y_va, tools.up_probability(model, X_va))}
    prune_rows.append(row)
    if best_alpha is None or score < best_alpha["cv_bce"]:
        best_alpha = row
log.write(tools.table_text(prune_rows[::3]))
log.write(f"Selected alpha {best_alpha['alpha']:.6f}: {best_alpha['leaves']} leaves, "
          f"CV BCE {best_alpha['cv_bce']:.5f}, validation BCE {best_alpha['val_bce']:.5f}")
log.write(f"Pre-pruning CV BCE {best['cv_bce']:.5f} vs post-pruning CV BCE {best_alpha['cv_bce']:.5f}")

tools.save_params("tree_params", {"pre": best["params"],
                                  "post": {"criterion": criterion, "ccp_alpha": best_alpha["alpha"]}})

# 4. instability: depth-3 trees on 10 bootstrap samples of the training block
log.write("\nInstability: root split of a depth-3 tree on 10 bootstrap samples")
reference = tools.train("tree", {"criterion": criterion, "max_depth": 3}, X_tr, y_tr)
ref_pred = tools.up_probability(reference, X_va) >= 0.5
root_features = []
for b in range(10):
    rows = tools.bootstrap_rows(len(y_tr), seed=tools.SEED + b)
    model = tools.train("tree", {"criterion": criterion, "max_depth": 3}, X_tr[rows], y_tr[rows])
    feature, threshold = tools.root_split(model)
    root_features.append(feature)
    same = tools.agreement(tools.up_probability(model, X_va) >= 0.5, ref_pred)
    log.write(f"  sample {b + 1:2d}: {feature} <= {threshold:.4f} (same prediction as the full-data tree "
              f"on {same:.1%} of validation days)")
log.write(f"  distinct root features: {len(set(root_features))} of 10")

tools.plot_tree_depth(depth_rows, base_val, tools.mean(y_va))
log.write("\nSaved outputs/tree_params.json and figures/tree_depth.png")
