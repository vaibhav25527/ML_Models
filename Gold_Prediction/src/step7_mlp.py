"""Step 7: one-hidden-layer neural network written from scratch (class MLP in tools.py).
Size and lambda are chosen by expanding-window CV BCE."""
import tools

log = tools.Log("step7_mlp")

train, val = tools.load_train_val()
X_tr, y_tr = tools.get_xy(train)
X_va, y_va = tools.get_xy(val)
base_val = tools.constant_bce(y_va, tools.mean(y_tr))

log.write("Expanding-window CV BCE (learning rate 0.1, 500 epochs):")
best = None
for hidden in (4, 16, 64):
    line = f"  {hidden:2d} hidden units:"
    for lam in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1):
        params = {"hidden": hidden, "lam": lam, "lr": 0.1, "epochs": 500}
        score = tools.cv_bce("mlp", params, X_tr, y_tr)
        line += f"  lambda {lam:g}: {score:.5f}"
        if best is None or score < best["cv_bce"]:
            best = {"params": params, "cv_bce": score}
    log.write(line)
log.write(f"Selected: {best['params']} (CV BCE {best['cv_bce']:.5f})")
tools.save_params("mlp_params", best["params"])

selected = tools.mlp_curves(best["params"], X_tr, y_tr, X_va, y_va)
large = tools.mlp_curves({"hidden": 64, "lam": 0.0, "lr": 0.5, "epochs": 3000}, X_tr, y_tr, X_va, y_va)
for label, run in (("Selected network", selected), ("64 units, lambda 0, eta 0.5, 3000 epochs", large)):
    log.write(f"\n{label}: final train BCE {run['train'][-1]:.5f}, final validation BCE {run['val'][-1]:.5f}, "
              f"lowest validation BCE {run['best_val']:.5f} at epoch {run['best_epoch']}")
    log.write(f"  validation P(UP) between {run['p_min']:.3f} and {run['p_max']:.3f}; "
              f"share predicted UP {run['share_up']:.3f}")

label = f"{best['params']['hidden']} neurons, lambda {best['params']['lam']:g}"
tools.plot_mlp(selected, large, base_val, label)
log.write("\nSaved outputs/mlp_params.json and figures/mlp_curves.png")
