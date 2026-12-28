"""Step 6: linear soft-margin SVM and RBF-kernel SVM. SVMs give scores, not probabilities,
so they are chosen by expanding-window CV accuracy and also reported with the hinge loss."""
import tools

log = tools.Log("step6_svm")

train, val = tools.load_train_val()
X_tr, y_tr = tools.get_xy(train)
X_va, y_va = tools.get_xy(val)
log.write(f"Always-UP accuracy on the CV check folds: {tools.always_up_cv_accuracy(y_tr):.4f}")

# linear SVM
log.write("\nLinear SVM, expanding-window CV accuracy:")
best_linear = None
for c in (0.001, 0.01, 0.1, 1):
    score = tools.cv_accuracy("svm", {"kernel": "linear", "C": c}, X_tr, y_tr)
    log.write(f"  C = {c:<6g}: {score:.4f}")
    if best_linear is None or score > best_linear["cv_acc"]:
        best_linear = {"C": c, "cv_acc": score}

# RBF SVM
c_values = [0.01, 0.1, 1, 10]
gammas = [0.001, 0.01, 0.1, 1]
log.write("\nRBF SVM, expanding-window CV accuracy (rows C, columns gamma):")
grid = []
best_rbf = None
for c in c_values:
    row = []
    for gamma in gammas:
        score = tools.cv_accuracy("svm", {"kernel": "rbf", "C": c, "gamma": gamma}, X_tr, y_tr)
        row.append(score)
        if best_rbf is None or score > best_rbf["cv_acc"]:
            best_rbf = {"C": c, "gamma": gamma, "cv_acc": score}
    grid.append(row)
    log.write(f"  C = {c:<5g}: " + "  ".join(f"{v:.4f}" for v in row))

linear_params = {"kernel": "linear", "C": best_linear["C"]}
rbf_params = {"kernel": "rbf", "C": best_rbf["C"], "gamma": best_rbf["gamma"]}
tools.save_params("svm_params", {"linear": linear_params, "rbf": rbf_params})

log.write("\nSelected models refitted on the training block:")
runs = (("Linear SVM", linear_params), ("RBF SVM", rbf_params),
        ("RBF SVM, C = 10, gamma = 1 (very flexible, for comparison)", {"kernel": "rbf", "C": 10, "gamma": 1}))
for label, params in runs:
    model = tools.train("svm", params, X_tr, y_tr)
    tr = tools.evaluate("svm", model, X_tr, y_tr)
    va = tools.evaluate("svm", model, X_va, y_va)
    sv = tools.svm_details(model, len(y_tr))
    log.write(f"  {label} {params}:")
    log.write(f"    train accuracy {tr['accuracy']:.4f}, validation accuracy {va['accuracy']:.4f}, "
              f"validation hinge {va['hinge']:.4f}, share predicted UP {va['share_pred_up']:.3f}")
    log.write(f"    support vectors {sv['support_vectors']} of {len(y_tr)} ({sv['share']:.1%}); "
              f"{sv['at_C']} have alpha = C (inside the margin or misclassified)")

tools.plot_svm_grid(grid, c_values, gammas)
log.write("\nSaved outputs/svm_params.json and figures/svm_grid.png")
