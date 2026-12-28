"""Runs the whole project in order: python3 src/run_all.py  (about 6 minutes on one CPU core)."""
import tools

tools.run_steps(["step1_preprocess.py", "step2_eda.py", "step3_logistic.py", "step4_trees.py",
                 "step5_ensembles.py", "step6_svm.py", "step7_mlp.py", "step8_final_test.py"])
