"""Step 2: exploratory data analysis on the training and validation blocks only (the test block is not used)."""
import tools

log = tools.Log("step2_eda")

train, val = tools.load_train_val()
daily = tools.load_table("daily")
daily = daily[:val.index[-1]]
log.write(f"Training block:   {tools.block_info(train)}")
log.write(f"Validation block: {tools.block_info(val)}")

eda = tools.eda_numbers(train, val, daily)
log.write(f"\nDaily returns: mean {eda['ret_mean']:.3%}, std {eda['ret_std']:.2%}, "
          f"min {eda['ret_min']:.1%}, max {eda['ret_max']:.1%}")
log.write(f"Days beyond +/- 3 std: {eda['beyond_3std']:.1%} (a Gaussian would give 0.3%)")
log.write(f"Share of UP days per year: min {eda['year_min_value']:.1f}% ({eda['year_min']}), "
          f"max {eda['year_max_value']:.1f}% ({eda['year_max']})")
for name in ("train", "val"):
    log.write(f"{name:5s}: P(UP) {eda[name + '_up']:.3f}, P(UP | today UP) {eda[name + '_up_after_up']:.3f}, "
              f"P(UP | today DOWN) {eda[name + '_up_after_down']:.3f}")

log.write("\nFeature pairs with |correlation| > 0.8 (training block):")
for a, b, value in tools.correlated_pairs(train):
    log.write(f"  {a:12s} {b:12s} {value}")
log.write(f"Days whose Open is within 0.05% of the previous Close: {tools.open_equals_prev_close(daily):.1%} "
          f"(this is why ret_lag1 and body_pct are almost the same feature)")

tools.plot_data_overview(daily, train, val)
tools.plot_correlation(train)
log.write("\nFigures: data_overview.png, feature_correlation.png")
