"""Step 1: check the raw one-minute data, build daily rows, the target and the 17 features."""
import tools

log = tools.Log("step1_preprocess")

raw = tools.read_raw()
checks = tools.raw_checks(raw)
log.write(f"Raw rows: {checks['rows']:,} ({checks['first']} to {checks['last']})")
log.write(f"Missing values: {checks['missing']}, duplicate timestamps: {checks['duplicates']}, "
          f"non-positive prices: {checks['non_positive']}, invalid price rows: {checks['invalid_rows']}")

daily, n_partial = tools.make_daily(raw)
log.write(f"Daily rows kept: {len(daily):,} (removed {n_partial} days with < {tools.MIN_MINUTES} minutes "
          f"and the cut-off last day)")

table = tools.make_model_table(daily)
log.write(f"Model rows: {len(table):,} with {len(tools.FEATURES)} features "
          f"(the first 49 days are used up by the 50-day average; the last day has no next day)")

tools.save_table(daily, "daily")
tools.save_table(table, "model_table")
log.write("Saved outputs/daily.csv and outputs/model_table.csv")
