# SPDX-License-Identifier: MIT
# Export shared emulator draws for a cross-language comparison on the full dataset.
library(spDBL)
stopifnot(as.character(packageVersion("spDBL")) == "1.2.1")
out <- commandArgs(trailingOnly = TRUE)[1L]
save_doubles <- function(x, name) {
  writeBin(as.double(unlist(x, use.names = FALSE)), file.path(out, name), endian = "little")
}
d <- dt_calibration
em <- emulator_learn(d$training$input, d$training$responses, d$Nx, d$Ny,
                     covariance = "sigma2R", episode_window = 2, nsam = 20, seed = 1)
cal <- calibration_prepare(em, d$lower, d$upper)
save_doubles(lapply(seq_len(cal$E), function(e) spDBL:::.cal_theta(cal, e)), "theta")
save_doubles(cal$posterior$sigma2, "sigma2")
p <- predict(cal, d$validation$input, interval = "prediction")
save_doubles(p$mean, "mean")
save_doubles(p$sd, "sd")
validation <- calibration_validate(cal, d$validation$input, d$validation$responses)
save_doubles(validation$field$rmse_known_design, "known_rmse")
# Compare differences to cancel additive normalization constants in Stan's log density.
points <- rbind(c(.5, .5, .5), c(.45, .55, .53))
precision <- rep(15, cal$T + 1L)
lp <- apply(points, 1, function(point) spDBL:::calibration_marginal_log_density(
  point, precision, cal, 1L, d$field$z, d$field$U))
save_doubles(points, "unit_inputs")
save_doubles(lp, "log_density")
