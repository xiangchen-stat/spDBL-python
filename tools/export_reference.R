# SPDX-License-Identifier: MIT
# R_LIBS=/path/to/pinned/library Rscript tools/export_reference.R
library(spDBL)
stopifnot(as.character(packageVersion("spDBL")) == "1.2.1")
library(jsonlite)
x <- cbind(c(0, 0.21, 0.5, 0.75, 1), c(1, 0.6, 0.1, 0.4, 0.8))
xn <- matrix(c(0.44, 0.33), 1)
response <- function(X) lapply(1:3, function(t)
  outer(X[,1], 1:6, function(a, s) sin(t * a + s / 3)) + outer(X[,2], 1:6, "*") / 10)
y <- response(x)
yn <- response(xn)
fixture <- list(x = x, xn = xn, y = y, yn = yn)
for (cov in c("iw", "sigma2R")) {
  em <- emulator_learn(x, y, 3, 2, covariance = cov, seed = 9)
  ff <- em$para_ffbs$ff
  bs <- em$para_ffbs$bs
  pred <- predict(em, xn, dt_pde_test = yn, interval = "prediction")
  fixture[[cov]] <- list(design = unname(em$setup$F_ls), blocks = unname(em$setup$Y),
    filtered_mean = lapply(ff[1:9], "[[", "mt") |> unname(),
    filtered_cov = lapply(ff[1:9], "[[", "Mt") |> unname(),
    shape = ff[[9]]$nt, scale = ff[[9]]$Dt,
    smooth = lapply(1:9, function(e) bs$st[,,e]),
    smooth_cov = lapply(1:9, function(e) bs$St[,,e]),
    pred = unname(pred$mean), lower = unname(pred$lower), sd = unname(pred$sd))
}
cal <- calibration_prepare(em, c(0,0), c(1,1))
fixture$gp <- list(rows = unname(spDBL:::predict_offline_ar2(cal$predictor, xn)$F),
  theta = lapply(1:9, function(e) spDBL:::.cal_theta(cal, e)[,,1]),
  sigma2 = cal$posterior$sigma2[1])
z <- matrix(seq(.1, .6, length.out = 6), 3, 2)
sites <- c(5L, 1L)
data <- spDBL:::make_stan_calibration_data(cal, 1, z, diag(6), sites)
fixture$gp$design_covariance <- lapply(1:3, function(t) data$design_covariance[t,,])
fixture$gp$z <- z
fixture$gp$log_density <- spDBL:::calibration_marginal_log_density(as.numeric(xn),
  rep(15,4), cal, 1, z, diag(6), locations = sites)
write_json(fixture, "tests/fixtures/rectangular.json", digits = NA, auto_unbox = FALSE)
# Write every prediction so the full comparison also checks site and time ordering.
d <- dt_emulation
fit <- emulator_learn(d$pde_para_train, d$dt_pde_train, 10, 10, seed = 1)
pred <- emulator_predict(fit, d$pde_para_test, dt_pde_test = d$dt_pde_test)
con <- gzfile("tests/fixtures/emulation-predictions.bin.gz", "wb")
writeBin(as.numeric(unlist(pred)), con, size = 8, endian = "little")
close(con)
