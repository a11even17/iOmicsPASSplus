# called by check-network.R --stress, keep each draw reproducible on its own
network_case <- function(i, precise = FALSE) {
  set.seed(42000 + i)
  flags <- as.logical(intToBits(i))
  n <- sample(20:60, 1)
  layers <- sample(1:3, 1)
  # the last third has more features than samples to exercise the covariance repairs
  p <- if (i <= 64) sample(7:12, 1) else n + sample(1:7, 1)
  layer <- sample(rep(seq_len(layers), length.out = p))
  ids <- paste0("ID", sample(n))
  values <- matrix(rnorm(p * n, .6, .85) + rep(rnorm(n, 0, .42), each = p), p, n,
                   dimnames = list(paste0("feature", seq_len(p)), ids))
  # the original zero check doesn't accept missing values before taking logs
  logdata <- flags[1] && !flags[2]
  if (logdata) values <- exp(values)
  if (flags[2]) values[sample(length(values), floor(.035 * length(values)))] <- NA
  detect <- i %% 13 == 0
  if (detect) values[1:2, 1] <- if (logdata) 1e20 else 100
  if (precise) values[] <- sprintf("%.17g", values)
  inputs <- lapply(seq_len(layers), function(j) values[layer == j, sample(n), drop = FALSE])
  names(inputs) <- c("Protein", "RNA", "Other")[seq_len(layers)]
  lambda <- if (flags[3]) NULL else sample(c(.05, .17, .22), 1)
  # pairwise correlations with gaps can be indefinite, use a stronger grid for wide fits
  wide_gaps <- p > n && flags[2] && flags[4]
  grid <- if (is.null(lambda) && (flags[5] || wide_gaps)) c(.7, .5, .41, .3, .28, .15)
  criterion <- c("AIC", "BIC", "eBIC", "CV")[1 + i %% 4]
  tag <- paste0(if (precise) "precise-" else "generated-", i)
  check(tag, inputs, lambda = lambda, grid = grid, correlation = flags[4],
        standard = !flags[6], logdata = logdata, detect = detect, criterion = criterion)
}
