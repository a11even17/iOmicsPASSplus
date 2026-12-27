# called by check-models.R --stress, both implementations read the same serialized inputs
# write.table stops at 15 significant digits, keep a second copy of each case with the full double
write_input <- function(x, path, precise) {
  if (precise) x[] <- lapply(x, function(v) if (is.numeric(v)) sprintf("%.17g", v) else v)
  write(x, path)
}

prior_case <- function(i, precise = FALSE) {
  set.seed(42 + i)
  k <- c(2, 2, 3, 4, 5)[1 + i %% 5]
  n <- sample(30:100, 1)
  groups <- sample(c("blue", "yellow ochre", "lime", "red", "pink"), k)
  d <- data.frame(ID = paste0("p", seq_len(n)), X1 = rnorm(n),
                  Group = sample(rep(groups, length.out = n)), X2 = round(rnorm(n), 6),
                  cat = sample(1:3, n, replace = TRUE), Sex = sample(c("Male", "Female"), n, replace = TRUE))
  if (i %% 11 == 0) d$x3 <- d$X2
  if (i %% 4 == 0) d$X2[c(2, 9, 13)] <- NA
  if (i %% 7 == 0) d$X1 <- round(d$X1 * 20 + 120, 1)
  if (i %% 13 == 0) d$Sex <- sample(c("M", "f"), n, replace = TRUE)
  if (i %% 19 == 0) d$Group <- as.numeric(factor(d$Group))
  test <- d[1:15, sample(which(names(d) != "Group" & names(d) != "ID"))]
  train <- file.path(work, "clinical")
  path <- file.path(work, "held")
  write_input(d, train, precise)
  write_input(data.frame(ID = paste0("t", 1:15), test), path, precise)
  held <- i %% 2 == 1
  tag <- paste0(if (precise) "precise" else "stress", i)
  invisible(capture.output(createPrior(clinical(train), "Group", "cat", testFile = clinical(path),
                                       predict = held, outputDir = paste0(ref, "/"), tag = tag)))
  name <- paste0(if (held) "PriorProb_testData" else "PriorProb_", tag, ".txt")
  run(exe, c("prior", train, file.path(rust, name), "--categorical", "cat", if (held) c("--test", path)))
}

predict_case <- function(i, precise = FALSE) {
  set.seed(1802 + i)
  n <- sample(3:40, 1)
  p <- sample(15:90, 1)
  k <- sample(2:5, 1)
  features <- paste0("f", seq_len(p))
  ids <- paste0("s", sample(n))
  groups <- sample(c("beet_red", "kale", "celery", "apple", "pear"), k)
  data <- matrix(round(exp(rnorm(n*p)), 6), p, n, dimnames = list(features, ids))
  if (i %% 2 == 0) data[sample(length(data), floor(.03 * length(data)))] <- NA
  if (i %% 6 == 0) data[1,] <- 1.1
  m <- data.frame(feature = features, data)
  if (i %% 4 == 0) m <- m[-c(3, 6),]
  e <- sample(5:120, 1)
  centers <- matrix(round(rnorm(e*k),5), e, k, dimnames = list(NULL, paste0(groups, "_Xikbar")))
  model <- data.frame(GeneA = sample(features,e,replace = TRUE), GeneB = sample(features,e,replace = TRUE),
                      InteractionType = "WITHIN", Sign = sample(c(1,-1),e,replace = TRUE),
                      Si = runif(e, .5, 1.5), So = .8, centers)
  priors <- matrix(runif(n*k), n, k, dimnames = list(NULL, sample(groups)))
  if (i %% 7 == 0) priors[2,1] <- 0
  prior <- file.path(work, "prior")
  params <- file.path(work, "model.tsv")
  data <- file.path(work, "measurements")
  write_input(data.frame(ID = sample(ids), priors/rowSums(priors)), prior, precise)
  write_input(model, params, precise)
  write_input(m, data, precise)
  log <- i %% 3 == 0
  standardize <- i %% 5 != 0
  clinical <- i %% 2 == 0
  d <- read(data)
  if (log) d[,-1] <- log2(d[,-1])
  invisible(capture.output(result <- Predict.iOmicsPASS(read(params), d, standardize = standardize,
                                                        usePrior = clinical, prior = read(prior), prop = .5)))
  name <- paste0(if (precise) "precise-predictions-" else "predictions-", i, ".tsv")
  write(result, file.path(ref, name))
  run(exe, c("predict", params, data, file.path(rust, name), "--prop", ".5",
             if (clinical) c("--prior", prior), if (log) "--log2", if (!standardize) "--no-standardize"))
}
