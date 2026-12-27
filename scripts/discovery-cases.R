# called by check-discovery.R --stress, each bit switches one part of the input
check_case <- function(index) {
  set.seed(750 + index)
  flag <- as.logical(intToBits(index))
  k <- sample(2:5, 1)
  groups <- sample(c("blue", "pearl", "beet red", "lilac", "amber"), k)
  classes <- rep(groups, sample(5:11, k, replace = TRUE))
  n <- length(classes)
  ids <- paste0("S-", sample(seq_len(n)))
  save <- function(x, path) write.table(x, path, sep = "\t", quote = FALSE, row.names = FALSE)
  save(data.frame(ID = ids, Group = classes), "groups.tsv")

  x <- paste0("ID", seq_len(sample(12:24, 1)) - 1L)
  y <- paste0("Y", seq_len(sample(6:12, 1)))
  if (flag[8]) y[1:3] <- x[1:3]
  assay <- function(features, path) {
    p <- length(features)
    vals <- exp(rnorm(p*n) + rep(as.numeric(factor(classes))/2, each = p))
    m <- matrix(round(vals, 5), p, dimnames = list(features, ids))
    if (flag[4]) {
      m[sample(length(m), floor(0.05 * length(m)))] <- NA
      if (flag[3]) m[2,5] <- 0
      # avoid an uninitialized distance in calEdist when the first pair is missing
      m[is.na(m[,"S-1"]) | m[,"S-1"] == 0, "S-1"] <- 1.25
    }
    save(data.frame(Name = features, m[,sample(n)], check.names = FALSE), path)
  }
  assay(x, "x.tsv")
  assay(y, "y.tsv")

  p <- matrix(runif(n*k, 0.1, 1), n, dimnames = list(NULL, groups))
  prior <- data.frame(ID = ids, p/rowSums(p), check.names = FALSE)
  if (index %% 5 == 0) prior <- prior[-which(ids != "S-1")[3],]
  if (index %% 19 == 0) prior[3,2] <- NA
  save(prior, "prior.tsv")

  network <- function(tab, path) {
    rows <- tab[sample(nrow(tab), floor(0.55 * nrow(tab))),]
    both <- rbind(data.frame(rows, dir = 1), data.frame(rows, dir = -1))
    dup <- rbind(both, both[1:2,])
    save(dup[sample(nrow(dup)),], path)
  }
  within <- expand.grid(A = x, B = x, stringsAsFactors = FALSE)
  if (!flag[7]) within <- within[within$A <= within$B,]
  if (!flag[9]) within <- within[within$A != within$B,]
  network(within, "within.tsv")
  network(expand.grid(A = x, B = y, stringsAsFactors = FALSE), "between.tsv")

  params <- c(DATA_X = "x.tsv", DATA_Y = "y.tsv", SUBTYPE_FILE = "groups.tsv",
              NETWORK_WITHIN = "within.tsv", NETWORK_BTW = "between.tsv", PRIOR_FILE = "prior.tsv",
              ANALYZE_Y = flag[1], USE_PRIOR = flag[2], LOG_TRANSFORM_X = flag[3], LOG_TRANSFORM_Y = flag[3],
              ZTRANS_X = !flag[6], ZTRANS_Y = !flag[6], KNN_IMPUTE = TRUE, KNN_K = sample(2:5,1),
              MAX_BLOCKSIZE = sample(3:13,1), MIN_OBS = 2, MIN_PROP = 0.45,
              CROSS_VALIDATION = !flag[5], CV_FOLD = sample(2:9,1), ENRICHMENT = FALSE)
  if (flag[5] || index %% 3 == 0) params <- c(params, MIN_THRES = sample(c(0,0.1,0.75,1.7,3,8), 1))
  writeLines(paste(names(params), params, sep = " = "), "iOmicsPASS/params")

  unlink(c(file.path(tempdir(), "iOmicsPASS_run"), "generated"), recursive = TRUE)
  invisible(capture.output(ref <- iOmicsPASS.R("params", plotCV = FALSE)))
  status <- system2(exe, c("run", "iOmicsPASS/params", "generated", "--seed", "42"), stdout = FALSE)
  if (status != 0) stop("rust failed for case ", index)
  files <- list.files(ref$tmpDir)
  bytes <- function(path) readBin(path, "raw", file.size(path))
  equal <- function(f) identical(bytes(file.path(ref$tmpDir, f)), bytes(file.path("generated", f)))
  if (!identical(files, list.files("generated")) || !all(vapply(files, equal, logical(1)))) {
    message("mismatch for case ", index)
    run("python3", c(file.path(root, "scripts/compare-output.py"), ref$tmpDir, "generated"))
    stop("different files")
  }
  length(files)
}
