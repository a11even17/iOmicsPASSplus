# run from the repo root, add --large for the full tulip fits or --stress for generated cases
suppressPackageStartupMessages({
  library(huge)
  library(corpcor)
  library(pracma)
  library(RColorBrewer)
})
source("R/Main.R")
source("R/Functions.R")
args <- commandArgs(TRUE)
large <- "--large" %in% args
stress <- "--stress" %in% args
args <- setdiff(args, c("--large", "--stress"))
exe <- normalizePath(if (length(args)) args[1] else "target/release/iomicspass", mustWork = TRUE)
compare <- normalizePath("scripts/compare-output.py")
work <- tempfile("network-")
dir.create(work)
run <- function(cmd, args) stopifnot(system2(cmd, shQuote(args)) == 0)
run(file.path(R.home("bin"),"Rscript"), c("scripts/export-tulip.R",work))
read <- function(path) as.matrix(read.delim(path, row.names = 1, check.names = FALSE))
write <- function(x, path) write.table(x, path, sep = "\t", row.names = FALSE, quote = FALSE)
x <- read(file.path(work, "iOmicsPASS/inputFiles/dataX.txt"))
y <- read(file.path(work, "iOmicsPASS/inputFiles/dataY.txt"))
small <- list(Protein = x[1:4,], miRNA = y[1:3,])
prior <- read.delim("tests/fixtures/network/prior.tsv")

check <- function(tag, inputs, lambda = 0.2, grid = NULL, correlation = FALSE,
                  standard = TRUE, logdata = TRUE, network = NULL, detect = FALSE, criterion = "CV") {
  cat("\ncase", tag, "\n")
  path <- file.path(work, tag)
  dir.create(file.path(path,"iOmicsPASS/inputFiles"), recursive = TRUE)
  old <- setwd(path)
  on.exit(setwd(old))
  flags <- c("network","rust","--no-plots","--names",paste(names(inputs),collapse=","),"--criterion",criterion)
  for (i in seq_along(inputs)) {
    file <- paste0(LETTERS[23+i],".tsv")
    write(data.frame(Feature=rownames(inputs[[i]]), inputs[[i]], check.names=FALSE),file)
    inputs[[i]] <- read(file)
    flags <- c(flags, paste0("--",letters[23+i]), file)
  }
  if (!logdata) flags <- c(flags, "--no-log")
  if (!standard) flags <- c(flags, "--no-standardize")
  if (!detect) flags <- c(flags, "--no-outliers")
  if (correlation) flags <- c(flags, "--correlation")
  if (is.null(lambda)) {
    flags <- c(flags, "--folds", "3", if (is.null(grid)) c("--num-lambda", "6") else c("--lambdas",paste(grid,collapse=",")))
  } else {
    flags <- c(flags, "--lambda",lambda)
  }
  reference <- NetDeconvolute
  if (!is.null(network)) {
    write(network, "prior.tsv")
    flags <- c(flags, "--prior-network", "prior.tsv")
    # the r helper deduplicates rows of a square matrix and the overlap message orders data frames
    # bypass just those two errors in a local environment and keep the original scoring and thresholding
    scope <- new.env(parent = environment(NetDeconvolute))
    scope$reduceRedundancy <- function(a) if (is.matrix(a)) a else reduceRedundancy(a)
    scope$Network2Adj <- Network2Adj
    environment(scope$Network2Adj) <- scope
    scope$checkOverlaps <- function(...) invisible(NULL)
    environment(reference) <- scope
  }
  start <- proc.time()[3]
  messages <- capture.output(reference(inputs, option = if (is.null(network)) 1 else 2, NetworkFile = network,
            Calibration = is.null(lambda), optLambda = lambda, lambda.vec = grid,
            numLambda = 6, numFolds = 3, criterion = criterion, useCorrelation = correlation,
            standardization = standard, log.transform = logdata, detectOutliers = detect,
            toSkipPCA = !detect, Plot.PCA = FALSE, Plot.Covariance = FALSE, Plot.modelSelect = FALSE))
  mid <- proc.time()[3]
  result <- system2(exe, shQuote(flags), stdout = TRUE)
  end <- proc.time()[3]
  stopifnot(is.null(attr(result, "status")))
  cat(result, sep = "\n")
  if (is.null(lambda)) {
    choice <- strsplit(grep(" selected lambda ", result, value = TRUE), " selected lambda ", fixed = TRUE)[[1]]
    picked <- paste0("Using ", choice[1], " as the model selection criterion, we pick lambda = ", round(as.numeric(choice[2]), 3), " as")
    if (!any(grepl(picked, messages, fixed = TRUE))) {
      stop("model selection differs, R printed ", grep("we pick lambda", messages, value = TRUE), ", Rust picked ", paste(choice, collapse = " "))
    }
  }
  cat(sprintf("%s, R %.3fs, Rust %.3fs\n", tag, mid-start, end-mid))
  run("python3", c(compare, "Output", "rust", "--text-only"))
}

check("fixed",small)
check("calibrate",small,lambda = NULL)
check("grid",small,lambda = NULL,grid = c(.6,.4,.25,.15,.1))
check("correlation",small,lambda = NULL,correlation = TRUE)
check("hybrid",small,network = prior)
check("three",list(Protein=x[1:3,],miRNA=y[1:3,17:1],Other=x[4:5,]),standard = FALSE)
missing <- lapply(small,log)
missing[[1]][1,1:2] <- NA
missing[[2]][2,3:4] <- NA
check("missing",missing,logdata = FALSE)
check("one",small[1])
# keep the same integer input as the standalone regression in tests/network.rs
singular <- outer(1:33, 1:17, function(i, j) (i*7 + i*j*13 + j*j*5 + j*17) %% 47 + 1)
dimnames(singular) <- list(paste0("F", 1:33), paste0("S", 1:17))
check("singular", list(Protein = singular), lambda = NULL, standard = FALSE, logdata = FALSE)
# bypass write.table's 15 digit formatting so the original input reaches both readers
precise <- matrix(sprintf("%.17g", sqrt(singular)/7), nrow(singular), dimnames = dimnames(singular))
check("full-precision", list(Protein = precise), logdata = FALSE)
set.seed(7401)
outlier <- matrix(rnorm(8*50),nrow = 8,dimnames = list(paste0("f",1:8),paste0("s",1:50)))
outlier[,42] <- 80
check("outlier",list(First = outlier[1:4,],Second = outlier[5:8,]),lambda = .00025,logdata = FALSE, detect = TRUE)
check("tulip-correlation",list(Protein=x,miRNA=y),correlation = TRUE)
if (large) {
  check("singular-calibration",list(Protein=x[1:60,],miRNA=y[1:30,]),lambda = NULL)
  check("tulip-covariance",list(Protein=x,miRNA=y))
  check("tulip-calibration",list(Protein=x,miRNA=y),lambda = NULL)
  # use the same layer codes as the discovery input files
  edges <- function(file, second) {
    tab <- read.delim(file.path(work, "iOmicsPASS/inputFiles", file))
    data.frame(a = tab[[1]], b = tab[[2]], sign = tab[[3]], aa = "X", bb = second)
  }
  both <- rbind(edges("network_Within.txt", "X"), edges("network_Between.txt", "Y"))
  check("tulip-hybrid",list(Protein=x,miRNA=y),network = both)
}

if (stress) {
  source("scripts/network-cases.R")
  for (precise in c(FALSE, TRUE)) {
    for (i in seq_len(96)) network_case(i, precise)
  }
}
