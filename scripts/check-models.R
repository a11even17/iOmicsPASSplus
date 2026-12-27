# compare the same serialized inputs on both sides, including the held-out rows
library(nnet)
source("R/Main.R")
source("R/Functions.R")
args <- commandArgs(TRUE)
stress <- "--stress" %in% args
args <- args[args != "--stress"]
exe <- normalizePath(if (length(args)) args[1] else "target/release/iomicspass", mustWork = TRUE)
work <- tempfile("models-")
ref <- file.path(work,"r")
rust <- file.path(work,"rust")
dir.create(ref, recursive = TRUE)
dir.create(rust)
run <- function(cmd, args) stopifnot(system2(cmd,shQuote(args)) == 0)
read <- function(path) read.delim(path, check.names = FALSE, as.is = TRUE)
write <- function(x, path) write.table(x, path, sep = "\t", row.names = FALSE, quote = FALSE)
clinical <- function(path) {
  x <- read(path)
  row.names(x) <- x[[1]]
  x[,-1,drop = FALSE]
}
run(file.path(R.home("bin"),"Rscript"),c("scripts/export-tulip.R", work))
base <- file.path(work,"iOmicsPASS","inputFiles")
train <- file.path(base,"clinical.tsv")
invisible(createPrior(clinical(train), y = "Group", outputDir = paste0(ref,"/")))
run(exe,c("prior",train,file.path(rust,"PriorProb.txt")))
test <- "tests/fixtures/clinical/test.tsv"
single <- file.path(work, "single.tsv")
write(read(test)[1,, drop = FALSE], single)
prior <- function(tag, train, held = NULL) {
  invisible(createPrior(clinical(train), y = "outcome", var.cat = "cat",
                        testFile = if (!is.null(held)) clinical(held), predict = !is.null(held),
                        outputDir = paste0(ref, "/"), tag = tag))
  name <- paste0(if (is.null(held)) "PriorProb_" else "PriorProb_testData", tag, ".txt")
  run(exe, c("prior", train, file.path(rust, name), "--outcome", "outcome", "--categorical", "cat",
             if (!is.null(held)) c("--test", held)))
}
for (kind in c("binary", "multi")) {
  train <- file.path("tests/fixtures/clinical", paste0(kind, ".tsv"))
  prior(kind, train)
  prior(kind, train, test)
  prior(paste0(kind, "-single"), train, single)
  d <- read(train)
  d$outcome[7] <- NA
  missing <- file.path(work, "missing.tsv")
  write(d, missing)
  prior(paste0(kind, "-missing"), missing)
  prior(paste0(kind, "-missing"), missing, test)
}
d <- read("tests/fixtures/clinical/binary.tsv")
d$ID <- sprintf("%04d", seq_len(nrow(d)))
for (kind in c("logical", "integer")) {
  labels <- if (kind == "logical") c("F", "T") else c("0", "100000")
  typed <- d
  typed$outcome <- labels[as.integer(factor(d$outcome))]
  path <- file.path(work, paste0(kind, ".tsv"))
  write(typed, path)
  prior(kind, path)
}
d <- read("tests/fixtures/clinical/multi.tsv")
d$a[d$outcome == "mid"] <- NA
write(d, missing)
prior("empty-level", missing)
prior("empty-level", missing, test)
run(exe,c("run",file.path(work,"iOmicsPASS","input_param_xy"),file.path(work,"model")))
parameters <- file.path(work,"model","PredictiveEdges_Parameters.txt")
raw <- file.path(base,"raw_features.tsv")
set.seed(22)
six <- file.path(work,"six.tsv")
write(read(raw)[,c("Feature",sample(read(file.path(base,"clinical.tsv"))$ID,6))],six)
for (tag in c("raw","log","prior","six","unscaled","partial")) {
  path <- if (tag %in% c("six","unscaled")) six else raw
  d <- read(path)
  if (tag == "partial") {
    d <- d[-seq_len(12),]
    path <- file.path(work,"partial.tsv")
    write(d,path)
  }
  if (tag != "raw") d[,-1] <- log2(d[,-1])
  name <- paste0(tag,".tsv")
  expected <- Predict.iOmicsPASS(read(parameters),d,standardize = tag != "unscaled",
                                usePrior = tag == "prior",prior = read(file.path(ref,"PriorProb.txt")))
  write(expected,file.path(ref,name))
  run(exe,c("predict",parameters,path,file.path(rust,name),if (tag != "raw") "--log2",
            if (tag == "prior") c("--prior",file.path(rust,"PriorProb.txt")),if (tag == "unscaled") "--no-standardize"))
}
run("python3",c("scripts/compare-output.py",ref,rust))

if (stress) {
  source("scripts/model-cases.R")
  for (precise in c(FALSE, TRUE)) {
    for (i in seq_len(200)) {
      prior_case(i, precise)
      predict_case(i, precise)
    }
  }
  run("python3",c("scripts/compare-output.py",ref,rust))
}
