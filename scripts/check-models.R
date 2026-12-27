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
for (kind in c("binary","multi")) {
  train <- file.path("tests/fixtures/clinical",paste0(kind,".tsv"))
  for (held in c(TRUE,FALSE)) {
    invisible(createPrior(clinical(train), y = "outcome",var.cat = "cat", testFile = clinical(test),
                          predict = held, outputDir = paste0(ref,"/"),tag = kind))
    name <- paste0(if (held) "PriorProb_testData" else "PriorProb_",kind,".txt")
    run(exe,c("prior",train,file.path(rust,name),"--outcome","outcome","--categorical","cat",
              if (held) c("--test",test)))
  }
}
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
  for (i in seq_len(200)) {
    prior_case(i)
    predict_case(i)
  }
  run("python3",c("scripts/compare-output.py",ref,rust))
}
