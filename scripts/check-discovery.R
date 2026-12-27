# run from the repo root with Rcpp and BH installed
library(Rcpp)
args <- commandArgs(TRUE)
stress <- "--stress" %in% args
legacy <- "--legacy" %in% args
args <- args[!args %in% c("--stress", "--legacy")]
exe <- normalizePath(if (length(args)) args[1] else "target/release/iomicspass", mustWork = TRUE)
repeats <- if (length(args) >= 2) as.integer(args[2]) else 1L
stopifnot(repeats > 0)
root <- getwd()
work <- tempfile("discovery-")
dir.create(work)

run <- function(cmd, args) {
  status <- system2(cmd, shQuote(args))
  if (status != 0) stop(cmd, " failed with status ", status)
}

# pin only the seed in a disposable copy, the original shuffle uses the platform standard library
build <- function() {
  files <- list.files("src", pattern = "\\.(cpp|hpp)$", full.names = TRUE)
  stopifnot(all(file.copy(files, work)))
  setwd(work)
  on.exit(setwd(root))
  cpp <- readLines("globals.cpp")
  stopifnot(sum(grepl("mt19937 g(rd());", cpp, fixed = TRUE)) == 1)
  writeLines(sub("mt19937 g(rd());", "mt19937 g(42);", cpp, fixed = TRUE), "globals.cpp")
  include <- vapply(c("Rcpp","BH"), function(pkg) system.file("include", package = pkg, mustWork = TRUE), "")
  Sys.setenv(PKG_CPPFLAGS = paste0("-I", shQuote(include), collapse = " "))
  dll <- paste0("iOmicsPASSplus", .Platform$dynlib.ext)
  run(file.path(R.home("bin"), "R"), c("CMD", "SHLIB", "-o", dll, list.files(pattern = "\\.cpp$")))
  dyn.load(file.path(work, dll))
}
dll <- build()
assign("_iOmicsPASSplus_iOmicsPASS_core", getNativeSymbolInfo("_iOmicsPASSplus_iOmicsPASS_core", dll))
source("R/RcppExports.R")
source("R/Main.R")
# use the same working directory so even the absolute paths in the parameters have to match
run(exe, c("export-tulip", work))
stopifnot(file.rename(file.path(work, "iOmicsPASS"), file.path(work, "standalone-inputs")))
run(file.path(R.home("bin"), "Rscript"), c("scripts/export-tulip.R", work))
run("python3", c("scripts/compare-output.py", file.path(work, "iOmicsPASS"), file.path(work, "standalone-inputs")))

# compare the generated parameters as well as the analysis they drive
base <- file.path(normalizePath(work), "iOmicsPASS")
input <- function(name) file.path(base, "inputFiles", name)
for (tag in c("x", "xy", "cv")) {
  path <- file.path(work, paste0("params_", tag))
  run(exe, c("params", path, "--x", input("dataX.txt"), "--phenotype", input("subtypeF.txt"),
             "--within", input("network_Within.txt"), "--log", "true",
             if (tag != "x") c("--y", input("dataY.txt"), "--between", input("network_Between.txt"),
                               "--pathway", input("pathwayF.txt")),
             if (tag != "cv") c("--no-cv", "--min-thres", if (tag == "x") "2.4" else "1.8")))
  expected <- file.path(base, paste0("input_param_", tag))
  stopifnot(identical(readBin(path, "raw", file.size(path)), readBin(expected, "raw", file.size(expected))))
}

# numeric counts can come back from createInputParam in scientific notation
setwd(work)
createInputParam(data.X = input("dataX.txt"), phenotype = input("subtypeF.txt"),
                 within.net = input("network_Within.txt"), dir = "", Enrichment = FALSE,
                 max.block.impute = 1e6, bg.prop = 1/3, min.thres = 1e-6,
                 Cross.Validate = FALSE, tag = "numeric")
run(exe, c("params", "params_numeric", "--x", input("dataX.txt"), "--phenotype", input("subtypeF.txt"),
           "--within", input("network_Within.txt"), "--block-size", "1000000", "--bg-prop", "0.3333333333333333",
           "--no-cv", "--min-thres", "1e-6"))
stopifnot(identical(readLines("params_numeric"), readLines("iOmicsPASS/input_param_numeric")))
setwd(root)

params <- readLines("tests/fixtures/discovery/input_param")
params <- gsub("tests/fixtures/discovery", file.path(root,"tests/fixtures/discovery"), params, fixed = TRUE)
save_case <- function(tag, lines) writeLines(lines, file.path(work,"iOmicsPASS",paste0("input_param_",tag)))
save_case("small", params)
save_case("raw", sub("^(KNN_IMPUTE|ZTRANS_X|LOG_TRANSFORM_X) = true", "\\1 = false", params))
save_case("fallback", sub("USE_PRIOR = true","USE_PRIOR = false",
                      sub("MIN_THRES = 1.1","MIN_THRES = 999",sub("KNN_K = 2","KNN_K = 12",params))))
for (side in c("X","Y")) {
  save_case(paste0("z",side), c(sub("CROSS_VALIDATION = true","CROSS_VALIDATION = false",params),
    sub("DATA_X","DATA_Y",params[1]),sub("DATA_X","DATA_Z",params[1]),
    sub("NETWORK_WITHIN","NETWORK_BTW",grep("NETWORK_WITHIN",params,value = TRUE)),
    "ANALYZE_Y = true","ANALYZE_Z = true","LOG_TRANSFORM_Y = true","LOG_TRANSFORM_Z = true",
    paste("NORMALIZE_ZBY =",side)))
}
z <- file.path(work, "partial-z.tsv")
writeLines(sub("^G\t", "B\t", readLines("tests/fixtures/discovery/x.tsv")), z)
save_case("partial-z", c(sub("^(CROSS_VALIDATION|KNN_IMPUTE) = true","\\1 = false",params),
    paste("DATA_Z =",z),"ANALYZE_Z = true","LOG_TRANSFORM_Z = true","NORMALIZE_ZBY = X"))

# numeric ids lose padding in the data rows, while the measurement headers stay literal
numeric_ids <- function() {
  read <- function(name) read.delim(file.path("tests/fixtures/discovery", name), check.names = FALSE)
  write <- function(x, name) write.table(x, file.path(work, name), sep = "\t", quote = FALSE, row.names = FALSE)
  x <- read("x.tsv")
  groups <- read("groups.tsv")
  net <- read("network.tsv")
  pathways <- read("pathways.tsv")
  prior <- read("prior.tsv")
  samples <- function(ids) sprintf("%04d", match(ids, groups[[1]]))
  features <- function(ids) sprintf("%06d", match(ids, x[[1]]))
  colnames(x)[-1] <- as.character(match(colnames(x)[-1], groups[[1]]))
  prior[[1]] <- samples(prior[[1]])
  groups[[1]] <- samples(groups[[1]])
  groups[[2]] <- sprintf("%02d", match(groups[[2]], names(prior)[-1]))
  colnames(prior)[-1] <- as.character(seq_len(ncol(prior) - 1))
  net[[1]] <- features(net[[1]])
  net[[2]] <- features(net[[2]])
  pathways[[1]] <- features(pathways[[1]])
  x[[1]] <- features(x[[1]])
  write(x, "x.tsv")
  write(groups, "groups.tsv")
  write(net, "network.tsv")
  write(pathways, "pathways.tsv")
  write(prior, "prior.tsv")
  save_case("ids", sub(file.path(root, "tests/fixtures/discovery/"), "", params, fixed = TRUE))
}
numeric_ids()

compare <- function(tag) {
  setwd(work)
  on.exit(setwd(root))
  name <- paste0("input_param_",tag)
  output <- file.path(work,tag)
  timings <- matrix(0, repeats, 2)
  for (i in seq_len(repeats)) {
    # the wrapper reuses its temp directory between runs
    unlink(file.path(tempdir(),"iOmicsPASS_run"), recursive = TRUE)
    timings[i,1] <- system.time(result <- iOmicsPASS.R(name,plotCV = FALSE))[["elapsed"]]
    timings[i,2] <- system.time(run(exe, c("run",file.path("iOmicsPASS",name),output,"--seed","42")))[["elapsed"]]
    run("python3", c(file.path(root,"scripts/compare-output.py"),result$tmpDir,output))
  }
  cat(sprintf("%s median over %d, Rcpp %.4f s, Rust %.4f s\n", tag,repeats,median(timings[,1]),median(timings[,2])))
}
for (tag in c("x","xy","cv","small","raw","fallback","zX","zY","partial-z","numeric","ids")) compare(tag)

if (legacy) source("scripts/legacy-cases.R")

if (stress) {
  source("scripts/discovery-cases.R")
  setwd(work)
  counts <- vapply(0:511, check_case, integer(1))
  cat(sum(counts), "tables match exactly across", length(counts), "generated cases\n")
}
