# run from check-discovery.R with --legacy, compile the pre-rcpp program in its own folder
check_legacy <- function() {
  dir <- file.path(work, "standalone")
  dir.create(dir)
  files <- list.files("iOmicsPASS/src", pattern = "\\.(cpp|hpp)$", full.names = TRUE)
  stopifnot(all(file.copy(files, dir)))
  setwd(dir)
  on.exit(setwd(root))
  cpp <- readLines("globals.cpp")
  stopifnot(sum(grepl("mt19937 g(rd());", cpp, fixed = TRUE)) == 1L)
  writeLines(sub("mt19937 g(rd());", "mt19937 g(42);", cpp, fixed = TRUE), "globals.cpp")
  include <- system.file("include", package = "BH", mustWork = TRUE)
  run("c++", c("-O3", "-std=c++17", "-D_LIBCPP_ENABLE_CXX17_REMOVED_BINDERS",
               "-Wno-deprecated-declarations", paste0("-I", include),
               list.files(pattern = "\\.cpp$"), "-o", "standalone"))

  check <- function(tag, settings) {
    ref <- file.path(dir, tag, "cpp")
    rust <- file.path(dir, tag, "rust")
    path <- file.path(dir, tag, "params")
    dir.create(ref, recursive = TRUE)
    writeLines(settings, path)
    log <- file.path(dir, tag, "log")
    rc <- system2("./standalone", shQuote(c(path, paste0(ref, "/"))), stdout = log, stderr = log)
    if (rc != 0) stop(tag, " failed in the standalone program\n", paste(tail(readLines(log)),collapse = "\n"))
    run(exe, c("run", path, rust, "--legacy", "--seed", "42"))
    run("python3", c(file.path(root, "scripts/compare-output.py"), ref, rust))
    length(list.files(ref))
  }
  config <- function(tag) readLines(file.path(base, paste0("input_param_", tag)))
  tags <- c("x", "xy", "cv", "raw")
  counts <- vapply(tags, function(t) check(t, config(t)), integer(1))
  # the standalone enrichment code dereferences an empty vector in the small knn and z cases
  for (tag in c("small", "raw", "fallback", "zX", "zY", "partial-z")) {
    x <- sub("ENRICHMENT = true", "ENRICHMENT = false", config(tag))
    counts <- c(counts, check(paste0(tag, "-no-enrichment"), sub("ZTRANS_", "Z_TRANSFORM_", x)))
  }
  counts <- c(counts, check("log-default", grep("^LOG_TRANSFORM_", config("x"), invert = TRUE, value = TRUE)))
  cat(sum(counts), "tables match exactly across", length(counts), "legacy runs\n")
}
check_legacy()
