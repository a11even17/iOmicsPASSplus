source("scripts/server-reference.R")
args <- commandArgs(TRUE)
exe <- normalizePath(if (length(args)) args[1] else "target/release/iomicspass", mustWork = TRUE)
work <- tempfile("summary-")
ref <- file.path(work, "r")
rust <- file.path(work, "rust")
dir.create(ref, recursive = TRUE)
dir.create(rust)
filtered_edges_applied <- reactive_fn("filtered_edges")
filtered_edges <- filtered_edges_applied

# return the values just before the server builds the html
output_fn <- function(name, value = NULL) {
  expr <- statement(server, "<-", call("$", quote(output), as.name(name)))[[2]]
  if (!is.null(value)) expr[[length(expr)]] <- value
  server_fn(expr)
}
hubs <- output_fn("net_hub_tbl")
edges <- output_fn("net_edge_tbl")
confusion <- output_fn("confusion_matrix_ui", quote(list(conf = conf, acc = acc)))
cv_error <- output_fn("thres_stats_ui", quote(cv_err_pct))

check <- function(tag, dir, base, threshold = NULL, group = NULL) {
  get_table <- function(name) {
    file <- file.path(dir, paste0(name, ".txt"))
    if (file.exists(file)) read(file)
  }
  rv$result <- list(EdgesSelected = get_table("EdgesSelected_minThres"),
                    SampleProbabilities = get_table("SampleClass_Probabilities"),
                    CVerrors = get_table("CVerrors"), minThres = base)
  input <<- list(thres_slider = threshold %||% base, apply_threshold = as.integer(!is.null(threshold)),
                 net_group_color = group)
  out <- file.path(ref, tag)
  dir.create(out)
  fe <- if (is.null(threshold)) rv$result$EdgesSelected else filtered_edges_applied()
  write(fe, file.path(out, "EdgesSelected.txt"))
  write(hubs(), file.path(out, "TopNodes.txt"))
  write(edges(), file.path(out, "TopEdges.txt"))
  cm <- confusion()
  write(data.frame(True = rownames(cm$conf), as.data.frame.matrix(cm$conf), check.names = FALSE),
        file.path(out, "ConfusionMatrix.txt"))
  cmd <- c("summarize", dir, file.path(rust, tag), "--min-thres", base,
           if (!is.null(threshold)) c("--threshold", threshold),
           if (!is.null(group)) c("--group", group))
  message <- system2(exe, shQuote(cmd), stdout = TRUE)
  stopifnot(is.null(attr(message, "status")),
            endsWith(message[1], paste0(" ", cm$acc, "% accuracy")))
  error <- cv_error()
  if (!is.na(error)) stopifnot(startsWith(message[2], paste0(error, "% CV error")))
}
small <- "tests/fixtures/discovery/expected"
check("all", small, 1.1)
check("average", small, 1.1, 2.6)
check("blue", small, 1.1, 1.5, "blue_sky")
check("empty", small, 1.1, 100, "amber")
run(file.path(R.home("bin"), "Rscript"), c("scripts/export-tulip.R", work))
full <- file.path(work, "full")
run(exe, c("run", file.path(work, "iOmicsPASS", "input_param_xy"), full))
check("tulip", full, 1.8)
check("tulip-filtered", full, 1.8, 2.6, "LIS")
run("python3", c("scripts/compare-output.py", ref, rust))
