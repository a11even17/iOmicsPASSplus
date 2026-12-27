source("scripts/server-reference.R")
args <- commandArgs(TRUE)
exe <- normalizePath(if (length(args)) args[1] else "target/release/iomicspass", mustWork = TRUE)
work <- tempfile("enrichment-")
ref <- file.path(work, "r")
rust <- file.path(work, "rust")
dir.create(ref, recursive = TRUE)
dir.create(rust)
.hgnc_all <- unique(readRDS("inst/extdata/hgnc_genes.rds")$symbol)
.hgnc_protein_product <- readRDS("inst/extdata/hgnc_protein_product.rds")
bubble_dims <- eval(statement(server, "<-", as.name(".bubble_dims")))
gene <- reactive_fn("gene_pathway_data")
network <- reactive_fn("pathway_data")
compute <- server_fn(statement(server, "observeEvent", quote(input$run_net_enrich)))
custom <- server_fn(statement(server, "observeEvent", quote(input$bg_genes_file)))

check <- function(name, mode, group, correction = "BH", direction = "both", layer = "X",
                  bg = "data", class = "ALL", minbg = 2, pcut = 1, fdr = 1, file = NULL) {
  input <<- list(gene_enrich_group = group, gene_enrich_dir = direction,
                 gene_enrich_correct = correction, gene_enrich_class = class,
                 gene_enrich_data = layer, gene_enrich_bg = bg, gene_enrich_minbg = minbg,
                 gene_enrich_pval = pcut, gene_enrich_fdr = fdr, bg_genes_file = list(datapath = file),
                 pathway_class = group, pathway_dir = direction, pathway_pval = pcut,
                 pathway_fdr = fdr, net_enrich_correct = correction)
  if (!is.null(file)) custom()
  rv$net_enrich_result <- NULL
  if (mode == "network") compute()
  if (mode == "discovery") {
    saved <- function(dir) setNames(list(read(file.path(results, paste0(group, "_Enrichment_", dir, ".txt")))), group)
    rv$result$Enrichment_up <- saved("up")
    rv$result$Enrichment_down <- saved("down")
  }
  expected <- if (mode == "gene") gene() else network()
  filename <- paste0(name, ".tsv")
  write(expected %||% data.frame(), file.path(ref, filename))
  plot <- file.path(work, "report.png")
  run(exe, c("enrich", mode, results, file.path(rust, filename), "--params", params, "--plot", plot,
             "--group", group, "--direction", direction, "--correction", correction,
             "--p-value", pcut, "--fdr", fdr,
             if (mode == "gene") c("--layer", layer, "--class", class, "--min-genes", minbg,
               if (is.null(file)) c("--background", bg) else c("--custom-background", file))))
  # png stores the dimensions as big-endian integers at offset 16
  dims <- bubble_dims(expected)
  size <- readBin(readBin(plot, "raw", 24)[17:24], "integer", 2, endian = "big")
  stopifnot(identical(size, c(dims$width, dims$height)))
}

data <- "tests/fixtures/discovery"
params <- file.path(data, "input_param")
results <- file.path(data, "expected")
rv$result <- list(EdgesSelected = read(file.path(results, "EdgesSelected_minThres.txt")))
rv$pathway <- read(file.path(data, "pathways.tsv"))
rv$within_net <- read(file.path(data, "network.tsv"))
rv$data_X <- read(file.path(data, "x.tsv"))
corrections <- c("none", "BH", "bonferroni")
if (requireNamespace("qvalue", quietly = TRUE)) corrections <- c(corrections, "qvalue")
for (mode in c("gene", "network", "discovery")) {
  for (method in corrections) check(paste(mode, method, sep = "-"), mode, "amber", method)
}
check("none-pass", "network", "blue_sky", pcut = 0, fdr = 0)
check("none-tested", "gene", "red", minbg = 1000)
check("pathway", "gene", "red", bg = "pathway", direction = "down")
check("single-class", "gene", "amber", class = "P1", direction = "up")
genes <- file.path(work, "custom.txt")
writeLines(c("", "B", " C ", "F", "F", "E", "G", "ID0", "other"), genes)
check("custom", "gene", "amber", bg = "custom", file = genes)
check("custom-table", "gene", "amber", bg = "custom", file = file.path(data, "x.tsv"))

if ("--large" %in% args) {
  run(file.path(R.home("bin"), "Rscript"), c("scripts/export-tulip.R", work))
  data <- file.path(work, "iOmicsPASS", "inputFiles")
  params <- file.path(work, "iOmicsPASS", "input_param_xy")
  results <- file.path(work, "model")
  run(exe, c("run", params, results))
  rv$result <- list(EdgesSelected = read(file.path(results, "EdgesSelected_minThres.txt")))
  rv$pathway <- read(file.path(data, "pathwayF.txt"))
  rv$within_net <- read(file.path(data, "network_Within.txt"))
  rv$btw_net <- read(file.path(data, "network_Between.txt"))
  rv$data_X <- read(file.path(data, "dataX.txt"))
  rv$data_Y <- read(file.path(data, "dataY.txt"))
  check("tulip-gene", "gene", "OIR", layer = "both")
  check("tulip-y", "gene", "LIS", layer = "Y")
  check("tulip-network", "network", "OIR")
  check("tulip-all", "gene", "OIR", bg = "hgnc_all", minbg = 5)
  check("tulip-protein", "gene", "OIR", bg = "hgnc_protein_product", minbg = 5)
  check("tulip-kegg", "gene", "LIS", bg = "pathway", class = "KEGG", pcut = 0.05, fdr = 0.25)
  if ("qvalue" %in% corrections) check("tulip-qvalue", "gene", "OIR", "qvalue", bg = "pathway")
}
run("python3", c("scripts/compare-output.py", ref, rust))
