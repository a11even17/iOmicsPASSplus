args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L || !nzchar(args[1])) stop("usage: Rscript scripts/export-tulip.R <output-dir>")

source("R/Main.R")
for (file in list.files("data", pattern = "\\.rda$", full.names = TRUE)) load(file)

# createInputParam writes into iOmicsPASS relative to the working directory
dir.create(file.path(args[1], "iOmicsPASS", "inputFiles"), recursive = TRUE, showWarnings = FALSE)
setwd(args[1])
inputs <- paste0(getwd(), "/iOmicsPASS/inputFiles/")
stopifnot(identical(names(Tulip_Protein)[-1], names(Tulip_microRNA)[-1]),
          identical(names(Tulip_Protein)[-1], as.character(PhenotypeFile$TulipID)))

createInputParam(data.X = Tulip_Protein, within.net = PPI_network, dir = inputs,
                 phenotype = PhenotypeFile, log.transform = TRUE, Cross.Validate = FALSE,
                 min.thres = 2.4, Enrichment = FALSE, tag = "x")
createInputParam(data.X = "dataX.txt", data.Y = Tulip_microRNA, dir = inputs,
                 within.net = "network_Within.txt", btw.net = TargetScan_network,
                 phenotype = "subtypeF.txt", pathway = bioPathways, log.transform = TRUE,
                 Cross.Validate = FALSE, min.thres = 1.8, tag = "xy")
createInputParam(data.X = "dataX.txt", data.Y = "dataY.txt", dir = inputs,
                 within.net = "network_Within.txt", btw.net = "network_Between.txt",
                 phenotype = "subtypeF.txt", pathway = "pathwayF.txt", log.transform = TRUE,
                 Cross.Validate = TRUE, tag = "cv")

names(PhenotypeFile)[1] <- "ID"
names(Tulip_Protein)[1] <- names(Tulip_microRNA)[1] <- "Feature"
write.table(PhenotypeFile, paste0(inputs, "clinical.tsv"), sep = "\t", row.names = FALSE, quote = FALSE)
write.table(rbind(Tulip_Protein, Tulip_microRNA), paste0(inputs, "raw_features.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE)
cat("inputs in", inputs, "\n")
cat(file.path(getwd(), "iOmicsPASS", paste0("input_param_", c("x", "xy", "cv"))), sep = "\n")
