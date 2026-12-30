# Run only through paired_source.py after the public archive's SHA-256 has been checked.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
source_file <- args[[1L]]
work <- args[[2L]]
suppressPackageStartupMessages(library(Matrix))
stopifnot(requireNamespace("data.table", quietly = TRUE),
          requireNamespace("SeuratObject", quietly = TRUE))
data.table::setDTthreads(2L)

# GEO compressed an already gzip-compressed R workspace. Load in a separate
# environment, directly from the stream. No barcode or full matrix export.
cat("Loading verified GSE267091 archive with", R.version.string, "\n")
archive <- new.env(parent = baseenv())
stream <- pipe(paste("gzip -cd --", shQuote(source_file), "| gzip -cd"), "rb")
loaded <- load(stream, envir = archive)
status <- close(stream)
stopifnot(identical(loaded, "norm"), is.null(status) || status == 0L)
obj <- archive[["norm"]]
stopifnot(inherits(obj, "Seurat"), identical(names(obj@assays), "RNA"))
rna <- obj@assays[["RNA"]]
stopifnot(inherits(rna, "Assay5"), identical(names(rna@layers), "counts"))
x <- rna@layers[["counts"]]
md <- obj@meta.data
stopifnot(inherits(x, "dgCMatrix"), validObject(x), ncol(x) == nrow(md),
          nrow(x) == 18885L, ncol(x) == 78670L,
          identical(colnames(rna@cells), "counts"),
          identical(colnames(rna@features), "counts"),
          all(rna@cells[, 1L]), all(rna@features[, 1L]))
ids <- rownames(rna@cells)
symbols <- rownames(rna@features)
stopifnot(length(ids) == ncol(x), identical(ids, rownames(md)),
          !anyNA(ids), !anyDuplicated(ids),
          length(symbols) == nrow(x), !anyNA(symbols), all(nzchar(symbols)),
          !anyDuplicated(symbols),
          is.null(rownames(x)) || identical(rownames(x), symbols),
          is.null(colnames(x)) || identical(colnames(x), ids))

# The whole assay is column-compressed. Only the selected panel is densified.
for (i in seq.int(1L, length(x@x), by = 1000000L)) {
    part <- x@x[i:min(i + 999999L, length(x@x))]
    stopifnot(all(is.finite(part)), min(part) > 0, max(part) < 2^31, all(part == floor(part)))
}
mt <- startsWith(symbols, "mt-")
total <- as.numeric(Matrix::colSums(x))
features <- diff(x@p)
mt_percent <- 100 * as.numeric(Matrix::colSums(x[mt, , drop = FALSE])) / total
stopifnot(sum(mt) == 13L, all(total >= 500 & total <= 75000),
          all(features >= 300 & features <= 7500), all(mt_percent >= 0 & mt_percent < 15),
          sum(total) == sum(x@x), sum(features) == length(x@x),
          all(total == md$nUMI), all(features == md$nGenes),
          max(abs(mt_percent - md$pMito)) < 1e-9)
cat("Matched all", ncol(x), "cells to released UMI, feature and mitochondrial summaries\n")
stopifnot(!anyNA(md), all(md$Status == paste(md$Group, md$Age, sep = "_")))
by_library <- unique(data.frame(
    library = as.character(md$orig.ident), original_id = as.character(md$OriginalID),
    author_age = as.character(md$Age), author_group = as.character(md$Group),
    collection_day = as.character(md$Collection_Day), sorting_order = md$Sorting_Order,
    lane = as.character(md$SeqLane)
))
stopifnot(nrow(by_library) == 23L, !anyDuplicated(by_library$library),
          !anyDuplicated(by_library$original_id))

panel <- readLines(file.path(work, "panel.txt"), warn = FALSE)
stopifnot(!anyDuplicated(panel), all(nzchar(panel)))
present <- panel[panel %in% symbols]
index <- match(present, symbols)
stopifnot(identical(symbols[index], present))
selected <- t(as.matrix(x[index, , drop = FALSE]))
storage.mode(selected) <- "integer"
dimnames(selected) <- list(NULL, present)
stopifnot(all(rowSums(selected) <= total), all(rowSums(selected > 0) <= features))
out <- data.frame(
    library = as.character(md$orig.ident), label = as.character(md$major_ann),
    total = as.integer(total), features = features, mt_percent = mt_percent,
    selected, row.names = NULL, check.names = FALSE
)
audit <- data.frame(
    n_features = nrow(x), n_cells = ncol(x), nonzero = length(x@x), umi = sum(total),
    n_mt = sum(mt), r_version = as.character(getRversion()),
    seurat_object = as.character(packageVersion("SeuratObject")),
    matrix = as.character(packageVersion("Matrix")),
    data_table = as.character(packageVersion("data.table")),
    released_version = as.character(obj@version)
)
write_private <- function(d, filename) {
    data.table::fwrite(d, file.path(work, filename), sep = "\t", row.names = FALSE, quote = FALSE)
}
write_private(by_library, "libraries.tsv")
write_private(audit, "audit.tsv")
write_private(out, "cells.tsv")
cat("Wrote verified non-barcode subset with", length(present), "RNA features to job scratch\n")
