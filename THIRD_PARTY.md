# Numerical sources for the Rust port

The Rust executable is distributed under GPL version 2. See [COPYING](COPYING). The original R package by Hiromi WL Koh and Hyungwon Choi retains its license in [DESCRIPTION](DESCRIPTION).

The following implementations informed the Rust translations and the reference comparisons. The Rust code changes the data structures, ownership, error handling and execution strategy.

- [R 4.6.1](https://cran.r-project.org/src/base/R-4/R-4.6.1.tar.gz), R Core Team and the R Foundation, GPL version 2 or later. The numeric input and formatting, pairwise covariance, binomial fitting, QR and variable metric routines follow R's implementations. The additional enrichment tests use R's hypergeometric distribution routines by the R Core Team, Ross Ihaka, Catherine Loader and Morten Welinder. The QR routines derive from LINPACK by the Argonne National Laboratory group.
- [LAPACK 3.12.1 and the reference BLAS](https://www.netlib.org/lapack/), University of Tennessee, University of California Berkeley and University of Colorado Denver. The standalone matrix routines in [linear/native](src/network/linear/native) follow the versions distributed in R 4.6.1. See [LICENSE-LAPACK](LICENSE-LAPACK) for their terms.
- [qvalue 2.46.0](https://bioconductor.org/packages/qvalue/), John D. Storey, Andrew J. Bass, Alan Dabney and David Robinson, LGPL. The optional q-value correction follows the smoother and ranking in pi0est and qvalue. [export-enrichment.R](scripts/export-enrichment.R) generates the fixed spline basis and banded factor with R and compresses the two HGNC lists bundled with the original package.
- [nnet](https://cran.r-project.org/package=nnet), Brian Ripley and William Venables, GPL version 2 or 3. The multiclass prior uses the softmax objective and training conventions of multinom.
- [huge 2.0.1](https://cran.r-project.org/src/contrib/huge_2.0.1.tar.gz), Haoming Jiang, Xinyu Fei, Han Liu, Kathryn Roeder, John Lafferty, Larry Wasserman, Xingguo Li and Tuo Zhao, GPL version 2. The graphical lasso follows the coordinate updates, component screening, warm starts, refinement and likelihood calculation in huge_core.cpp.
- [corpcor](https://cran.r-project.org/package=corpcor) and [pracma](https://cran.r-project.org/package=pracma) supply the two covariance correction methods used by NetDeconvolute.

The scalar functions in [src/math](src/math) target the rounding of the macOS math library used by the Apple silicon reference build of R. The lookup tables use powers of two, logarithms and decimal scaling factors. Run [scripts/generate-math.py](scripts/generate-math.py) to regenerate them. Building and running the executable uses the checked-in tables.

Windows builds using MSVC call [libm](https://github.com/rust-lang/libm) for fused multiply-add. It uses a hardware instruction where available and an exact software fallback on older processors. See [LICENSE-libm](LICENSE-libm) for the notices.

The PNG reports and PDF labels outside ASCII use DejaVu Sans, distributed through the dejavu crate. The PDF writer embeds a subset of the glyphs used in those labels. See [LICENSE-DejaVu](LICENSE-DejaVu) for the Bitstream Vera and Arev notices.

The Tulip exporter reads the six original data frames in [data](data) with the [bzip2](https://github.com/trifectatechfoundation/bzip2-rs) crate and [libbzip2-rs](https://github.com/trifectatechfoundation/libbzip2-rs) by the Trifecta Tech Foundation and contributors. See [LICENSE-bzip2](LICENSE-bzip2) for the notices.
