# Numerical sources for the Rust port

The Rust executable is distributed under GPL version 2. See [COPYING](COPYING). The original R package by Hiromi WL Koh and Hyungwon Choi retains its license in [DESCRIPTION](DESCRIPTION).

The following implementations informed the Rust translations and the reference comparisons. The Rust code changes the data structures, ownership, error handling and execution strategy.

- [R 4.6.1](https://cran.r-project.org/src/base/R-4/R-4.6.1.tar.gz), R Core Team and the R Foundation, GPL version 2 or later. The numeric formatting, pairwise covariance, binomial fitting, QR and variable metric routines follow R's implementations. The QR routines derive from LINPACK by the Argonne National Laboratory group.
- [nnet](https://cran.r-project.org/package=nnet), Brian Ripley and William Venables, GPL version 2 or 3. The multiclass prior uses the softmax objective and training conventions of multinom.
- [huge 2.0.1](https://cran.r-project.org/src/contrib/huge_2.0.1.tar.gz), Haoming Jiang, Xinyu Fei, Han Liu, Kathryn Roeder, John Lafferty, Larry Wasserman, Xingguo Li and Tuo Zhao, GPL version 2. The graphical lasso follows the coordinate updates, component screening, warm starts, refinement and likelihood calculation in huge_core.cpp.
- [corpcor](https://cran.r-project.org/package=corpcor) and [pracma](https://cran.r-project.org/package=pracma) supply the two covariance correction methods used by NetDeconvolute.

The PNG reports and PDF labels outside ASCII use DejaVu Sans, distributed through the dejavu crate. The PDF writer embeds a subset of the glyphs used in those labels. See [LICENSE-DejaVu](LICENSE-DejaVu) for the Bitstream Vera and Arev notices.
