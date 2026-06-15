#ifndef GET_LINEAR_PREDICTOR_HPP
#define GET_LINEAR_PREDICTOR_HPP

arma::mat get_linear_predictor(
    arma::mat B_aux,
    arma::vec lambdastar,
    arma::mat xy_vals,
    std::string link_function) {
  // Computes the linear predictor for additional locations based on the latent processes.
  //
  // Parameters:
  //   B_aux - The BKtilda matrix containing latent process values and region indicators.
  //   lambdastar - The region-specific lambda parameters.
  //   xy_vals - The matrix of additional (x, y) locations.
  //   link_function - The string name of the link function ("probit" or "sigmoid").
  //
  // Returns: A matrix (arma::mat) containing the latent Gaussian process, the intensity function evaluations, and the region indicators for the new locations.

  arma::mat B = B_aux.rows(find(B_aux.col(4) == 1));

  int n = xy_vals.n_rows;
  arma::mat betas(n, 3);
  int count = 0;
  arma::vec regions(n);

  for (unsigned int i = 0; i < n; ++i) {
    double x = xy_vals(i, 0);
    double y = xy_vals(i, 1);

    for (unsigned int j = 0; j < B.n_rows; ++j) {
      if (B(j, 0) == x && B(j, 1) == y) {
        betas(i, 0) = B(j, 2);
        regions(i) = B(j, 3);
        count += 1;
      }
    }
  }

  betas.col(1) = subsetVector(lambdastar, regions) % F(link_function, betas.col(0));
  betas.col(2) = regions;

  if (count != n) {
    Rcpp::stop("Some additional location is not at BKtilda!");
  }

  return betas;
}
#endif // GET_LINEAR_PREDICTOR_HPP
