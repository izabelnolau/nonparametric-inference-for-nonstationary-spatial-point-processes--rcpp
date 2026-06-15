#ifndef UPDATE_LOG_POSTERIOR_HPP
#define UPDATE_LOG_POSTERIOR_HPP

double update_log_posterior(
    arma::vec K,
    arma::mat BKtilda,
    arma::vec Ktilda,
    arma::vec mu0,
    List CK,
    arma::vec lambdastar,
    arma::vec alpha,
    arma::vec beta,
    arma::mat U,
    arma::vec range_log_prior,
    arma::vec gp_log_dens,
    double vol,
    int L,
    bool lambdastar_estimated,
    bool regions_estimated,
    bool gaussian_processes_estimated,
    bool ranges_estimated,
    std::string link_function){
  // Function update_log_posterior.
  // Args: K, BKtilda, Ktilda, mu0, CK, lambdastar, alpha, beta, U, range_log_prior, gp_log_dens, vol, L, lambdastar_estimated, regions_estimated, gaussian_processes_estimated, ranges_estimated, link_function
  // Returns: double
  arma::vec mu_l;
  arma::mat BKtilda_l, CKl;
  arma::mat Y =  BKtilda.rows(find(BKtilda.col(4) == 1));
  arma::mat Ytilda =  BKtilda.rows(find(BKtilda.col(4) == 2));

  double augmented_likelihood =
    sum(log_F(link_function, Y.col(2))) +
    sum(log_F(link_function, - Ytilda.col(2))) +
    sum((- vol * lambdastar) + (K % log(lambdastar)));

  double res = augmented_likelihood;

  if (lambdastar_estimated) {
    // lambdastar prior
    res += sum((beta % lambdastar) + ((alpha - 1) % log(lambdastar)));
  }

  if (regions_estimated) {
    // U prior
    res += repulsive_prior_log_density(U, L);
  }

  if (ranges_estimated && gaussian_processes_estimated) {
    // range prior and gaussian process prior
    res += sum(range_log_prior) + sum(gp_log_dens);
} else if (ranges_estimated){
    // range prior
    res += sum(range_log_prior);
} else if (gaussian_processes_estimated){
    // gaussian process prior
    for(int l = 0; l < L; l++){
      if (Ktilda(l) > 0){
        BKtilda_l = BKtilda.rows(find(BKtilda.col(3) == (l + 1)));
        mu_l = arma::ones(Ktilda(l)) * mu0(l);
        CKl = Rcpp::as<arma::mat>(CK[l]);
        res += dmvnorm_to_double(BKtilda_l.col(2), mu_l, CKl, true);
      }
    }
  }

  if (std::isnan(res)) {
    Rcpp::stop("Log posterior is NA!");
  }

  return(res);
}

#endif // UPDATE_LOG_POSTERIOR_HPP
