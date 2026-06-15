#ifndef UPDATE_RANGES_HPP
#define UPDATE_RANGES_HPP

List update_ranges(
    arma::vec mu0,
    arma::vec s20,
    arma::vec range_old,
    double gaussian_processes_exponent,
    double range_prior_a,
    double range_prior_b,
    arma::vec range_proposal_sd,
    arma::mat BKtilda,
    arma::vec Ktilda,
    List list__dist_Y_Ytilda,
    List CK,
    List CKi,
    List C11,
    List C11i,
    arma::vec N,
    int L){
  // Updates the vector of ranges using a discrete prior.

  double prop_range, dmvnorm_old, dmvnorm_prop;
  double log_1_plus_prop_range, log_a, old_range, dgamma_old, dgamma_prop;
  arma::uvec index, col_gp = {2};
  arma::vec x, mu;
  arma::vec prop_ranges(L), range_log_prior(L), gp_log_dens(L);
  arma::mat dist_Yl_Ytildal, Cr_prop, CKl_prop, CKil_prop, C11_prop, C11i_prop;
  arma::mat CK_old, CKi_old, C11_old, C11i_old;
  List list__CK(L), list__CKi(L), list__C11(L), list__C11i(L);
  arma::vec acc = arma::zeros(L);

  for(int l = 0; l < L; l++){
    old_range = range_old(l);

    if (Ktilda(l) > 0) {
      // Defining the componentes of the multivariate normal distribuiton
      x = BKtilda(find(BKtilda.col(3) == (l + 1)), col_gp);
      mu = arma::ones(Ktilda[l]) * mu0(l);
      dist_Yl_Ytildal = Rcpp::as<arma::mat>(list__dist_Y_Ytilda[l]);
      CK_old = Rcpp::as<arma::mat>(CK[l]);

      // Proposing a new value for the range
      log_1_plus_prop_range = log(1 + old_range) +
        R::rnorm(0, range_proposal_sd(l));
      prop_range = exp(log_1_plus_prop_range) - 1;

      // Obtanting the acceptance probability components
      dmvnorm_old = dmvnorm_to_double(x, mu, CK_old, true);
      dgamma_old = R::dgamma(old_range,
                             range_prior_a, 1/(range_prior_b), true);

      if (prop_range > 0){
        // Updating the covariance matrix
        CKl_prop = cov_function(
          s20(l), prop_range, gaussian_processes_exponent, dist_Yl_Ytildal);
        CKl_prop = (CKl_prop + CKl_prop.t()) / 2.0;
        CKil_prop = inv_sympd_2(CKl_prop);

        // Obtanting the acceptance probability components
        dmvnorm_prop = dmvnorm_to_double(x, mu, CKl_prop, true);

        dgamma_prop = R::dgamma(prop_range,
                                range_prior_a, 1/(range_prior_b), true);

        // log-probability
        log_a = (dmvnorm_prop + dgamma_prop + log(1 + prop_range) -
          dmvnorm_old - dgamma_old - log(1 + old_range));

        arma::vec a = {0, log_a};
        double log_prob = min(a);
        double log_u = log(R::runif(0, 1));

        if(log_u <= log_prob){
          // The proposed block is accepted.

          prop_ranges(l) = prop_range;
          range_log_prior(l) = dgamma_prop;
          gp_log_dens(l) = dmvnorm_prop;

          list__CK[l] = CKl_prop;
          list__CKi[l] = CKil_prop;

          if (N(l) > 0) {
            C11_prop = CKl_prop.submat(0, 0, N(l) - 1, N(l) - 1);
            C11_prop = (C11_prop + C11_prop.t()) / 2.0;
            C11i_prop = inv_sympd_2(C11_prop);

            list__C11[l] = C11_prop;
            list__C11i[l] = C11i_prop;
          }

          acc(l) = 1;
} else {
          // The proposed block is not accepted.

          CKi_old = Rcpp::as<arma::mat>(CKi[l]);

          prop_ranges(l) = old_range;
          range_log_prior(l) = dgamma_old;
          gp_log_dens(l) = dmvnorm_old;

          list__CK[l] = CK_old;
          list__CKi[l] = CKi_old;

          if (N(l) > 0) {
            C11_old = Rcpp::as<arma::mat>(C11[l]);
            C11i_old = Rcpp::as<arma::mat>(C11i[l]);
            list__C11[l] = C11_old;
            list__C11i[l] = C11i_old;
          }
}
} else {
        // The proposed range is lower than zero.

        CKi_old = Rcpp::as<arma::mat>(CKi[l]);

        prop_ranges(l) = old_range;
        range_log_prior(l) = dgamma_old;
        gp_log_dens(l) = dmvnorm_old;

        list__CK[l] = CK_old;
        list__CKi[l] = CKi_old;

        if (N(l) > 0) {
          C11_old = Rcpp::as<arma::mat>(C11[l]);
          C11i_old = Rcpp::as<arma::mat>(C11i[l]);
          list__C11[l] = C11_old;
          list__C11i[l] = C11i_old;
        }
}
} else{ // Ktilda(l) = 0

      // Proposing a new value for the range
      log_1_plus_prop_range = log(1 + old_range) +
        R::rnorm(0, range_proposal_sd(l));
      prop_range = exp(log_1_plus_prop_range) - 1;

      if (prop_range > 0){
        // Obtanting the acceptance probability components
        dgamma_old = R::dgamma(old_range,
                               range_prior_a, 1/(range_prior_b), true);
        dgamma_prop = R::dgamma(prop_range,
                                range_prior_a, 1/(range_prior_b), true);

        // log-probability
        log_a = (dgamma_prop + log(1 + prop_range) -
          dgamma_old - log(1 + old_range));

        arma::vec a = {0, log_a};
        double log_prob = min(a);
        double log_u = log(R::runif(0, 1));

        if(log_u <= log_prob){
          // The proposed block is accepted.

          prop_ranges(l) = prop_range;
          range_log_prior(l) = dgamma_prop;
          acc(l) = 1;
} else{
          // The proposed block is not accepted.

          prop_ranges(l) = old_range;
          range_log_prior(l) = dgamma_old;
}
} else{
        // The proposed range is lower than zero.

        // Obtanting the acceptance probability components
        dgamma_old = R::dgamma(old_range,
                               range_prior_a, 1/(range_prior_b), true);

        prop_ranges(l) = old_range;
        range_log_prior(l) = dgamma_old;
}

      gp_log_dens(l) = 0;
}
}

  return List::create(
    prop_ranges,
    list__CK,
    list__CKi,
    list__C11,
    list__C11i,
    range_log_prior,
    gp_log_dens,
    acc);
}

#endif // UPDATE_RANGES_HPP
