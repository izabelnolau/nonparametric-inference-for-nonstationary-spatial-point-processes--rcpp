#ifndef UPDATE_LAMBDA_HPP
#define UPDATE_LAMBDA_HPP

arma::vec update_lambda(
    arma::mat grid,
    arma::mat BKtilda,
    arma::vec Ktilda,
    arma::mat U,
    arma::vec lambdastar,
    arma::vec mu0,
    arma::vec s20,
    arma::vec t20,
    double gaussian_processes_exponent,
    List CKi,
    int L,
    bool gaussian_processes_estimated,
    std::string link_function,
    int ncores){
  // Function update_lambda.
  // Args: grid, BKtilda, Ktilda, U, lambdastar, mu0, s20, t20, gaussian_processes_exponent, CKi, L, gaussian_processes_estimated, link_function, ncores
  // Returns: arma::vec
  arma::vec lambda(grid.n_rows);
  arma::vec indexes;
  arma::vec tiles = whichTileCpp(U, grid);
  arma::uvec inds_in_Sl, indices, sampled_indices;
  arma::uvec two_first = {0, 1};
  arma::mat subgrid, BKtilda_l;
  arma::mat CKi_l, C12_l, C22_l, term1, term2, dist, dist2;
  int subgrid_size, Ktilda_l, n_max, n_to_generate;

  for(int l = 0; l < L; l++){
    inds_in_Sl = find(tiles == (l + 1));

    subgrid = grid.rows(inds_in_Sl);
    subgrid_size = inds_in_Sl.n_elem;

    BKtilda_l = BKtilda.rows(find(BKtilda.col(3) == (l + 1)));
    Ktilda_l = Ktilda(l);

    arma::vec F_link(subgrid_size);

    if (gaussian_processes_estimated) {
      // checking if there are at least 500 locations within S_l
      n_to_generate = 0;
      n_max = std::min(500, subgrid_size);

      if (Ktilda_l < n_max) {
        // number of grid locations to be sampled
        n_to_generate = n_max - Ktilda_l;
        arma::mat BKtilda_l_aux(n_to_generate, 5);

        // sampling grid indexes
        indices = arma::linspace<arma::uvec>(
          0, subgrid_size - 1, subgrid_size);
        sampled_indices = arma::randperm(subgrid_size, n_to_generate);

        // getting grid locations
        BKtilda_l_aux.cols(two_first) = subgrid.rows(sampled_indices);

        arma::vec Bl, mu_W_l;
        arma::mat C_W_l;

        if (Ktilda_l > 0){
          // generating the gaussian process at these locations";
          CKi_l = Rcpp::as<arma::mat>(CKi[l]);

          Bl = update_beta_retrospective(
            n_to_generate, BKtilda_l_aux, Ktilda_l, BKtilda_l.col(2),
            BKtilda_l, mu0(l), s20(l), t20(l),
            gaussian_processes_exponent, CKi_l);
} else{
          dist = dmatrix(BKtilda_l_aux);
          mu_W_l = arma::ones(n_to_generate) * mu0(l);
          C_W_l = cov_function(
            s20(l), t20(l), gaussian_processes_exponent, dist);
          C_W_l = (C_W_l + C_W_l.t()) / 2.0;
          Bl = rmvnorm(n_to_generate, mu_W_l, C_W_l);
}

        BKtilda_l_aux.col(2) = Bl;
        BKtilda_l = arma::join_cols(BKtilda_l, BKtilda_l_aux);
        Ktilda_l = Ktilda_l + n_to_generate;
}

      arma::uvec closer_index = closer_location_parallel(
        subgrid, BKtilda_l, ncores);

      for (int i = 0; i < subgrid_size; i++) {
        F_link(i) = F_scalar(link_function, BKtilda_l(closer_index(i), 2)); //
      }
} else {
      F_link = arma::ones(subgrid_size);
}

    lambda(inds_in_Sl) = lambdastar(l) * F_link;
}

  return(lambda);
}

#endif // UPDATE_LAMBDA_HPP
