#ifndef UPDATE_REGIONS_AND_LATENT_PROCESSES_HPP
#define UPDATE_REGIONS_AND_LATENT_PROCESSES_HPP

arma::mat gp_to_change(
    arma::mat locs_to_change,
    arma::mat BKtilda,
    arma::vec N,
    arma::vec Ntilda,
    arma::vec mu0,
    arma::vec s20,
    arma::vec t20,
    double gaussian_processes_exponent,
    List CKi,
    int L,
    bool gaussian_processes_estimated,
    int ncores) {
  // Function gp_to_change.
  // Args: locs_to_change, BKtilda, N, Ntilda, mu0, s20, t20, gaussian_processes_exponent, CKi, L, gaussian_processes_estimated, ncores
  // Returns: arma::mat
  arma::uvec beta_l = {2}, beta_l_prop = {8};

  omp_set_num_threads(ncores);

#pragma omp parallel for
  for(int l = 0; l < L; l++){
    arma::uvec inds_to_change = find(locs_to_change.col(7) == (l + 1));

    arma::uvec inds_Z_in_Sl = find((locs_to_change.col(6) == (l + 1)) &&
      (locs_to_change.col(5) == 3));

    arma::mat evaluate_beta_l = arma::join_cols(
      locs_to_change.rows(inds_to_change),
      locs_to_change.rows(inds_Z_in_Sl));

    int n_Sl = evaluate_beta_l.n_rows;

    if(n_Sl > 0){
      arma::mat BKtilda_l = BKtilda.rows(find(BKtilda.col(3) == (l + 1)));
      int Ktilda = N(l) + Ntilda(l);
      arma::vec Blp(n_Sl);

      if (gaussian_processes_estimated) {
        if (Ktilda > 0) {
          Blp = update_beta_retrospective(
            n_Sl, evaluate_beta_l, Ktilda, BKtilda_l.col(2), BKtilda_l,
            mu0(l), s20(l), t20(l), gaussian_processes_exponent,
            Rcpp::as<arma::mat>(CKi[l]));
} else {
          arma::mat C_l = cov_function(
            s20(l), t20(l), gaussian_processes_exponent, dmatrix(evaluate_beta_l));
          C_l = (C_l + C_l.t()) / 2.0;
          Blp = rmvnorm(n_Sl, arma::ones(n_Sl) * mu0(l), C_l);
}
} else {
        Blp = arma::ones(n_Sl) * 100;
}

      if(inds_to_change.n_elem > 0){
        locs_to_change(inds_to_change, beta_l_prop) =
          Blp.subvec(0, inds_to_change.n_elem - 1);
      }

      if(inds_Z_in_Sl.n_elem > 0){
        locs_to_change(inds_Z_in_Sl, beta_l) =
          Blp.subvec(inds_to_change.n_elem, Blp.n_elem - 1);
      }
}
}

  return locs_to_change;
}

List update_regions_and_latent_processes(
    arma::mat U_ant,
    double regions_proposal_radius,
    double regions_proposal_multiplier,
    double regions_proposal_probability,
    int b,
    arma::mat Y,
    arma::vec N,
    arma::mat Ytilda,
    arma::vec Ntilda,
    arma::mat Z,
    arma::vec M,
    arma::vec mu0,
    arma::vec s20,
    arma::vec t20,
    double gaussian_processes_exponent,
    arma::mat BKtilda,
    List CK,
    List CKi,
    arma::vec lambdastar,
    int L,
    double H,
    double W,
    bool gaussian_processes_estimated,
    std::string link_function,
    int ncores){
  // ---------------------------------------------------------------------------
  // Generating regions_proposal_radius ----------------------------------------
  // The proposed radius is given by
  // (regions_proposal_radius * regions_proposal_multiplier)
  // with probability regions_proposal_probability

  double u = R::runif(0, 1);
  if(u <= regions_proposal_probability){
    regions_proposal_radius =
      regions_proposal_radius * regions_proposal_multiplier;
  }

  // ---------------------------------------------------------------------------

  arma::mat U_prop = U_ant;
  double angle, radius;
  int probs__n_rows;

  if (b < L) {
    // arma::uvec update = sample_elements(L, b);
    arma::uvec update = sample_neigh(U_ant, b, L);

    for (int i = 0; i < b; i++) {
      int ii = update(i);
      angle  = R::runif(0, 1) * (2 * M_PI);
      radius = regions_proposal_radius * sqrt(R::runif(0, 1));
      U_prop(ii, 0) = U_ant(ii, 0) + radius * cos(angle);
      U_prop(ii, 1) = U_ant(ii, 1) + radius * sin(angle);
    }
} else {
    for (int i = 0; i < b; i++) {
      angle  = R::runif(0, 1) * (2 * M_PI);
      radius = regions_proposal_radius * sqrt(R::runif(0, 1));
      U_prop(i, 0) = U_ant(i, 0) + radius * cos(angle);
      U_prop(i, 1) = U_ant(i, 1) + radius * sin(angle);
    }
}

  bool c1 = any(vectorise(U_prop) < 0);
  bool c2 = any(U_prop.col(0) > W);
  bool c3 = any(U_prop.col(1) > H);
  bool out_of_S = ( c1 | c2 | c3 );

  if(out_of_S){
    // if any of the proposed U falls out of S, the block is not updated
    return List::create("Out of S");
} else{
    // -------------------------------------------------------------------------
    // Updating Y, Ytilda and Z ------------------------------------------------

    arma::uvec inds;
    arma::mat probs;

    arma::mat Y_prop;
    arma::mat Y_to_change;
    arma::mat Y_changed;
    arma::vec Y_tiles_old, Y_tiles_new;
    arma::vec N_prop;

    arma::mat Ytilda_prop;
    arma::mat Ytilda_to_change;
    arma::mat Ytilda_changed;
    arma::vec Ytilda_tiles_old, Ytilda_tiles_new;
    arma::vec Ntilda_prop;

    arma::mat Z_prop;
    arma::mat Z_to_change;
    arma::mat Z_changed;
    arma::vec Z_tiles_old, Z_tiles_new;
    arma::vec M_prop;

    arma::uvec inds_to_keep_Y, inds_to_keep_Ytilda, inds_to_keep_Z;
    arma::uvec inds_to_change;
    arma::uvec beta_l = {2}, beta_l_prop = {8};

    arma::uvec inds_to_keep;
    arma::vec kept_tiles, kept_processes;

    arma::mat emptyMat;
    double log_a;

    // auxiliary matrices
    arma::mat dist;
    List C11_prop(L), C11i_prop(L), CK_prop(L), CKi_prop(L);
    List list__dist_Y_Ytilda(L), list__dist_Y(L);
    arma::mat BKtilda_prop;

    // -------------------------------------------------------------------------

    Y_tiles_old = Y.col(3);
    Y_tiles_new = whichTileCpp(U_prop, Y);

    inds_to_keep_Y = find(Y_tiles_old == Y_tiles_new);
    Y_prop = Y.rows(inds_to_keep_Y);

    inds_to_change = find(Y_tiles_old != Y_tiles_new);
    Y_to_change = Y.rows(inds_to_change);

    emptyMat = arma::zeros(inds_to_change.n_elem, 3);
    Y_to_change.insert_cols(5, emptyMat);

    if(inds_to_change.n_elem > 0){
      // Y_to_change.col(5): indicator of the origin process (1)
      Y_to_change.col(5) = arma::ones(Y_to_change.n_rows);

      // Y_to_change.col(6): index l of the region S_l where the location is
      Y_to_change.col(6) = Y_tiles_old(inds_to_change);

      // Y_to_change.col(7): index l of the proposed S_l where the location is
      Y_to_change.col(7) = Y_tiles_new(inds_to_change);
}

    if (Ytilda.n_rows > 0) {
      Ytilda_tiles_old = Ytilda.col(3);
      Ytilda_tiles_new = whichTileCpp(U_prop, Ytilda);

      inds_to_keep_Ytilda = find(Ytilda_tiles_old == Ytilda_tiles_new);
      Ytilda_prop = Ytilda.rows(inds_to_keep_Ytilda);

      inds_to_change = find(Ytilda_tiles_old != Ytilda_tiles_new);
      Ytilda_to_change = Ytilda.rows(inds_to_change);

      emptyMat = arma::zeros(inds_to_change.n_elem, 3);
      Ytilda_to_change.insert_cols(5, emptyMat);

      if(inds_to_change.n_elem > 0){
        // col(5): indicator of the origin process (2)
        Ytilda_to_change.col(5) = arma::ones(Ytilda_to_change.n_rows) * 2;

        // col(6): index l of the region S_l where the location is
        Ytilda_to_change.col(6) = Ytilda_tiles_old(inds_to_change);

        // col(7): index l of the proposed S_l where the location is
        Ytilda_to_change.col(7) = Ytilda_tiles_new(inds_to_change);
}
}

    Z_tiles_new = whichTileCpp(U_prop, Z);

    inds_to_keep_Z = find(Z.col(3) != Z_tiles_new);
    Z_prop = Z.rows(inds_to_keep_Z);

    inds_to_change = find(Z.col(3) == Z_tiles_new);
    Z_to_change = Z.rows(inds_to_change);

    emptyMat = arma::zeros(inds_to_change.n_elem, 3);
    Z_to_change.insert_cols(5, emptyMat);

    if(inds_to_change.n_elem > 0){
      // col(5): indicator of the origin process (3)
      Z_to_change.col(5) = arma::ones(Z_to_change.n_rows) * 3;

      // col(6): index l of the region S_l where the location is
      Z_tiles_old = whichTileCpp(U_ant, Z_to_change);
      Z_to_change.col(6) = Z_tiles_old;

      // col(7): index l of the proposed S_l where the location is
      Z_to_change.col(7) = Z_tiles_new(inds_to_change);
}

    // -------------------------------------------------------------------------
    // Allocating Time ---------------------------------------------------------

    // joining all locations to be changed
    arma::mat locs_to_change = arma::join_cols(Y_to_change,
                                               Ytilda_to_change);
    locs_to_change = arma::join_cols(locs_to_change, Z_to_change);
    int n_to_change = locs_to_change.n_rows;

    if (n_to_change == 0) {
      // there are not locations to be realocated

      // log-probability
      log_a = (
        repulsive_prior_log_density(U_prop, L) -
          repulsive_prior_log_density(U_ant, L)
      );

      arma::vec a = {0, log_a};
      double log_prob = min(a);

      double log_u = log(R::runif(0, 1));
      if(log_u <= log_prob){
        // The proposed block is accepted.

        List result(2);
        result[0] = "Accepted without changing processes";
        result[1] = U_prop;
        return(result);
} else{
        // The proposed block is not accepted.
        return List::create("Rejected");
}
} else{
      // adding empty columns to receive the GP values and the probabilities
      emptyMat = arma::zeros(n_to_change, 1);
      locs_to_change.insert_cols(8, emptyMat);

      // obtaining Bl(s)
      locs_to_change = gp_to_change(
        locs_to_change,
        BKtilda,
        N,
        Ntilda,
        mu0,
        s20,
        t20,
        gaussian_processes_exponent,
        CKi,
        L,
        gaussian_processes_estimated,
        ncores);

      // locations that did not came from Y";
      inds_to_change = find(locs_to_change.col(5) != 1);
      arma::mat locs_to_change_Ytilda_Z = locs_to_change.rows(inds_to_change);

      n_to_change = locs_to_change_Ytilda_Z.n_rows;
      emptyMat = arma::zeros(n_to_change, 8);
      locs_to_change_Ytilda_Z.insert_cols(9, emptyMat);

      if(n_to_change > 0){
        // calculating the probabilities of being allocating to (Ytilda_l, Z_k)
        // locs_to_change.col(9): prob to be allocated to the proposed Ytilda_l
        // locs_to_change.col(10): prob to be allocated to the proposed Z_k
        probs = arma::join_rows(
          subsetVector(lambdastar, locs_to_change_Ytilda_Z.col(7)) %
            F(link_function, -locs_to_change_Ytilda_Z.col(8)),
            subsetVector(lambdastar, locs_to_change_Ytilda_Z.col(6)));

        probs__n_rows = probs.n_rows;
        for(int r = 0; r < probs__n_rows; r++){
          double rowSum = sum(probs.row(r));
          probs.row(r) /= rowSum;
        }

        arma::uvec ind_probs = {9, 10};
        locs_to_change_Ytilda_Z.cols(ind_probs) = probs;

        // allocation vector: 1 - Ytilda_l, 0 - Z_k
        locs_to_change_Ytilda_Z.col(11) = rbinom_cpp(
          n_to_change, locs_to_change_Ytilda_Z.col(9));

        // process indicator: 2 - Ytilda, 3 - Z
        locs_to_change_Ytilda_Z.col(12) =
          locs_to_change_Ytilda_Z.col(11)*2 +
          (1 - locs_to_change_Ytilda_Z.col(11))*3;

        // index l of the proposed process
        locs_to_change_Ytilda_Z.col(13) =
          (locs_to_change_Ytilda_Z.col(11) %
          locs_to_change_Ytilda_Z.col(7)) +
          ((1 - locs_to_change_Ytilda_Z.col(11)) %
          locs_to_change_Ytilda_Z.col(6));

        // calculating the probabilities of being allocating to (Ytilda_l, Z_k)";
        // locs_to_change.col(14): prob to be allocated to come from Ytilda_l
        // locs_to_change.col(15): prob to be allocated to come from Z_k
        probs = arma::join_rows(
          subsetVector(lambdastar, locs_to_change_Ytilda_Z.col(6)) %
            F(link_function, -locs_to_change_Ytilda_Z.col(2)),
            subsetVector(lambdastar, locs_to_change_Ytilda_Z.col(7)));

        probs__n_rows = probs.n_rows;
        for(int r = 0; r < probs__n_rows; r++){
          double rowSum = sum(probs.row(r));
          probs.row(r) /= rowSum;
        }

        ind_probs = {14, 15};
        locs_to_change_Ytilda_Z.cols(ind_probs) = probs;

        locs_to_change_Ytilda_Z.col(16) = (3 - locs_to_change_Ytilda_Z.col(5));
}

      // -----------------------------------------------------------------------

      // Y_prop ----------------------------------------------------------------

      // locations that came from Y
      inds = find(locs_to_change.col(5) == 1);
      arma::mat locs_to_change_Y = locs_to_change.rows(inds);
      if(inds.n_elem > 0){
        Y_changed = locs_to_change_Y;
        Y_changed.col(2) = Y_changed.col(8);
        Y_changed.col(3) = Y_changed.col(7);
        Y_changed = Y_changed.submat(0, 0, Y_changed.n_rows - 1, 4);
      }
      Y_prop = arma::join_cols(Y_prop, Y_changed);
      N_prop = nTileCpp(Y_prop.col(3), L);
      Y_prop.col(4) = arma::ones(sum(N_prop));

      // Y_tilda_prop ----------------------------------------------------------
      inds = find(locs_to_change_Ytilda_Z.col(12) == 2);
      if(inds.n_elem > 0){
        Ytilda_changed = locs_to_change_Ytilda_Z.rows(inds);
        Ytilda_changed.col(2) = Ytilda_changed.col(8);
        Ytilda_changed.col(3) = Ytilda_changed.col(13);
        Ytilda_changed = Ytilda_changed.submat(0, 0,
                                               Ytilda_changed.n_rows - 1, 4);
      }
      Ytilda_prop = arma::join_cols(Ytilda_prop, Ytilda_changed);
      if (Ytilda_prop.n_rows > 0) {
        Ntilda_prop = nTileCpp(Ytilda_prop.col(3), L);
        Ytilda_prop.col(4) = arma::ones(sum(Ntilda_prop)) * 2;
      } else {
        Ntilda_prop = arma::zeros(L);
      }

      // Z_prop ----------------------------------------------------------------
      inds = find(locs_to_change_Ytilda_Z.col(12) == 3);
      if(inds.n_elem > 0){
        Z_changed = locs_to_change_Ytilda_Z.rows(inds);
        Z_changed.col(2) = arma::ones(Z_changed.n_rows) * arma::datum::nan;
        Z_changed.col(3) = Z_changed.col(13);
        Z_changed = Z_changed.submat(0, 0, Z_changed.n_rows - 1, 4);
      }
      Z_prop = arma::join_cols(Z_prop, Z_changed);
      M_prop = nTileCpp(Z_prop.col(3), L);

      // -----------------------------------------------------------------------

      // Number of events of X_l
      arma::vec K = N + Ntilda + M;
      arma::vec K_prop = N_prop + Ntilda_prop + M_prop;

      double sum_lambdastar = sum((K_prop - K) % log(lambdastar));

      double sum_in_C = sum(log_F(link_function, locs_to_change_Y.col(8))) -
        sum(log_F(link_function, locs_to_change_Y.col(2)));

      double sum_in_Ctilda =
        sum(log_F(link_function, - locs_to_change_Ytilda_Z(
            find(locs_to_change_Ytilda_Z.col(12) == 2), beta_l_prop))) -
              sum(log_F(link_function, - locs_to_change_Ytilda_Z(
                  find(locs_to_change_Ytilda_Z.col(5) == 2), beta_l)));

      double sum_in_Rlk =
        sum(locs_to_change_Ytilda_Z.col(11) %
        log(locs_to_change_Ytilda_Z.col(9))) +
        sum((1 - locs_to_change_Ytilda_Z.col(11)) %
        log(locs_to_change_Ytilda_Z.col(10)));

      double sum_in_Rlkprop =
        sum(locs_to_change_Ytilda_Z.col(16) %
        log(locs_to_change_Ytilda_Z.col(14))) +
        sum((1 - locs_to_change_Ytilda_Z.col(16)) %
        log(locs_to_change_Ytilda_Z.col(15)));

      // log-probability
      log_a = ( sum_lambdastar +
        sum_in_C +
        sum_in_Ctilda +
        sum_in_Rlkprop -
        sum_in_Rlk +
        repulsive_prior_log_density(U_prop, L) -
        repulsive_prior_log_density(U_ant, L)
      );

      arma::vec a = {0, log_a};
      double log_prob = min(a);

      double log_u = log(R::runif(0, 1));

      if(log_u <= log_prob){
        // ---------------------------------------------------------------------
        // Proposed covariance matrix ------------------------------------------

        // defining BKtilda_prop (data and thinned events inside of S_l)
        arma::mat BKtilda_prop = arma::join_cols(Y_prop, Ytilda_prop);

        for(int l = 0; l < L; l++){
          // defining BKtilda_l (data and thinned events inside of S_l)
          arma::mat BKtilda_prop_l = BKtilda_prop.rows(
            find(BKtilda_prop.col(3) == (l + 1)));

          int Ktilda_prop_l = BKtilda_prop_l.n_rows;

          if (gaussian_processes_estimated) {
            if (Ktilda_prop_l > 0) {
              arma::mat dist0_l = dmatrix(BKtilda_prop_l);
              list__dist_Y_Ytilda[l] = dist0_l;

              arma::mat CK_prop_l = cov_function(
                s20(l), t20(l), gaussian_processes_exponent, dist0_l);
              CK_prop_l = (CK_prop_l + CK_prop_l.t()) / 2.0;
              arma::mat CKi_prop_l = inv_sympd_2(CK_prop_l);

              CK_prop[l] = CK_prop_l;
              CKi_prop[l] = CKi_prop_l;

              if (N_prop(l) > 0) {
                list__dist_Y[l] = dist0_l.submat(0, 0, N_prop(l) - 1, N_prop(l) - 1);

                arma::mat C11_prop_l = CK_prop_l.submat(0, 0, N_prop(l) - 1, N_prop(l) - 1);
                C11_prop_l = (C11_prop_l + C11_prop_l.t()) / 2.0;
                arma::mat C11i_prop_l = inv_sympd_2(C11_prop_l);

                C11_prop[l] = C11_prop_l;
                C11i_prop[l] = C11i_prop_l;
              }
}
}
}

        bool check = check_BKtilda(BKtilda_prop);
        if (!check) { Rcpp::stop("Matrix BKtilda column 5 has problems!"); }

        List result(15);
        result[0] = "Accepted";
        result[1] = U_prop;
        result[2] = N_prop;
        result[3] = Ntilda_prop;
        result[4] = M_prop;
        result[5] = Y_prop;
        result[6] = Ytilda_prop;
        result[7] = Z_prop;
        result[8] = C11_prop;
        result[9] = C11i_prop;
        result[10] = CK_prop;
        result[11] = CKi_prop;
        result[12] = BKtilda_prop;
        result[13] = list__dist_Y;
        result[14] = list__dist_Y_Ytilda;

        return(result);
} else{
        // The proposed block is not accepted.
        return List::create("Rejected");
}
}
}
}

#endif // UPDATE_REGIONS_AND_LATENT_PROCESSES_HPP
