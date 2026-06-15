#ifndef UPDATE_LATENT_PROCESSES_HPP
#define UPDATE_LATENT_PROCESSES_HPP

List update_latent_processes(
    arma::mat centers,
    arma::vec lambdastar,
    arma::mat BKtilda,
    arma::vec Ktilda,
    arma::vec mu0,
    arma::vec s20,
    arma::vec t20,
    double gaussian_processes_exponent,
    List list__dist_Y,
    List C11,
    List C11i,
    List CK,
    List CKi,
    int L,
    double H,
    double W,
    bool gaussian_processes_estimated,
    std::string link_function,
    int ncores){
  // Generates the latent process.
  // returns (list):
  //   Ytilda
  //   Ntilda
  //   Z
  //   M
  //   BKtilda
  //   Ktilda
  //   CK
  //   CKi

  arma::uvec two_first = {0, 1};

  // auxiliary matrices
  List Ytilda_list(L, arma::mat()), Z_list(L, arma::mat()), BKtilda_new_list(L, arma::mat());
  arma::vec Ntilda = arma::zeros(L), M = arma::zeros(L);
  arma::vec Ktilda_new = arma::zeros(L);
  List CK_new(L, arma::mat()), CKi_new(L, arma::mat()), list__dist_Y_Ytilda(L, arma::mat());

  omp_set_num_threads(ncores);

#pragma omp parallel for
  for(int l = 0; l < L; l++){
    arma::mat C11_l, C11i_l, CK_new_l, CKi_new_l, dist_Yl, dist_Yl_Ytildal;
    int Nl = 0, Ntilda_l = 0;

    arma::mat BKtilda_l = BKtilda.rows(find(BKtilda.col(3) == (l + 1)));
    int Ktilda_l = Ktilda(l);

    arma::mat Y_l = BKtilda_l.rows(find(BKtilda_l.col(4) == 1));
    Nl = Y_l.n_rows;

    int Kl = R::rpois(lambdastar(l) * H * W);
    arma::mat X_l(Kl, 2);
    X_l.col(0) = runif_cpp(Kl, 0, W);
    X_l.col(1) = runif_cpp(Kl, 0, H);

    arma::vec tiles = whichTileCpp(centers, X_l);
    arma::uvec ids_inside = find(tiles == l + 1);
    arma::uvec ids_outside = find(tiles != l + 1);

    arma::mat Z_l = X_l.rows(ids_outside);
    int M_l  = Z_l.n_rows;

    arma::mat Z_aux(M_l, 5);
    Z_aux.cols(two_first) = Z_l;
    Z_aux.col(2) = arma::ones(M_l) * arma::datum::nan;
    Z_aux.col(3) = arma::ones(M_l) * (l + 1);
    Z_aux.col(4) = arma::ones(M_l) * 3;

    Z_list[l] = Z_aux;
    M(l) = M_l;

    arma::mat W_l = X_l.rows(ids_inside);
    int W_l_nl  = W_l.n_rows;

    if (W_l_nl > 0){ // there are locations within Sl

      arma::vec Bl_W_l;

      if (gaussian_processes_estimated) {
        if (Ktilda(l) > 0) {
          if (Nl > 0) {
            dist_Yl = Rcpp::as<arma::mat>(list__dist_Y[l]);
            C11_l = Rcpp::as<arma::mat>(C11[l]);
            C11i_l = Rcpp::as<arma::mat>(C11i[l]);
          }

          Bl_W_l = update_beta_retrospective(
            W_l_nl, W_l, Ktilda_l, BKtilda_l.col(2), BKtilda_l,
            mu0(l), s20(l), t20(l), gaussian_processes_exponent,
            Rcpp::as<arma::mat>(CKi[l]));
} else{
          arma::mat C_W_l = cov_function(
            s20(l), t20(l), gaussian_processes_exponent, dmatrix(W_l));
          C_W_l = (C_W_l + C_W_l.t()) / 2.0;
          Bl_W_l = rmvnorm(W_l_nl, arma::ones(W_l_nl) * mu0(l), C_W_l);
}
} else {
        Bl_W_l = arma::ones(W_l_nl) * 100;
}

      arma::vec unretained = rbinom_cpp(W_l_nl, F(link_function, -Bl_W_l));
      arma::uvec ids_unretained = find(unretained);
      arma::mat Ytilda_l = W_l.rows(ids_unretained);
      Ntilda_l = Ytilda_l.n_rows;

      arma::mat Ytilda_aux(Ntilda_l, 5);

      if(Ntilda_l > 0) {
        Ytilda_aux.cols(two_first) = Ytilda_l;
        Ytilda_aux.col(2) = Bl_W_l(ids_unretained);
        Ytilda_aux.col(3) = arma::ones(Ntilda_l) * (l + 1);
        Ytilda_aux.col(4) = arma::ones(Ntilda_l) * 2;

        // updating Ytilda with the generated Ytilda_l
        Ytilda_list[l] = Ytilda_aux;
        Ntilda(l) = Ntilda_l;
}

      if (gaussian_processes_estimated) {
        if (Nl > 0) {
          arma::mat term1 = pow(repmat(Y_l.col(0), 1, Ntilda_l) -
            repmat(Ytilda_l.col(0).t(),Nl, 1), 2);
          arma::mat term2 = pow(repmat(Y_l.col(1), 1, Ntilda_l) -
            repmat(Ytilda_l.col(1).t(), Nl, 1), 2);

          arma::mat dist = arma::sqrt(term1 + term2);
          arma::mat C12_l = cov_function(
            s20(l), t20(l), gaussian_processes_exponent, dist);

          arma::mat dist2 = dmatrix(Ytilda_l);
          arma::mat C22_l = cov_function(
            s20(l), t20(l), gaussian_processes_exponent, dist2);

          // updating the new CK_l matrix
          CK_new_l = join_vert(join_horiz(C11_l, C12_l),
                               join_horiz(C12_l.t(), C22_l));
          CK_new_l = (CK_new_l + CK_new_l.t()) / 2.0;

          // updating the inverse of CK_l matrix
          arma::mat C22i_l_aux = C22_l - C12_l.t() * C11i_l * C12_l;
          C22i_l_aux = (C22i_l_aux + C22i_l_aux.t()) / 2.0;
          arma::mat C22i_l = inv_sympd_2(C22i_l_aux);
          arma::mat bd = C11i_l * C12_l;
          arma::mat C12i_l = -bd * C22i_l;
          CKi_new_l = join_vert(
            join_horiz(C11i_l + bd * C22i_l * bd.t(), C12i_l),
            join_horiz(C12i_l.t(), C22i_l));
          CKi_new_l = (CKi_new_l + CKi_new_l.t()) / 2.0;

          // updating list__dist_Y_Ytilda
          dist_Yl_Ytildal = join_vert(join_horiz(dist_Yl, dist),
                                      join_horiz(dist.t(), dist2));
} else if (Ntilda_l > 0) {
          arma::mat dist2 = dmatrix(Ytilda_l);
          CK_new_l = cov_function(
            s20(l), t20(l), gaussian_processes_exponent, dist2);
          CK_new_l = (CK_new_l + CK_new_l.t()) / 2.0;
          CKi_new_l = inv_sympd_2(CK_new_l);
          dist_Yl_Ytildal = dist2;
}
}

      BKtilda_new_list[l] = arma::join_cols(Y_l, Ytilda_aux);

      CK_new[l] = CK_new_l;
      CKi_new[l] = CKi_new_l;
      list__dist_Y_Ytilda[l] = dist_Yl_Ytildal;
      Ktilda_new(l) = Nl + Ntilda_l;
} else{
      BKtilda_new_list[l] = Y_l;
      Ktilda_new(l) = Nl + Ntilda_l;

      if (gaussian_processes_estimated) {
        if (Nl > 0) {
          dist_Yl = Rcpp::as<arma::mat>(list__dist_Y[l]);
          C11_l = Rcpp::as<arma::mat>(C11[l]);
          C11i_l = Rcpp::as<arma::mat>(C11i[l]);
}
}

      // empty matrices
      CK_new[l] = C11_l;
      CKi_new[l] = C11i_l;
      list__dist_Y_Ytilda[l] = dist_Yl;
}
}

  arma::mat Ytilda(0, 5), Z(0, 5), BKtilda_new(0, 5);

  for (int l = 0; l < L; l++) {
    if (Ntilda(l) > 0) {
      Ytilda = arma::join_cols(
        Ytilda, Rcpp::as<arma::mat>(Ytilda_list[l]));
    }

    if (M(l) > 0) {
      Z = arma::join_cols(
        Z, Rcpp::as<arma::mat>(Z_list[l]));
    }
    if (Ktilda_new(l) > 0) {
      BKtilda_new = arma::join_cols(
        BKtilda_new, Rcpp::as<arma::mat>(BKtilda_new_list[l]));
    }
}

  bool check = check_BKtilda(BKtilda_new);
  if (!check) { Rcpp::stop("Matrix BKtilda column 5 has problems!"); }

  return List::create(Ytilda,
                      Ntilda,
                      Z,
                      M,
                      BKtilda_new,
                      Ktilda_new,
                      CK_new,
                      CKi_new,
                      list__dist_Y_Ytilda);
}
#endif // UPDATE_LATENT_PROCESSES_HPP
