// Include necessary headers
#include <RcppArmadillo.h>
#include <Rcpp/Benchmark/Timer.h>
#include <RcppParallel.h>
#include <iostream>
#include <mvnorm.h>
#include <pg.h>

// Rcpp annotations for dependencies
// [[Rcpp::depends(RcppArmadillo, RcppDist, RcppParallel, pg)]]
// [[Rcpp::plugins(openmp)]]

// Using namespaces for convenience
using namespace Rcpp;
using namespace RcppParallel;

#include <hpp/location_functions.hpp>
#include <hpp/checking_functions.hpp>
#include <hpp/vector_operations.hpp>
#include <hpp/matrix_operations.hpp>
#include <hpp/link_functions.hpp>
#include <hpp/generate_distributions.hpp>
#include <hpp/covariance_function.hpp>
#include <hpp/update_retrospective_gaussian_process.hpp>
#include <hpp/update_lambdastar.hpp>
#include <hpp/update_regions_and_latent_processes__parallel.hpp>
#include <hpp/update_latent_processes__parallel.hpp>
#include <hpp/update_ranges.hpp>
#include <hpp/update_gaussian_process.hpp>
#include <hpp/update_lambda.hpp>
#include <hpp/get_linear_predictor.hpp>
#include <hpp/update_log_posterior.hpp>

inline void set_seed(unsigned int seed){
  // Routine for setting seed within cpp.

  // loading R's base functions
  Environment base_env("package:base");

  // declaring seed setting function within C++
  Function set_seed_r = base_env["set.seed"];

  // setting the random seed
  set_seed_r(seed);
}


// [[Rcpp::export]]
NumericVector whichTile(
    arma::mat centers,
    arma::mat points){
  // Function whichTile.
  // Args: centers, points
  // Returns: NumericVector
  
  if(points.n_cols > 2){
    arma::uvec two_first = {0, 1};
    points = points.cols(two_first);
  }
  
  arma::mat pos = arma::join_vert(centers, points);
  int L = centers.n_rows;
  int n = points.n_rows;
  double dx,dy;
  NumericMatrix distm(n, L);
  NumericVector mins(n);
  for(int i = L; i < n + L; i++){
    for(int j = 0; j < L; j++){
      dx = pos(i, 0) - pos(j, 0);
      dy = pos(i, 1) - pos(j, 1);
      distm(i - L, j) = sqrt(dx*dx + dy*dy);
    }
    mins(i - L) = which_min(distm.row(i - L));
  }
  return(mins + 1);
  
}


// [[Rcpp::export]]
std::string addLeadingZeros(int value, int width) {
  // Function addLeadingZeros.
  // Args: value, width
  // Returns: std::string
  std::string result = std::to_string(value);
  int aux = result.size();
  while (aux < width) {
    result = "0" + result;
    aux = result.size();
  }
  return result;
}

// [[Rcpp::export]]
double mcmc(
    arma::mat Y,
    int L,
    double H,
    double W,
    bool regions_estimated,
    arma::mat regions_init_centers,
    double regions_proposal_radius,
    double regions_proposal_multiplier,
    double regions_proposal_probability,
    int regions_neighbors_number,
    int regions_updates,
    bool lambdastar_estimated,
    arma::vec lambdastar_init,
    arma::vec lambdastar_prior_a,
    arma::vec lambdastar_prior_b,
    std::string link_function,
    bool gaussian_processes_estimated,
    arma::vec gaussian_processes_means,
    arma::vec gaussian_processes_variances,
    arma::vec gaussian_processes_ranges,
    bool ranges_estimated,
    bool additional_locations__lp_if,
    arma::mat additional_locations,
    bool lambdastar_ordered = false,
    double range_prior_a = 1.5,
    double range_prior_b = 0.5,
    NumericVector ranges_proposal_sd = NumericVector(),
    double gaussian_processes_exponent = 1.9,
    bool intensity_function_estimated = false,
    int intensity_function_grid_size = 100,
    int intensity_function_thin = 1,
    int ncores = 1,
    std::string path_to_save = "",
    double niter = 1000,
    double niter_to_save = 1000,
    int min_iter = 0,
    bool adaptation = false,
    double adaptation_inferior_limit = 0.2,
    double adaptation_superior_limit = 0.3,
    NumericVector adaptation_multiplier = NumericVector::create(0.75, 1.5),
    int seed = 1,
    bool continuation = false,
    double stopped_saving_at = 0,
    NumericMatrix Y_saved = NumericMatrix(),
    NumericVector N_saved = NumericVector(),
    NumericMatrix BKtilda_saved = NumericMatrix(),
    NumericVector Ktilda_saved = NumericVector(),
    List C11_saved = R_NilValue,
    List C11i_saved = R_NilValue,
    List CK_saved = R_NilValue,
    List CKi_saved = R_NilValue,
    List dist_Y_saved = R_NilValue
){
  Timer timer;
  timer.step("");
  double tot_time;
  int counter = 1;
  arma::vec tt;
  arma::mat aux;

  // ---------------------------------------------------------------------------
  // Basic checks --------------------------------------------------------------

  if (check__link_function(link_function) == false) {
    stop("Invalid link function!");
  }

  if ((static_cast<int>(niter) % static_cast<int>(niter_to_save)) != 0) {
    stop("niter_to_save must be a multiple of niter.");
  }

  // ---------------------------------------------------------------------------
  // Defining components -------------------------------------------------------

  set_seed(seed);

  arma::uvec two_first = {0, 1};
  arma::uvec beta = {2};

  int n = Y.n_rows;

  // arma::mat Y(n, 5);
  // Y.col(0) = x locations;
  // Y.col(1) = y locations;
  // Y.col(2) = GP;
  // Y.col(3) = tiles;
  // Y.col(4) = process indicator;

  if (Y.n_cols < 5) {
    
    Y = Y.cols(two_first);
    arma::vec tiles = whichTileCpp(regions_init_centers, Y);

    Y.insert_cols(Y.n_cols, 3);
    Y.col(2) = arma::zeros(n);
    Y.col(3) = tiles;
    Y.col(4) = arma::ones(n);
    
  }


  int niter_max;
  int niter_int = niter;
  int stopped_saving_at_int = stopped_saving_at;

  double U_taxa = 0;
  arma::vec range_taxa = arma::zeros(L);
  double niter_inicial = niter_to_save;

  bool keep_adapting_U = false;
  Rcpp::LogicalVector keep_adapting_range(L);
  bool keep_adapting_range_agg = false;

  List list__regions_and_processes, list__latent_processes, list__range, list_l;
  std::string status;

  arma::mat term1, term2, BKtilda, BKtilda_l;
  List C11(L), C11i(L), CK(L), CKi(L), list__dist_Y(L), list__dist_Y_Ytilda(L);

  arma::mat Ytilda(0, 5), Z(0, 5);
  arma::vec N, Ntilda(L), M(L), K(L), Ktilda(L);

  // ---------------------------------------------------------------------------
  // MCMC Quantities -----------------------------------------------------------

  double vol_S = H * W;

  // lambdastar
  arma::mat chain__lambdastar(L, niter_to_save);

  if (lambdastar_ordered) {
    IntegerVector int_order = order(lambdastar_init);
    arma::vec lambdastar_aux = lambdastar_init;
    arma::mat regions_init_aux = regions_init_centers;

    for (int ll = 0; ll < L; ll++) {
      int row_index = int_order[ll];
      lambdastar_init(ll) = lambdastar_aux(row_index);
      regions_init_centers.row(ll) = regions_init_aux.row(row_index);
    }
}
  arma::vec lambdastar_prop = lambdastar_init;

  // regions
  arma::cube chain__regions(L, 2, niter_to_save);
  arma::mat U_prop = regions_init_centers;
  int U_acc = 0, U_acc_last = 0;
  arma::vec range_acc_last = arma::zeros(L);
  double acceptance_rate__U;

  // additional locations
  int n_add = additional_locations.n_rows;
  arma::mat additional_locs_i(n_add, 3);
  arma::mat chain__additional_locations__lp(n_add, niter_to_save);
  arma::mat chain__additional_locations__if(n_add, niter_to_save);
  arma::mat chain__additional_locations__regions(n_add, niter_to_save);

  // ranges
  arma::mat chain__ranges(L, niter_to_save);
  arma::vec range_prop = gaussian_processes_ranges;
  arma::vec range_proposal_sd = Rcpp::as<arma::vec>(ranges_proposal_sd);
  arma::vec range_log_prior(L);
  arma::vec range_acc_aux = arma::zeros(L);
  arma::vec range_acc = arma::zeros(L);
  arma::vec acceptance_rate__range;

  // intensity function
  arma::mat grid = expand_grid(ceil(sqrt(intensity_function_grid_size)), W, H);
  arma::vec lambda = arma::zeros(grid.n_rows);
  arma::vec squared_lambda = arma::zeros(grid.n_rows);
  arma::vec lambda_i(grid.n_rows);
  double total_lambda = 0;
  arma::mat intensity_function_mean;
  arma::mat squared_intensity_function_mean;

  // log likelihood
  double one_cell_grid_area = (vol_S / grid.n_rows);
  arma::vec chain__log_likelihood(niter_to_save);
  arma::vec chain__integrated_if(niter_to_save);
  arma::vec chain__sum_log_lambda_y(niter_to_save);
  arma::mat Y_aux;
  double sum_log_lambda_y;

  // log posterior
  arma::vec chain__log_posterior(niter_to_save);
  arma::vec gp_log_dens(L);
  double log_posterior_i;

  // ---------------------------------------------------------------------------
  // Inicial configuration -----------------------------------------------------

  if (continuation == false) {
    arma::uvec inds_l;
    arma::mat Y_l, dist0, dist0_l, C11_l, C11i_l;

    // indicating the region where the data in inside
    N = nTileCpp(Y.col(3), L);

    // indicating the process Y_l
    Y.col(4) = arma::ones(n);

    // distance matrix of the data
    dist0 = dmatrix(Y);

    // generating the gaussian processes at Y_l
    for(int l = 0; l < L; l++){
      // getting the corresponding data
      inds_l = find(Y.col(3) == (l + 1));
      Y_l = Y.rows(inds_l);

      // autocorrelation function
      dist0_l = dist0.submat(inds_l, inds_l);
      C11_l = cov_function(
        gaussian_processes_variances(l),
        gaussian_processes_ranges(l),
        gaussian_processes_exponent,
        dist0_l);
      C11_l = (C11_l + C11_l.t()) / 2.0;
      C11i_l = inv_sympd_2(C11_l);

      // saving the covariance matrices (there is no thinned events)
      C11[l] = C11_l;
      C11i[l] = C11i_l;
      CK[l] = C11_l;
      CKi[l] = C11i_l;
      list__dist_Y[l] = dist0_l;
}

    BKtilda = Y;
    Ktilda = N;

    list__latent_processes = update_latent_processes(
      regions_init_centers, lambdastar_init, BKtilda, Ktilda,
      gaussian_processes_means,
      gaussian_processes_variances,
      gaussian_processes_ranges,
      gaussian_processes_exponent,
      list__dist_Y, C11, C11i, CK, CKi, L, H, W, gaussian_processes_estimated,
      link_function, 1);

    Ytilda = Rcpp::as<arma::mat>(list__latent_processes[0]);
    Ntilda = Rcpp::as<arma::vec>(list__latent_processes[1]);

    Z = Rcpp::as<arma::mat>(list__latent_processes[2]);
    M = Rcpp::as<arma::vec>(list__latent_processes[3]);

    K = N + Ntilda + M;

    BKtilda = Rcpp::as<arma::mat>(list__latent_processes[4]);
    Ktilda = Rcpp::as<arma::vec>(list__latent_processes[5]);

    CK = list__latent_processes[6];
    CKi = list__latent_processes[7];

    list__dist_Y_Ytilda = list__latent_processes[8];
} else{
    Y = Rcpp::as<arma::mat>(Y_saved);
    N = Rcpp::as<arma::vec>(N_saved);

    BKtilda = Rcpp::as<arma::mat>(BKtilda_saved);
    Ktilda = Rcpp::as<arma::vec>(Ktilda_saved);

    C11 = C11_saved;
    C11i = C11i_saved;
    CK = CK_saved;
    CKi = CKi_saved;

    list__dist_Y = dist_Y_saved;
}

  // ---------------------------------------------------------------------------
  // Saving initial quantities -------------------------------------------------

  if (continuation == false) {
    std::ofstream initial_lambdastar(
        path_to_save + "initial__lambdastar.txt");
    initial_lambdastar << lambdastar_prop;
    initial_lambdastar.close();

    std::ofstream initial_regions(
        path_to_save + "initial__regions.txt");
    initial_regions << U_prop;
    initial_regions.close();

    std::ofstream outfile_add_locations(
        path_to_save + "initial__additional_locations.txt");
    outfile_add_locations << additional_locations;
    outfile_add_locations.close();

    std::ofstream initial_grid(
        path_to_save + "initial__grid.txt");
    initial_grid << grid;
    initial_grid.close();

    std::ofstream initial_niter_to_save(
        path_to_save + "initial__niter_to_save.txt");
    initial_niter_to_save << niter_to_save;
    initial_niter_to_save.close();
}

  std::ofstream initial_niter(
      path_to_save + "initial__niter.txt");
  initial_niter << niter;
  initial_niter.close();

  // ---------------------------------------------------------------------------
  // MCMC ----------------------------------------------------------------------

  int i_aux = stopped_saving_at;
  std::string i_str;
  arma::vec width_aux = {
    5, static_cast<double>(
        std::to_string(static_cast<int>(niter / niter_to_save)).size())};
  int width = max(width_aux);

  for (int i = stopped_saving_at_int + 1; i <= niter; ++i) {
    // -------------------------------------------------------------------------

    list__latent_processes = update_latent_processes(
      U_prop, lambdastar_prop, BKtilda, Ktilda,
      gaussian_processes_means,
      gaussian_processes_variances,
      range_prop,
      gaussian_processes_exponent,
      list__dist_Y, C11, C11i, CK, CKi, L, H, W, gaussian_processes_estimated,
      link_function, 1);

    Ytilda = Rcpp::as<arma::mat>(list__latent_processes[0]);
    Ntilda = Rcpp::as<arma::vec>(list__latent_processes[1]);

    Z = Rcpp::as<arma::mat>(list__latent_processes[2]);
    M = Rcpp::as<arma::vec>(list__latent_processes[3]);

    K = N + Ntilda + M;

    BKtilda = Rcpp::as<arma::mat>(list__latent_processes[4]);
    Ktilda = Rcpp::as<arma::vec>(list__latent_processes[5]);

    CK = list__latent_processes[6];
    CKi = list__latent_processes[7];

    list__dist_Y_Ytilda = list__latent_processes[8];

    // -------------------------------------------------------------------------

    if (lambdastar_estimated) {
      lambdastar_prop = update_lambdastar(
        lambdastar_prior_a, lambdastar_prior_b,
        K, vol_S, L, lambdastar_ordered);

      chain__lambdastar.col(i - i_aux - 1) = lambdastar_prop;
}

    // -------------------------------------------------------------------------

    if (regions_estimated) {
      for(int rep = 0; rep < regions_updates; rep++){
        list__regions_and_processes = update_regions_and_latent_processes(
          U_prop, regions_proposal_radius,
          regions_proposal_multiplier,
          regions_proposal_probability,
          regions_neighbors_number,
          Y, N, Ytilda, Ntilda, Z, M,
          gaussian_processes_means,
          gaussian_processes_variances,
          range_prop,
          gaussian_processes_exponent,
          BKtilda, CK, CKi,
          lambdastar_prop, L, H, W, gaussian_processes_estimated,
          link_function, ncores);

        status = Rcpp::as<std::string>(list__regions_and_processes[0]);

        if (status == "Accepted"){
          U_prop = Rcpp::as<arma::mat>(list__regions_and_processes[1]);
          N = Rcpp::as<arma::vec>(list__regions_and_processes[2]);
          Ntilda = Rcpp::as<arma::vec>(list__regions_and_processes[3]);
          M = Rcpp::as<arma::vec>(list__regions_and_processes[4]);
          Y = Rcpp::as<arma::mat>(list__regions_and_processes[5]);
          Ytilda = Rcpp::as<arma::mat>(list__regions_and_processes[6]);
          Z = Rcpp::as<arma::mat>(list__regions_and_processes[7]);
          C11 = list__regions_and_processes[8];
          C11i = list__regions_and_processes[9];
          CK = list__regions_and_processes[10];
          CKi = list__regions_and_processes[11];
          BKtilda = Rcpp::as<arma::mat>(list__regions_and_processes[12]);
          list__dist_Y = list__regions_and_processes[13];
          list__dist_Y_Ytilda = list__regions_and_processes[14];

          K = N + Ntilda + M;
          Ktilda = N + Ntilda;
          U_acc += 1;
} else if (status == "Accepted without changing processes"){
          U_prop = Rcpp::as<arma::mat>(list__regions_and_processes[1]);
          U_acc += 1;
}
}

      chain__regions.slice(i - i_aux - 1) = U_prop;
}

    // -------------------------------------------------------------------------

    if (gaussian_processes_estimated){
      for(int l = 0; l < L; l++){
        if (Ktilda(l) > 0){
          arma::uvec indices = find(BKtilda.col(3) == (l + 1));

          arma::vec beta_l = BKtilda(indices, beta);

          arma::vec betaKtilda_l = update_beta_l(
            N(l), Ntilda(l), CK[l], gaussian_processes_means(l),
            beta_l, CKi[l], link_function);

          BKtilda(indices, beta) = betaKtilda_l;
}
}

      Y = BKtilda.rows(find(BKtilda.col(4) == 1));
      Ytilda = BKtilda.rows(find(BKtilda.col(4) == 2));
}

    // -------------------------------------------------------------------------

    if (ranges_estimated) {
      list__range = update_ranges(
        gaussian_processes_means,
        gaussian_processes_variances,
        range_prop,
        gaussian_processes_exponent,
        range_prior_a,
        range_prior_b,
        range_proposal_sd,
        BKtilda,
        Ktilda,
        list__dist_Y_Ytilda,
        CK,
        CKi,
        C11,
        C11i,
        N,
        L);

      range_prop = Rcpp::as<arma::vec>(list__range[0]);
      CK = list__range[1];
      CKi = list__range[2];
      C11 = list__range[3];
      C11i = list__range[4];
      range_log_prior = Rcpp::as<arma::vec>(list__range[5]);
      gp_log_dens = Rcpp::as<arma::vec>(list__range[6]);
      range_acc_aux = Rcpp::as<arma::vec>(list__range[7]);

      range_acc += range_acc_aux;

      chain__ranges.col(i - i_aux - 1) = range_prop;
} else {
      chain__ranges.col(i - i_aux - 1) = range_prop;
}

    // -------------------------------------------------------------------------

    Y_aux = BKtilda.rows(find(BKtilda.col(4) == 1));

    sum_log_lambda_y =  sum(
      log(subsetVector(lambdastar_prop, Y_aux.col(3))) +
        log_F(link_function, Y_aux.col(2)));

    chain__sum_log_lambda_y(i - i_aux - 1) = sum_log_lambda_y;

    if (intensity_function_estimated){
      if ((i % intensity_function_thin) == 0) {
        lambda_i = update_lambda(
          grid,
          BKtilda,
          Ktilda,
          U_prop,
          lambdastar_prop,
          gaussian_processes_means,
          gaussian_processes_variances,
          range_prop,
          gaussian_processes_exponent,
          CKi,
          L,
          gaussian_processes_estimated,
          link_function,
          ncores);

        lambda += lambda_i;
        squared_lambda += pow(lambda_i, 2);
        total_lambda += 1;

        chain__log_likelihood(i - i_aux - 1) = (
          - one_cell_grid_area * sum(lambda_i)) + sum_log_lambda_y;

        chain__integrated_if(i - i_aux - 1) = (
          one_cell_grid_area * sum(lambda_i));
}
}

    // -------------------------------------------------------------------------

    if (additional_locations__lp_if){
      additional_locs_i = get_linear_predictor(
        BKtilda, lambdastar_prop, additional_locations, link_function);

      chain__additional_locations__lp.col(i - i_aux - 1) =
        additional_locs_i.col(0);

      chain__additional_locations__if.col(i - i_aux - 1) =
        additional_locs_i.col(1);

      chain__additional_locations__regions.col(i - i_aux - 1) =
        additional_locs_i.col(2);
}

    // -------------------------------------------------------------------------

    log_posterior_i = update_log_posterior(
      K,
      BKtilda,
      Ktilda,
      gaussian_processes_means,
      CK,
      lambdastar_prop,
      lambdastar_prior_a,
      lambdastar_prior_b,
      U_prop,
      range_log_prior,
      gp_log_dens,
      vol_S,
      L,
      lambdastar_estimated,
      regions_estimated,
      gaussian_processes_estimated,
      ranges_estimated,
      link_function);

    chain__log_posterior(i - i_aux - 1) = log_posterior_i;

    // -------------------------------------------------------------------------

    if ((i - i_aux) == niter_to_save) {
      i_str = addLeadingZeros(static_cast<int>(i / niter_to_save), width);

      // Chains
      std::ofstream outfile_lambdastar(
          path_to_save + "chain__lambdastar__" + i_str + ".txt");
      outfile_lambdastar << chain__lambdastar;
      outfile_lambdastar.close();

      std::ofstream outfile_range(
          path_to_save + "chain__range__" + i_str + ".txt");
      outfile_range << chain__ranges;
      outfile_range.close();

      std::ofstream outfile_regions(
          path_to_save + "chain__regions__" + i_str + ".txt");
      outfile_regions << chain__regions;
      outfile_regions.close();

      std::ofstream outfile_add_gp(
          path_to_save + "chain__additional_locations__lp__" + i_str + ".txt");
      outfile_add_gp << chain__additional_locations__lp;
      outfile_add_gp.close();

      std::ofstream outfile_add_if(
          path_to_save + "chain__additional_locations__if__" + i_str + ".txt");
      outfile_add_if << chain__additional_locations__if;
      outfile_add_if.close();

      std::ofstream outfile_add_regions(
          path_to_save + "chain__additional_locations__regions__" + i_str + ".txt");
      outfile_add_regions << chain__additional_locations__regions;
      outfile_add_regions.close();

      std::ofstream outfile_log_posterior(
          path_to_save + "chain__log_posterior__" + i_str + ".txt");
      outfile_log_posterior << chain__log_posterior;
      outfile_log_posterior.close();

      std::ofstream outfile_log_likelihood(
          path_to_save + "chain__log_likelihood__" + i_str + ".txt");
      outfile_log_likelihood << chain__log_likelihood;
      outfile_log_likelihood.close();

      std::ofstream outfile_integrated_if(
          path_to_save + "chain__integrated_if__" + i_str + ".txt");
      outfile_integrated_if << chain__integrated_if;
      outfile_integrated_if.close();

      std::ofstream outfile_sum_log_lambda_y(
          path_to_save + "chain__sum_log_lambda_y__" + i_str + ".txt");
      outfile_sum_log_lambda_y << chain__sum_log_lambda_y;
      outfile_sum_log_lambda_y.close();

      intensity_function_mean = arma::join_rows(grid, lambda/total_lambda);
      std::ofstream outfile_if(
          path_to_save + "intensity_function_mean__" + i_str + ".txt");
      outfile_if << intensity_function_mean;
      outfile_if.close();
      lambda = arma::zeros(grid.n_rows);

      squared_intensity_function_mean = arma::join_rows(
        grid, squared_lambda/total_lambda);
      std::ofstream outfile_if2(
          path_to_save + "squared_intensity_function_mean__" + i_str + ".txt");
      outfile_if2 << squared_intensity_function_mean;
      outfile_if2.close();
      squared_lambda = arma::zeros(grid.n_rows);

      total_lambda = 0;

      // Acceptance rate
      if (regions_estimated) {
        acceptance_rate__U = U_acc/(niter_inicial * regions_updates);
        std::ofstream outfile_acceptance_rate(
            path_to_save + "acceptance_rate__regions__" + i_str + ".txt");
        outfile_acceptance_rate << acceptance_rate__U;
        outfile_acceptance_rate.close();
      }

      if (ranges_estimated) {
        acceptance_rate__range = range_acc / niter_inicial;
        std::ofstream outfile_acceptance_rate(
            path_to_save + "acceptance_rate__range__" + i_str + ".txt");
        outfile_acceptance_rate << acceptance_rate__range;
        outfile_acceptance_rate.close();
      }

      // Elapsed time
      timer.step("");
      tt = Rcpp::as<arma::vec>(timer);
      tot_time = (tt(counter) - tt(counter - 1))/1e+9;
      std::ofstream outfile_time(
          path_to_save + "elapsed_time__" + i_str + ".txt");
      outfile_time << tot_time;
      outfile_time.close();
      counter += 1;

      // Files to continue estimating
      std::ofstream aux_lambdastar(
          path_to_save + "auxiliar__lambdastar__" + i_str + ".txt");
      aux_lambdastar << lambdastar_prop;
      aux_lambdastar.close();

      std::ofstream aux_regions(
          path_to_save + "auxiliar__regions__" + i_str + ".txt");
      aux_regions << U_prop;
      aux_regions.close();

      std::ofstream aux_range(
          path_to_save + "auxiliar__range__" + i_str + ".txt");
      aux_range << range_prop;
      aux_range.close();

      std::ofstream aux_Y(
          path_to_save + "auxiliar__Y__" + i_str + ".txt");
      aux_Y << Y;
      aux_Y.close();

      std::ofstream aux_N(
          path_to_save + "auxiliar__N__" + i_str + ".txt");
      aux_N << N;
      aux_N.close();

      std::ofstream aux_BKtilda(
          path_to_save + "auxiliar__BKtilda__" + i_str + ".txt");
      aux_BKtilda << BKtilda;
      aux_BKtilda.close();

      std::ofstream aux_Ktilda(
          path_to_save + "auxiliar__Ktilda__" + i_str + ".txt");
      aux_Ktilda << Ktilda;
      aux_Ktilda.close();

      for(int l = 0; l < L; l++){
        if (gaussian_processes_estimated) {
          if (N(l) > 0){
            aux = Rcpp::as<arma::mat>(list__dist_Y[l]);
            std::ofstream aux_dist_Y(
                path_to_save + "auxiliar__dist_Y_" + std::to_string(l) +
                  "__" + i_str + ".txt");
            aux_dist_Y << aux;
            aux_dist_Y.close();

            aux = Rcpp::as<arma::mat>(C11[l]);
            std::ofstream aux_C11(
                path_to_save + "auxiliar__C11_" + std::to_string(l) +
                  "__" + i_str + ".txt");
            aux_C11 << aux;
            aux_C11.close();

            aux = Rcpp::as<arma::mat>(C11i[l]);
            std::ofstream aux_C11i(
                path_to_save + "auxiliar__C11i_" + std::to_string(l) +
                  "__" + i_str + ".txt");
            aux_C11i << aux;
            aux_C11i.close();
}

          if (Ktilda(l) > 0) {
            aux = Rcpp::as<arma::mat>(CK[l]);
            std::ofstream aux_CK(
                path_to_save + "auxiliar__CK_" + std::to_string(l) +
                  "__" + i_str + ".txt");
            aux_CK << aux;
            aux_CK.close();

            aux = Rcpp::as<arma::mat>(CKi[l]);
            std::ofstream aux_CKi(
                path_to_save + "auxiliar__CKi_" + std::to_string(l) +
                  "__" + i_str + ".txt");
            aux_CKi << aux;
            aux_CKi.close();
}
}
}
}

    // -------------------------------------------------------------------------
    // Adapting radius ---------------------------------------------------------

    if (adaptation) {
      if(i == niter){
        U_taxa = U_acc / (niter_inicial * regions_updates);
        range_taxa = range_acc / niter_inicial;
      }

      niter_max = std::max(min_iter + 0.0, niter_int + 0.0);

      Rprintf("\rAdapt. iteration: %d/%d ", i, niter_max);

      if (regions_estimated) {
        Rprintf("| U radius: %f | Accep. rate U: %f",
                regions_proposal_radius, U_taxa);
}

      if (ranges_estimated) {
        Rprintf(" | Range sd: %f", range_proposal_sd(0));

        for (int ll = 1; ll < L; ++ll) {
          Rprintf(", %f", range_proposal_sd(ll));
        }

        Rprintf(" | Accep. rate range: %f", range_taxa(0));
        for (int ll = 1; ll < L; ++ll) {
          Rprintf(", %f", range_taxa(ll));
        }
}

      if(i == niter){
        if (regions_estimated) {
          if (U_taxa < adaptation_inferior_limit) {
            regions_proposal_radius =
              regions_proposal_radius*adaptation_multiplier[0];
            keep_adapting_U = true;
          } else if (U_taxa > adaptation_superior_limit) {
            regions_proposal_radius =
              regions_proposal_radius*adaptation_multiplier[1];
            keep_adapting_U = true;
          } else {
            keep_adapting_U = false;
          }
          U_acc_last = U_acc;
          U_acc = 0;
}

        if (ranges_estimated) {
          for (int ll = 0; ll < L; ++ll) {
            if (range_taxa(ll) < adaptation_inferior_limit) {
              range_proposal_sd(ll) =
                range_proposal_sd(ll) * adaptation_multiplier[0];
              keep_adapting_range(ll) = true;
            } else if (range_taxa(ll) > adaptation_superior_limit) {
              range_proposal_sd(ll) =
                range_proposal_sd(ll) * adaptation_multiplier[1];
              keep_adapting_range(ll) = true;
            } else {
              keep_adapting_range(ll) = false;
            }
          }
          range_acc_last = range_acc;
          range_acc = arma::zeros(L);

          keep_adapting_range_agg = (sum(keep_adapting_range) > 0);
}

        if (keep_adapting_U ||
            keep_adapting_range_agg ||
            (niter_int < min_iter)){
          niter += niter_inicial;
          niter_int += niter_inicial;
          i_aux += niter_to_save;
}
}
} else{
      if ((i - i_aux) == niter_to_save) {
        U_acc = 0;
        range_acc = arma::zeros(L);

        // Increasing the auxiliary counter
        i_aux += niter_to_save;
}

      Rprintf("\rIteration: %d/%d", i, niter_int);
}
}

  if (adaptation) {
    U_acc = U_acc_last;
    std::ofstream outfile_radius(
        path_to_save + "final__U_rad.txt");
    outfile_radius << regions_proposal_radius;
    outfile_radius.close();

    range_acc = range_acc_last;
    std::ofstream outfile_range(
        path_to_save + "final__range_proposal_sd.txt");
    outfile_range << range_proposal_sd;
    outfile_range.close();
}

  return 0;
}
