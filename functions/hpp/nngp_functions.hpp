#ifndef NNGP_HPP
#define NNGP_HPP

arma::mat sortbyc(arma::mat M, int c) {
  // Return the matrix M sorted in ascending order by column c

  arma::uvec sorted_indices = arma::sort_index(M.col(c));

  arma::mat sorted_M = M.rows(sorted_indices);

  return sorted_M;
}

arma::vec seq(double a, double b) {
  // Function that creates a sequence from a to b

  // Create an arma::vec of size (b - a + 1)
  arma::vec vector(b - a + 1);

  // Fill the vector with the sequence from a to b
  for (int i = 0; i <= (b - a); ++i) {
    vector(i) = a + i; // Set the ith element
  }

  return vector;
}

// [[Rcpp::export]]
arma::mat expand_grid_from_vectors(
    arma::vec vec1,
    arma::vec vec2){
  // Function expand_grid_from_vectors.
  // Args: vec1, vec2
  // Returns: arma::mat
  int n1 = vec1.n_rows;
  int n2 = vec2.n_rows;

  // Create an arma::mat to store combinations
  arma::mat result(n1 * n2, 2);

  // Generate all combinations
  int idx = 0;
  for (int i = 0; i < n1; ++i) {
    for (int j = 0; j < n2; ++j) {
      result(idx, 0) = vec1(i);
      result(idx, 1) = vec2(j);
      ++idx;
    }
  }

  return(result);
}
// [[Rcpp::export]]
arma::uvec get_location_neighbors_in_reference_set(
    const arma::vec& location,
    const arma::mat& reference_set,
    const arma::vec& seq_W,
    const arma::vec& seq_H,
    int nW,
    int nH,
    double d,
    int n_neighbors){
  // Function get_location_neighbors_in_reference_set.
  // Args: location, reference_set, seq_W, seq_H, nW, nH, d, n_neighbors
  // Returns: arma::uvec
  double x = location(0);
  double y = location(1);

  arma::mat ind0 = arma::zeros(nW + 1, 2);
  ind0(0, 0) = x;
  ind0(0, 1) = 1;
  ind0.submat(1, 0, nW, 0) = seq_W;
  ind0 = sortbyc(ind0, 0);

  arma::mat ind1 = arma::zeros(nH + 1, 2);
  ind1(0, 0) = y;
  ind1(0, 1) = 1;
  ind1.submat(1, 0, nH, 0) = seq_H;
  ind1 = sortbyc(ind1, 0);

  double ref_ind0 = index_max(ind0.col(1));
  double ref_ind1 = index_max(ind1.col(1));

  double ind_min, ind_max;
  ind_min = std::max(0.0, ref_ind0 - d);
  ind_max = std::min(nW - 1.0, ref_ind0 + d);
  if (ind_min == 0) {
    ind_max = std::min(nW - 1.0, 2 * d);
  } else if (ind_max == nW - 1.0) {
    ind_min = std::max(0.0, nW - 1.0 - 2 * d + 1);
  }
  arma::vec seq_ind0 = seq(ind_min, ind_max);
  int m0 = seq_ind0.n_rows;

  ind_min = std::max(0.0, ref_ind1 - d);
  ind_max = std::min(nW - 1.0, ref_ind1 + d);
  if (ind_min == 0) {
    ind_max = std::min(nW - 1.0, 2 * d);
  } else if (ind_max == nW - 1.0) {
    ind_min = std::max(0.0, nW - 1.0 - 2 * d + 1);
  }

  arma::vec seq_ind1 = seq(ind_min, ind_max);
  int m1 = seq_ind1.n_rows;

  arma::mat ind0_reshaped = repmat(nW * seq_ind0, m1, 1); // Reshape to m0 * m1
  ind0_reshaped = arma::sort(ind0_reshaped); // Sort in ascending order

  arma::mat ind1_reshaped = repmat(seq_ind1, m0, 1); // Reshape ind1 to m0 * m1
  arma::mat ind_combined = ind0_reshaped + ind1_reshaped;
  arma::uvec ind_uvec = arma::conv_to<arma::uvec>::from(ind_combined.col(0));

  arma::mat reference_set_aux = reference_set.rows(ind_uvec);
  arma::vec col_x = reference_set_aux.col(0);
  arma::vec col_y = reference_set_aux.col(1);
  arma::vec distances =
    arma::sqrt(arma::square(x - col_x) + arma::square(y - col_y));

  arma::uvec index_distances = ind_uvec(arma::sort_index(distances));

  arma::uvec result = index_distances.subvec(0, n_neighbors - 1);

  return result;
}

arma::vec sampling_conditional_nngp(
    arma::mat locations,
    int n_locations,
    arma::mat reference_set,
    arma::vec reference_set_gp,
    const arma::vec& seq_W,
    const arma::vec& seq_H,
    int nW,
    int nH,
    int n_neighbors,
    double d,
    double mu0,
    double s20,
    double t20,
    double gaussian_processes_exponent,
    int ncores) {
  // Function sampling_conditional_nngp.
  // Args: locations, n_locations, reference_set, reference_set_gp, seq_W, seq_H, nW, nH, n_neighbors, d, mu0, s20, t20, gaussian_processes_exponent, ncores
  // Returns: arma::vec
  omp_set_num_threads(ncores);

  arma::vec result(n_locations);

  arma::uvec two_first = {0, 1};
  locations = locations.cols(two_first);

#pragma omp parallel
{
#pragma omp for
  for (int i = 0; i < n_locations; ++i) {
    arma::vec location = locations.row(i).t();

    arma::uvec index_neighbors = get_location_neighbors_in_reference_set(
      location, reference_set, seq_W, seq_H, nW, nH, d, n_neighbors);

    arma::mat filtered_reference_set = reference_set.rows(index_neighbors);

    arma::mat dist = dmatrix(join_vert(location.t(),
                                       filtered_reference_set));

    arma::vec dist_to_location = dist.submat(1, 0, n_neighbors, 0);
    if (arma::any(dist_to_location == 0)) {
      location = location + rnorm_cpp(2, 0, 0.001);
      dist = dmatrix(join_vert(location.t(),
                               filtered_reference_set));
    }

    arma::mat S = cov_function(s20, t20, gaussian_processes_exponent, dist);

    arma::mat S12 = S.submat(0, 1, 0, n_neighbors);

    arma::mat S22 = S.submat(1, 1, n_neighbors, n_neighbors);
    S22 = (S22 + S22.t()) / 2.0;
    arma::mat S22i = inv_sympd_2(S22);

    double mu = mu0 + arma::as_scalar(
      S12 * S22i * reference_set_gp(index_neighbors));
    double var = s20 - arma::as_scalar(S12 * S22i * S12.t());
    double gp = R::rnorm(mu, sqrt(var));

    result(i) = gp;

    // }
}
}

if (result.has_nan()) {
  stop("Function sampling_conditional_nngp generated a nan value.");
}

return result;
}

arma::vec sampling_conditional_pcnngp(
    arma::mat locations,
    int n_locations,
    arma::mat reference_set,
    arma::vec reference_set_gp,
    int n_neighbors,
    double mu0,
    double s20,
    double t20,
    double gaussian_processes_exponent,
    arma::mat squares_neighbors_indexes,
    arma::mat squares_bounds,
    int n_squares,
    int ncores) {
  // Function sampling_conditional_pcnngp.
  // Args: locations, n_locations, reference_set, reference_set_gp, n_neighbors, mu0, s20, t20, gaussian_processes_exponent, squares_neighbors_indexes, squares_bounds, n_squares, ncores
  // Returns: arma::vec
  omp_set_num_threads(ncores);

  arma::vec result(n_locations);

  arma::uvec two_first = {0, 1};
  locations = locations.cols(two_first);

  arma::uvec square_indicator(n_locations);

#pragma omp parallel for
  for (int i = 0; i < n_locations; ++i) {
    arma::uvec index = arma::find(
      (squares_bounds.col(0) <= locations(i, 0)) %
        (squares_bounds.col(2) <= locations(i, 1)) %
        (((squares_bounds.col(1) > locations(i, 0)) %
        (squares_bounds.col(3) > locations(i, 1))) +
        ((squares_bounds.col(1) == locations(i, 0)) %
        (squares_bounds.col(3) > locations(i, 1))) +
        ((squares_bounds.col(1) > locations(i, 0)) %
        (squares_bounds.col(3) == locations(i, 1))) +
        ((squares_bounds.col(1) == locations(i, 0)) %
        (squares_bounds.col(3) == locations(i, 1)))));

    if (index.size() == 0) {
      Rcout << locations.row(i);
}

    square_indicator(i) = index(0);
}

  arma::uvec relevant_squares = arma::unique(square_indicator);
  int n_relevant_squares = relevant_squares.n_elem;

#pragma omp parallel for
  for (int k = 0; k < n_relevant_squares; ++k) {
    int i = relevant_squares(k);

    arma::uvec square_indicator_filtered = find(square_indicator == i);
    int nloci = square_indicator_filtered.n_elem;

    arma::mat locations_in_square = locations.rows(square_indicator_filtered);

    arma::uvec filter = find(squares_neighbors_indexes.col(0) == i);

    arma::mat squares_neighbors_indexes_filtered =
      squares_neighbors_indexes.rows(filter);

    arma::uvec index_neighbors = arma::conv_to<arma::uvec>::from(
      squares_neighbors_indexes_filtered.col(1));

    arma::mat filtered_reference_set = reference_set.rows(index_neighbors);

    arma::mat dist = dmatrix(join_vert(filtered_reference_set,
                                       locations_in_square));

    arma::mat S = cov_function(s20, t20, gaussian_processes_exponent, dist);

    arma::mat S11 = S.submat(
      n_neighbors, n_neighbors,
      n_neighbors + nloci - 1, n_neighbors + nloci - 1);

    arma::mat S12 = S.submat(
      n_neighbors, 0, n_neighbors + nloci - 1, n_neighbors - 1);

    arma::mat S22 = S.submat(0, 0, n_neighbors - 1, n_neighbors - 1);
    S22 = (S22 + S22.t()) / 2.0;
    arma::mat S22i = inv_sympd_2(S22);

    arma::vec mu = mu0 + S12 * S22i * (reference_set_gp(index_neighbors) - mu0);
    arma::mat var = S11 - S12 * S22i * S12.t();
    arma::vec gp = rmvnorm(nloci, mu, var);

    result.rows(square_indicator_filtered) = gp;
}

  if (result.has_nan()) {
    stop("Function sampling_conditional_pcnngp generated a nan value.");
  }

  return result;
}

arma::mat aggregate_by_xy(const arma::mat& Y, int digits = 6) {
  // Function aggregate_by_xy.
  // Args: Y, 6
  // Returns: arma::mat
  using namespace std;

  unordered_map<string, pair<tuple<double, double>, vector<double>>> groups;

  double scale = pow(10.0, digits);

  for (size_t i = 0; i < Y.n_rows; ++i) {
    double x = round(Y(i, 0) * scale) / scale;
    double y = round(Y(i, 1) * scale) / scale;
    double z = Y(i, 2);

    string key = to_string(x) + "_" + to_string(y);

    if (groups.find(key) == groups.end()) {
      groups[key] = {make_tuple(x, y), vector<double>()};
    }

    groups[key].second.push_back(z);
  }

  // Prepare result
  arma::mat result(groups.size(), 3);
  size_t idx = 0;
  for (const auto& g : groups) {
    auto [x, y] = g.second.first;
    const vector<double>& vals = g.second.second;

    double mean_z = accumulate(vals.begin(), vals.end(), 0.0) / vals.size();

    result(idx, 0) = x;
    result(idx, 1) = y;
    result(idx, 2) = mean_z;
    ++idx;
  }

  return result;
}

double log_dnorm_nngp(
    arma::mat reference_set,
    int reference_set_size,
    arma::vec reference_set_gp,
    arma::mat locations,
    int n_locations,
    arma::vec locations_gp,
    arma::mat reference_set_neighbors_indexes,
    arma::mat reference_set_scale_factor,
    arma::vec reference_set_conditional_variances,
    const arma::vec& seq_W,
    const arma::vec& seq_H,
    int nW,
    int nH,
    int n_neighbors,
    double d,
    double mu0,
    double s20,
    double t20,
    double gaussian_processes_exponent,
    int ncores) {
  // Function log_dnorm_nngp.
  // Args: reference_set, reference_set_size, reference_set_gp, locations, n_locations, locations_gp, reference_set_neighbors_indexes, reference_set_scale_factor, reference_set_conditional_variances, seq_W, seq_H, nW, nH, n_neighbors, d, mu0, s20, t20, gaussian_processes_exponent, ncores
  // Returns: double
  omp_set_num_threads(ncores);

  double result;

  arma::uvec two_first = {0, 1};
  locations = locations.cols(two_first);

  arma::vec log_dnorm__reference_set(reference_set_size);
  arma::vec log_dnorm__ystar = arma::zeros(n_locations);

  log_dnorm__reference_set(0) =
    R::dnorm(reference_set_gp(0),
             mu0, sqrt(reference_set_conditional_variances(0)), FALSE);

#pragma omp parallel
{
#pragma omp for
  for (int i = 1; i < reference_set_size; ++i) {
    // Getting indexes associated to location i
    arma::uvec filter = find(reference_set_neighbors_indexes.col(0) == i);

    // Filtering neighbor indexes
    arma::mat reference_set_neighbors_indexes_filtered =
      reference_set_neighbors_indexes.rows(filter);

    arma::uvec indexes = arma::conv_to<arma::uvec>::from(
      reference_set_neighbors_indexes_filtered.col(1));

    // Filtering the scale factor
    filter = find(reference_set_scale_factor.col(0) == i);

    arma::mat reference_set_scale_factor_filtered =
      reference_set_scale_factor.rows(filter);

    arma::vec scale_factor = reference_set_scale_factor_filtered.col(1);

    double mu = mu0 + arma::as_scalar(
      scale_factor.t() * reference_set_gp(indexes));
    double sd = sqrt(reference_set_conditional_variances(i));

    log_dnorm__reference_set(i) = R::dnorm(reference_set_gp(i), mu, sd, TRUE);
}

  if (n_locations > 0) {
#pragma omp for
    for (int i = 0; i < n_locations; ++i) {
      arma::vec location = locations.row(i).t();

      arma::uvec index_neighbors = get_location_neighbors_in_reference_set(
        location, reference_set, seq_W, seq_H, nW, nH, d, n_neighbors);

      arma::mat filtered_reference_set = reference_set.rows(index_neighbors);

      arma::mat dist = dmatrix(join_vert(location.t(),
                                         filtered_reference_set));

      arma::mat S = cov_function(s20, t20, gaussian_processes_exponent, dist);

      arma::mat S12 = S.submat(0, 1, 0, n_neighbors);

      arma::mat S22 = S.submat(1, 1, n_neighbors, n_neighbors);
      S22 = (S22 + S22.t()) / 2.0;
      arma::mat S22i = inv_sympd_2(S22);

      double mu = mu0 + arma::as_scalar(
        S12 * S22i * reference_set_gp(index_neighbors));
      double sd = sqrt(s20 - arma::as_scalar(S12 * S22i * S12.t()));

      log_dnorm__ystar(i) = R::dnorm(locations_gp(i), mu, sd, TRUE);
}
}
}

result = sum(log_dnorm__reference_set) + sum(log_dnorm__ystar);

if (std::isnan(result)) {
  stop("Function log_dnorm_nngp generated a nan value.");
}

return result;
}

double log_dnorm_pcnngp(
    const arma::mat& reference_set,
    const int reference_set_size,
    const arma::vec& reference_set_gp,
    arma::mat locations,
    const int n_locations,
    const arma::vec& locations_gp,
    const arma::mat& reference_set_neighbors_indexes,
    const arma::mat& reference_set_scale_factor,
    const arma::vec& reference_set_conditional_variances,
    const int n_neighbors,
    const double mu0,
    const double s20,
    const double t20,
    const double gaussian_processes_exponent,
    const arma::mat& squares_neighbors_indexes,
    const arma::mat& squares_bounds,
    const int n_squares,
    const int ncores) {
  // Function log_dnorm_pcnngp.
  // Args: reference_set, reference_set_size, reference_set_gp, locations, n_locations, locations_gp, reference_set_neighbors_indexes, reference_set_scale_factor, reference_set_conditional_variances, n_neighbors, mu0, s20, t20, gaussian_processes_exponent, squares_neighbors_indexes, squares_bounds, n_squares, ncores
  // Returns: double
  omp_set_num_threads(ncores);

  double result;

  arma::uvec two_first = {0, 1};
  locations = locations.cols(two_first);

  arma::vec log_dnorm__reference_set(reference_set_size);
  arma::vec log_dnorm__squares = arma::zeros(n_squares);

  log_dnorm__reference_set(0) =
    R::dnorm(reference_set_gp(0),
             mu0, sqrt(reference_set_conditional_variances(0)), FALSE);

#pragma omp parallel for
  for (int i = 1; i < reference_set_size; ++i) {
    // Getting indexes associated to location i
    arma::uvec filter = find(reference_set_neighbors_indexes.col(0) == i);

    // Filtering neighbor indexes
    arma::mat reference_set_neighbors_indexes_filtered =
      reference_set_neighbors_indexes.rows(filter);

    arma::uvec indexes = arma::conv_to<arma::uvec>::from(
      reference_set_neighbors_indexes_filtered.col(1));

    // Filtering the scale factor
    filter = find(reference_set_scale_factor.col(0) == i);

    arma::mat reference_set_scale_factor_filtered =
      reference_set_scale_factor.rows(filter);

    arma::vec scale_factor = reference_set_scale_factor_filtered.col(1);

    double mu = mu0 + arma::as_scalar(
      scale_factor.t() * reference_set_gp(indexes));
    double sd = sqrt(reference_set_conditional_variances(i));

    log_dnorm__reference_set(i) = R::dnorm(reference_set_gp(i), mu, sd, TRUE);
}

  arma::uvec square_indicator(n_locations);

#pragma omp parallel for
  for (int i = 0; i < n_locations; ++i) {
    arma::uvec index = arma::find(
      (squares_bounds.col(0) <= locations(i, 0)) %
        (squares_bounds.col(2) <= locations(i, 1)) %
        (((squares_bounds.col(1) > locations(i, 0)) %
        (squares_bounds.col(3) > locations(i, 1))) +
        ((squares_bounds.col(1) == locations(i, 0)) %
        (squares_bounds.col(3) > locations(i, 1))) +
        ((squares_bounds.col(1) > locations(i, 0)) %
        (squares_bounds.col(3) == locations(i, 1))) +
        ((squares_bounds.col(1) == locations(i, 0)) %
        (squares_bounds.col(3) == locations(i, 1)))));

    square_indicator(i) = index(0);
}

  arma::uvec relevant_squares = arma::unique(square_indicator);
  int n_relevant_squares = relevant_squares.n_elem;

#pragma omp parallel for
  for (int k = 0; k < n_relevant_squares; ++k) {
    int i = relevant_squares(k);

    arma::uvec square_indicator_filtered = find(square_indicator == i);
    int nloci = square_indicator_filtered.n_elem;

    arma::mat locations_in_square = locations.rows(square_indicator_filtered);

    arma::uvec filter = find(squares_neighbors_indexes.col(0) == i);

    arma::mat squares_neighbors_indexes_filtered =
      squares_neighbors_indexes.rows(filter);

    arma::uvec index_neighbors = arma::conv_to<arma::uvec>::from(
      squares_neighbors_indexes_filtered.col(1));

    arma::mat filtered_reference_set = reference_set.rows(index_neighbors);

    arma::mat dist = dmatrix(join_vert(filtered_reference_set,
                                       locations_in_square));

    arma::mat S = cov_function(s20, t20, gaussian_processes_exponent, dist);

    arma::mat S11 = S.submat(
      n_neighbors, n_neighbors,
      n_neighbors + nloci - 1, n_neighbors + nloci - 1);

    arma::mat S12 = S.submat(
      n_neighbors, 0, n_neighbors + nloci - 1, n_neighbors - 1);

    arma::mat S22 = S.submat(0, 0, n_neighbors - 1, n_neighbors - 1);
    S22 = (S22 + S22.t()) / 2.0;
    arma::mat S22i = inv_sympd_2(S22);

    arma::vec mu = mu0 + S12 * S22i * (reference_set_gp(index_neighbors) - mu0);
    arma::mat var = S11 - S12 * S22i * S12.t();

    arma::vec locations_gp_filtered = locations_gp(square_indicator_filtered);

    log_dnorm__squares(i) = dmvnorm_to_double(
      locations_gp(square_indicator_filtered), mu, var, true);
}

  result = sum(log_dnorm__reference_set) + sum(log_dnorm__squares);

  if (std::isnan(result)) {
    stop("Function log_dnorm_pcnngp generated a nan value.");
  }

  return result;
}

#endif // NNGP_HPP
