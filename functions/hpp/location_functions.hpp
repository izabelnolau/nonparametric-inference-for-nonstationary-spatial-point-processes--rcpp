#ifndef LOCATION_FUNCTIONS_HPP
#define LOCATION_FUNCTIONS_HPP

arma::mat expand_grid(
    int intensity_function_grid_size,
    int W,
    int H){
  // Function expand_grid.
  // Args: intensity_function_grid_size, W, H
  // Returns: arma::mat
  int numRows = intensity_function_grid_size * intensity_function_grid_size;

  // Create an arma::mat to store combinations
  arma::mat result(numRows, 2);

  arma::vec vec1 = arma::linspace<arma::vec>(0, W, intensity_function_grid_size);
  arma::vec vec2 = arma::linspace<arma::vec>(0, H, intensity_function_grid_size);

  // Generate all combinations
  int idx = 0;
  for (int i = 0; i < intensity_function_grid_size; ++i) {
    for (int j = 0; j < intensity_function_grid_size; ++j) {
      result(idx, 0) = vec1(i);
      result(idx, 1) = vec2(j);
      ++idx;
    }
  }

  return(result);
}

arma::uvec closer_location_parallel (
    arma::mat M1,
    arma::mat M2,
    int ncores
){
  // Function closer_location_parallel.
  // Args: M1, M2, ncores
  // Returns: arma::uvec
  omp_set_num_threads(ncores);

  int n1 = M1.n_rows;
  arma::uvec result(n1);

#pragma omp parallel for
  for (int i = 0; i < n1; ++i) {
    // Compute squared distances to all points in M2
    arma::rowvec diffs_x = M2.col(0).t() - M1(i, 0);
    arma::rowvec diffs_y = M2.col(1).t() - M1(i, 1);
    arma::rowvec dists_sq = arma::square(diffs_x) + arma::square(diffs_y);

    // Index of the minimum distance
    result(i) = dists_sq.index_min();
  }

  return result;
}

NumericVector whichTileCpp(
    arma::mat centers,
    arma::mat points){
  // Function whichTileCpp.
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

arma::vec nTileCpp(
    arma::vec tiles,
    int L){
  // Function nTileCpp.
  // Args: tiles, L
  // Returns: arma::vec
  arma::vec kl(L);

  for(int l = 1; l < L; l++){
    arma::uvec ids = find(tiles == l);
    arma::vec aux = tiles(ids);
    kl(l - 1) = aux.n_elem;
  }
  kl(L - 1) = tiles.n_elem - sum(kl);

  return(kl);
}

arma::uvec sample_neigh(
    arma::mat U,
    int B,
    int L){
  // choose a random row index
  int rand_idx = floor(R::runif(0, L));

  // calculate distances from the chosen row to all other rows
  NumericVector dist(L);
  for (int i = 0; i < L; i++) {
    double sum = 0;
    for (int j = 0; j < 2; j++) {
      sum += pow(U(i, j) - U(rand_idx, j), 2);
    }
    dist[i] = sqrt(sum);
  }

  // find the indices of the b-1 closest rows
  NumericVector sorted_idx = clone(dist).sort();
  arma::uvec closest_idx =  Rcpp::as<arma::uvec>(match(sorted_idx, dist));

  // return the sampled index and the indices of the b-1 closest rows
  arma::uvec result =  closest_idx.subvec(0, B - 1) - 1;

  return result;
}

// Function to check if a point is inside a polygon using ray-casting algorithm
bool pointInPolygon(double x, double y, arma::mat polygon) {
  // Function pointInPolygon.
  // Args: x, y, polygon
  // Returns: bool
  int n = polygon.n_rows;
  bool inside = false;

  for (int i = 0, j = n - 1; i < n; j = i++) {
    double xi = polygon(i, 0), yi = polygon(i, 1);
    double xj = polygon(j, 0), yj = polygon(j, 1);

    if (((yi > y) != (yj > y)) &&
        (x < (xj - xi) * (y - yi) / (yj - yi) + xi)) {
      inside = !inside;
    }
}

  return inside;
}

// [[Rcpp::export]]
arma::mat filter_in_polygon(
    arma::mat locations, arma::mat polygon, int ncores) {
  // Function filter_in_polygon.
  // Args: locations, polygon, ncores
  // Returns: arma::mat
  omp_set_num_threads(ncores);

  int n = locations.n_rows;
  arma::uvec is_inside(n, arma::fill::zeros);

#pragma omp parallel
{
#pragma omp for
  for (int i = 0; i < n; ++i) {
    double x = locations(i, 0);
    double y = locations(i, 1);

    if (pointInPolygon(x, y, polygon)) {
      is_inside(i) = 1;  // Mark as inside
    }
}
}

arma::uvec indices = arma::find(is_inside);
arma::mat filtered_locations = locations.rows(indices);

return filtered_locations;
}

// [[Rcpp::export]]
List extract_vertices_and_area(
    List regions_vt,
    int L,
    arma::mat polygon,
    bool has_polygon,
    arma::mat grid,
    double area_per_square,
    int ncores) {
  // Function extract_vertices_and_area.
  // Args: regions_vt, L, polygon, has_polygon, grid, area_per_square, ncores
  // Returns: List
  NumericVector areas(L);

  std::vector<double> all_vertices_x;
  std::vector<double> all_vertices_y;
  std::vector<int> all_vertices_region;

  for(int l = 0; l < L; l++) {
    List region = regions_vt[l];

    NumericVector x = region["x"];
    NumericVector y = region["y"];

    int n = x.size();

    for (int i = 0; i < n; i++) {
      all_vertices_x.push_back(x[i]);
      all_vertices_y.push_back(y[i]);
      all_vertices_region.push_back(l);
    }

    all_vertices_x.push_back(x[0]);
    all_vertices_y.push_back(y[0]);
    all_vertices_region.push_back(l);

    areas[l] = as<double>(region["area"]);
  }

  int n_vertices = all_vertices_x.size();
  NumericMatrix all_vertices(n_vertices, 3);

  for (int i = 0; i < n_vertices; i++) {
    all_vertices(i, 0) = all_vertices_x[i];
    all_vertices(i, 1) = all_vertices_y[i];
    all_vertices(i, 2) = all_vertices_region[i];
  }

  arma::vec area_inside_polygon = arma::zeros(L);
  if (has_polygon) {
    arma::mat polygons = Rcpp::as<arma::mat>(all_vertices);
    double ngrid;
    arma::mat polygon_l, filtered_in_polygon_l, filtered_in_polygon;
    for(int l = 0; l < L; l++) {
      polygon_l = polygons.rows(find(polygons.col(2) == l));
      filtered_in_polygon_l = filter_in_polygon(grid, polygon_l, ncores);
      filtered_in_polygon = filter_in_polygon(filtered_in_polygon_l, polygon, ncores);
      ngrid = filtered_in_polygon.n_rows;
      area_inside_polygon(l) = ngrid * area_per_square;
    }
  } else {
    area_inside_polygon = areas;
  }

  return List::create(all_vertices, areas, area_inside_polygon);
}

// [[Rcpp::export]]
List vt(
    arma::mat U_init,
    double xmin,
    double xmax,
    double ymin,
    double ymax,
    int L,
    arma::mat polygon,
    bool has_polygon,
    arma::mat grid,
    double area_per_square,
    int ncores) {
  // Function vt.
  // Args: U_init, xmin, xmax, ymin, ymax, L, polygon, has_polygon, grid, area_per_square, ncores
  // Returns: List
  NumericVector rw = NumericVector::create(xmin, xmax, ymin, ymax);

  Function deldir_func = Environment("package:deldir")["deldir"];
  Function tile_list_func = Environment("package:deldir")["tile.list"];

  List deldir_result = deldir_func(
    Named("x") = U_init.col(0),
    Named("y") = U_init.col(1),
    Named("rw") = rw);

  List tiles = tile_list_func(deldir_result);

  List result = extract_vertices_and_area(
    tiles, L, polygon, has_polygon, grid, area_per_square, ncores);

  return result;
}

#endif // LOCATION_FUNCTIONS_HPP
