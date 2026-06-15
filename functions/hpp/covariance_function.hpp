#ifndef COVARIANCE_FUNCTION_HPP
#define COVARIANCE_FUNCTION_HPP

arma::mat cov_function(
    double s20,
    double t20,
    double exponent,
    arma::mat dist){
  // Calculates the covariance matrix for a given distance matrix.
  //
  // Parameters:
  //   s20 - The variance parameter (sigma^2).
  //   t20 - The range parameter (phi).
  //   exponent - The exponent for the distance term.
  //   dist - The distance matrix.
  //
  // Returns: A covariance matrix (arma::mat) computed from the given distances.

  arma::mat S = s20 * exp(-(1 / (2 * t20)) * pow(dist, exponent));

  return S;
}

#endif // COVARIANCE_FUNCTION_HPP
