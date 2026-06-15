#ifndef COVARIANCE_FUNCTION_HPP
#define COVARIANCE_FUNCTION_HPP

arma::mat cov_function(
    double s20,
    double t20,
    double exponent,
    arma::mat dist){
  // Calculates the covariance matrix for a given distance matrix (alternative formulation).
  // Parameters:
  //   s20 - The variance parameter (sigma^2).
  //   t20 - The range parameter (phi).
  //   exponent - The exponent for the scaled distance term.
  //   dist - The distance matrix.
  // Returns: A covariance matrix (arma::mat) computed from the given scaled distances.

  arma::mat S = s20 * exp(-pow(dist / t20, exponent));

  return S;
}

#endif // COVARIANCE_FUNCTION_HPP
