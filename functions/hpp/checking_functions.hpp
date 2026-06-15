#ifndef CHECKING_FUNCTIONS_HPP
#define CHECKING_FUNCTIONS_HPP

bool check__link_function(std::string link_function) {
  // Checks if the provided link function name is valid.
  //
  // Parameters:
  //   link_function - A string containing the name of the link function.
  //
  // Returns: A boolean indicating whether the link function is "probit" or "sigmoid".

  return (link_function == "probit" || link_function == "sigmoid");
}

bool check_BKtilda(const arma::mat& BKtilda) {
  // Checks if the fifth column of the BKtilda matrix contains only valid indicator values (1 or 2).
  //
  // Parameters:
  //   BKtilda - A reference to the BKtilda matrix (arma::mat) containing the latent processes indicators.
  //
  // Returns: A boolean indicating whether all elements in the fifth column are either 1 or 2.
  // Check if the matrix has at least 5 columns

  // Extract the fifth column
  arma::vec column = BKtilda.col(4); // Column indices are 0-based in Armadillo

  // Check if all elements in the column are either 1 or 2
  bool valid = arma::all(column == 1 || column == 2);

  return valid;
}

#endif // CHECKING_FUNCTIONS_HPP
