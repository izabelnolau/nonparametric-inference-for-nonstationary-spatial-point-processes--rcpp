#ifndef UPDATE_LAMBDASTAR_HPP
#define UPDATE_LAMBDASTAR_HPP

arma::vec update_lambdastar(arma::vec lambdastar_prior_a,
                            arma::vec lambdastar_prior_b,
                            arma::vec K,
                            double vol_S,
                            int L,
                            bool lambdastar_ordered){
  // Function update_lambdastar.
  // Args: lambdastar_prior_a, lambdastar_prior_b, K, vol_S, L, lambdastar_ordered
  // Returns: arma::vec
  List result(2);
  arma::vec lambdastar_prop(L);
  bool restriction;

  for(int l = 0; l < L; l++){
    lambdastar_prop(l) = R::rgamma(lambdastar_prior_a(l) + K(l),
                    1/(lambdastar_prior_b(l) + vol_S));

    if (lambdastar_prop(l) == 0){
      lambdastar_prop(l) += pow(10, -10) * (l + 1);
    }
}

  if (lambdastar_ordered) {
    restriction = isNotOrdered(lambdastar_prop, L);

    while (restriction) {
      for(int l = 0; l < L; l++){
        lambdastar_prop(l) = R::rgamma(lambdastar_prior_a(l) + K(l),
                        1/(lambdastar_prior_b(l) + vol_S));

        if (lambdastar_prop(l) == 0){
          lambdastar_prop(l) += pow(10, -10) * (l + 1);
        }
}

      restriction = isNotOrdered(lambdastar_prop, L);
}
}

  return lambdastar_prop;
}

#endif // UPDATE_LAMBDASTAR_HPP
