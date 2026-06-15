# nonparametric-inference-for-nonstationary-spatial-point-processes--rcpp

**Rcpp Implementation of 'Nonparametric Inference for Nonstationary Spatial Point Processes'**  

Nolau, I., Gonçalves, F. B., & Gamerman, D. (2025). Nonparametric inference for nonstationary spatial point processes. arXiv preprint arXiv:2507.17600.

Code implemented by: Izabel Nolau.

The code enables exact Bayesian inference for nonstationary spatial Cox processes, with the models driven by multivariate Gaussian processes. The core algorithms are implemented using `Rcpp`, which integrates C++ code into R for optimized computational performance, particularly useful for large datasets and complex models.


## Folder Structure

The directory structure is organized as follows:

- `datasets/` — Input dataset files used for analysis.
- `functions/` — R helper functions and the Rcpp/C++ source (`main___mcmc.cpp`).
  - `functions/hpp/` — C++ headers used by `main___mcmc.cpp`.
- `results/<dataset_name>/` — Output of the MCMC pipeline, created automatically:
  - `01__adaptation/` — Adaptation phase output (proposal tuning, auxiliary states).
  - `02__estimation/` — Raw chains, saved incrementally as `.txt` files.
  - `03__chains/` — Processed chains saved as `.rds`.


## How to Run

To perform the MCMC analysis, follow these steps:

1. **Prepare your environment**  
   Ensure that you have R and the necessary packages installed, including `Rcpp`.

2. **Configure the script**  
   Open the `run_mcmc.R` script and adjust the configuration settings according to your needs, such as specifying the dataset and adjusting MCMC parameters.

3. **Run the script**  
   In R, execute the script. This will run the MCMC algorithm, perform the Bayesian inference, and save the results to the `results/` directory.
