library(dplyr)
library(ggplot2)
library(mclust)
library(paletteer)
library(parallel)
library(Rcpp)
library(stringr)
library(tidyr)

sourceCpp("functions/main___mcmc.cpp")


# -----------------------------------------------------------------------------
# Reading Data ----------------------------------------------------------------

dataset_name = 'example1'
Y = read.table(
  file = paste0("datasets/", dataset_name, ".txt")) %>% 
  as.matrix()
colnames(Y) = NULL


# -----------------------------------------------------------------------------
# Output directories ----------------------------------------------------------

path_main = paste0("results/", dataset_name, "/")
path_adaptation = paste0(path_main, "01__adaptation/")
path_estimation = paste0(path_main, "02__estimation/")
path_chains = paste0(path_main, "03__chains/")

for (p in c(path_main, path_adaptation, path_estimation, path_chains)) {
  if (!file.exists(p)) dir.create(p, recursive = TRUE)
}


# -----------------------------------------------------------------------------
# Initialization --------------------------------------------------------------

L = 2
grid_size = 75 * 75

ncores = detectCores(logical = FALSE) - 1

# Regions
clustering = Mclust(Y, G = L)
U_init = clustering$parameters$mean %>% t() %>% .[, 1:2] %>% as.matrix()

# Lambdastar
locations_per_region = whichTile(U_init, Y) %>% table() %>% as.vector()

area_per_region = deldir::tile.list(
  deldir::deldir(U_init, rw = c(0, 10, 0, 10))
) %>%
  lapply(\(x) x$area) %>%
  unlist() %>%
  as.vector()

lambdastar_init = locations_per_region / area_per_region


# -----------------------------------------------------------------------------
# Running MCMC Adaptation -----------------------------------------------------

mcmc(
  Y = Y,
  L = L,
  H = 10,
  W = 10,

  path_to_save = path_adaptation,
  niter = 1000,
  niter_to_save = 1000,
  adaptation = TRUE,
  adaptation_inferior_limit = 0.25,
  adaptation_superior_limit = 0.45,
  seed = 1,

  regions_estimated = TRUE,
  regions_init_centers = U_init,
  regions_proposal_radius = 0.1,
  regions_proposal_multiplier = 2,
  regions_proposal_probability = 0.05,
  regions_neighbors_number = min(3, L),
  regions_updates = 1,

  lambdastar_estimated = TRUE,
  lambdastar_init = lambdastar_init,
  lambdastar_prior_a = rep(0.001, L),
  lambdastar_prior_b = rep(0.001, L),

  link_function = 'sigmoid',

  gaussian_processes_estimated = TRUE,
  gaussian_processes_means = rep(0, L),
  gaussian_processes_variances = rep(2^2, L),
  gaussian_processes_ranges = rep(0.5, L),

  ranges_estimated = FALSE,
  range_prior_a = 1.5,
  range_prior_b = 0.5,

  additional_locations__lp_if = FALSE,
  additional_locations = matrix(ncol = 2),

  intensity_function_estimated = FALSE,
  intensity_function_grid_size = grid_size,
  intensity_function_thin = 10,

  ncores = ncores)


# -----------------------------------------------------------------------------
# Running MCMC ----------------------------------------------------------------

last = list.files(path_adaptation, "auxiliar__lambdastar__") %>%
  sort() %>% tail(1) %>%
  str_split("__") %>% unlist() %>% tail(1) %>%
  str_replace(".txt", "")

U_rad_adapted = scan(
  paste0(path_adaptation, 'final__U_rad.txt'))

lambdastar_init = scan(
  paste0(path_adaptation, 'auxiliar__lambdastar__', last, '.txt'))

U_init = read.table(
  paste0(path_adaptation, 'auxiliar__regions__', last, '.txt')) %>%
  as.matrix()

Y_init = read.table(
  paste0(path_adaptation, 'auxiliar__Y__', last, '.txt')) %>%
  as.matrix()

niter_to_save = 1000

mcmc(
  Y = Y_init,
  L = L,
  H = 10,
  W = 10,

  path_to_save = path_estimation,
  niter = 11000,
  niter_to_save = niter_to_save,
  adaptation = FALSE,
  seed = 1,

  regions_estimated = TRUE,
  regions_init_centers = U_init,
  regions_proposal_radius = U_rad_adapted,
  regions_proposal_multiplier = 2,
  regions_proposal_probability = 0.05,
  regions_neighbors_number = min(3, L),
  regions_updates = 1,

  lambdastar_estimated = TRUE,
  lambdastar_init = lambdastar_init,
  lambdastar_prior_a = rep(0.001, L),
  lambdastar_prior_b = rep(0.001, L),

  link_function = 'sigmoid',

  gaussian_processes_estimated = TRUE,
  gaussian_processes_means = rep(0, L),
  gaussian_processes_variances = rep(2^2, L),
  gaussian_processes_ranges = rep(0.5, L),

  ranges_estimated = FALSE,
  range_prior_a = 1.5,
  range_prior_b = 0.5,

  additional_locations__lp_if = FALSE,
  additional_locations = matrix(ncol = 2),

  intensity_function_estimated = TRUE,
  intensity_function_grid_size = grid_size,
  intensity_function_thin = 10,

  ncores = ncores)


# -----------------------------------------------------------------------------
# Treating results ------------------------------------------------------------

# Lambdastar ------------------------------------------------------------------
all_files = list.files(path = path_estimation, pattern = "chain__lambdastar")
txt_files = all_files[grepl('.txt', all_files)] %>% sort()

chain__lambdastar = NULL
for (f in txt_files) {
  aux = read.table(file = paste0(path_estimation, f)) %>% as.matrix() %>% t()
  chain__lambdastar = rbind(chain__lambdastar, aux)
}

colnames(chain__lambdastar) = paste0('lambdastar_', seq(1, L))
chain__lambdastar = chain__lambdastar %>%
  as.data.frame() %>%
  mutate(iteration = row_number()) %>%
  pivot_longer(cols = starts_with('lambdastar_')) %>%
  select(name, iteration, value) %>%
  arrange(name, iteration)

saveRDS(object = chain__lambdastar,
        file = paste0(path_chains, "chain__lambdastar.rds"))

# Intensity Function ----------------------------------------------------------
all_files = list.files(path = path_estimation, pattern = "intensity_function")
txt_files = all_files[
  grepl('.txt', all_files) & !grepl("squared", all_files)] %>% sort()

chain__intensity_function = NULL
for (i in 1:length(txt_files)) {
  aux = read.table(file = file.path(path_estimation, txt_files[i])) %>%
    as.matrix() %>% cbind(iteration = i * niter_to_save)
  chain__intensity_function = rbind(chain__intensity_function, aux)
}

chain__intensity_function = chain__intensity_function %>%
  as.data.frame() %>%
  select(iteration, x = V1, y = V2, value = V3)

saveRDS(object = chain__intensity_function,
        file = paste0(path_chains, "chain__intensity_function.rds"))


# -----------------------------------------------------------------------------
# Graphs ----------------------------------------------------------------------

chain__lambdastar %>% 
  ggplot(aes(x = iteration, y = value)) +
  geom_line() +
  facet_wrap(~name, scale = "free") + 
  theme_minimal()

palette = colorRampPalette(c("white", paletteer_c("ggthemes::Blue", 7)))(100)
chain__intensity_function %>% 
  summarise(IF = mean(value), .by = c(x, y)) %>% 
  ggplot() +
  geom_tile(aes(x = x, y = y, fill = IF)) +
  scale_fill_gradientn(colors = palette) +
  coord_fixed() +
  theme_minimal()
