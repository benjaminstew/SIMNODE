# SIMNODE  
This repo contains implementations of:  
- the Neural ODE training framework outlined in the paper ["A simultaneous framework for training neural ODEs using full discretization
and large-scale nonlinear programming"](https://www.sciencedirect.com/science/article/pii/S0959152426002179?ref=pdf_download&fr=RR-2&rr=a4f18efbac8b4188). It reframes Neural ODE training as a large-scale NLP discretized via collocation, which is solved using IPOPT. See src/models/simultaneous/node_pyomo_mono.
- an Alternating Direction Method of Multipliers (ADMM) extension of the training algorithm which allows training on large datasets of time series, see src/models/simultaneous/node_pyomo_admm & admm.
- baseline sequential (solver-in-the-loop) Neural ODE training algorithms in PyTorch. Uses stochastic mini-batching with Adam optimization. See src/models/sequential. 

First benchmark is a simulation of a fed-batch cell culture bioreactor (data/fedbatch_reactor).

Experiments are run from the repo root with the scripts in experiments/:
- `experiments/training.py`: the core. `run_training(method, train_trajs, test_trajs, settings)` trains one model (`mono`, `knotted_mono`, `admm` or `seq`) on trajectories from a benchmark's loader and returns its results.
- `python -m experiments.run_single`: one training run of one model.
- `python -m experiments.run_scaling_sweep`: training-set size sweep with repeats, over several models.
- `python -m experiments.plot_predictions`: predictions of a trained model against test trajectories.
- `python -m experiments.plot_test_mse_vs_params`: final test MSE against the number of network parameters, one point per results file.

Each benchmark folder under data/ holds only its system, data generator, loader and data. 

