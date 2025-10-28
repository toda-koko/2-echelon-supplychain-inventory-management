# Two-Echelon Supply Chain

This repository contains implementations for a two-echelon supply chain environment, including environment files (`env`), registration files (`register`), and training scripts (`train`).

## Contents

There are three types of environments provided:

* **Multi-agent (with information sharing)**
* **Multi-agent (without information sharing)**
* **Centralized single-agent**

The multi-agent implementations use **DQN (Deep Q-Network)** [1] and **VDN (Value-Decomposition Networks)** [2].
The centralized single-agent implementation uses **Value Iteration**.

Visualization code for plotting learning curves is also included.

## Python version & Dependencies

* Tested with **Python 3.9+**.
* Required libraries include:

  * `gymnasium`
  * `numpy`
  * `torch`
  * `random`
  * `matplotlib`
  * (and other standard scientific Python packages)

You can install the main dependencies with pip (example):

```bash
pip install gymnasium numpy torch matplotlib
```

If a `requirements.txt` file is provided in the repository, use:

```bash
pip install -r requirements.txt
```

## Limitations

* For the **multi-agent (with information sharing)** and **centralized single-agent** setups, changing parameters such as `n_echelons` or `max_inventory` can cause the state space to **explode**, leading to a large increase in computational cost. Please be careful when modifying these parameters.
* Demand is modeled as **stochastic (random)** while lead times are **fixed**. For more realistic experiments, consider modeling variable lead times or more complex demand processes.

## Disclaimer

This code is provided **for educational purposes only**.
The author is **not responsible** for any damages, losses, defects, or malfunctions that may arise from using this code.

## References

1. Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., Graves, A., et al. (2015).
   **Human-level control through deep reinforcement learning.**
   *Nature, 518*(7540), 529–533.
   [Link](https://www.nature.com/articles/nature14236)

2. Sunehag, P., Lever, G., Gruslys, A., Czarnecki, W. M., Zambaldi, V., Tuyls, K., & others (2017).
   **Value-decomposition networks for cooperative multi-agent learning.**
   *arXiv preprint arXiv:1706.05296.*
   [Link](https://arxiv.org/abs/1706.05296)
