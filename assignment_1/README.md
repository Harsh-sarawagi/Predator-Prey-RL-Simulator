# EE765 Assignment 1: Predator-Prey Reinforcement Learning

This repository contains the implementation of a Predator-Prey grid world modeled as a **Markov Decision Process (MDP)**. The project includes policy evaluation, optimal control using Value Iteration and Policy Iteration, and transition kernel estimation via sampling.

## Structure

```text
src/      Python source files and question entry points
docs/     Assignment report
outputs/  Generated figures and results
```

---

## Prerequisites

To run this code, you need **Python 3** and the following libraries:

- `numpy`
- `scipy` (for sparse matrix operations)
- `matplotlib`

Install dependencies using:

```bash
pip install numpy scipy matplotlib
```

## Running the Code

The project is organized into three main scripts corresponding to each question of the assignment:

- `question1_graph.py`
- `question2_graph.py`
- `question3_graph.py`

Each script is self-contained and generates the required plots for its respective question.

To reproduce the results, navigate to the project directory and execute the desired script individually:

```bash
cd src
python question1_graph.py
python question2_graph.py
python question3_graph.py
```

