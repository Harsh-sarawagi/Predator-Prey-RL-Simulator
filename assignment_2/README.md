# EE765 Assignment 2 - Policy Gradient (REINFORCE)

## Requirements  

Install the required libraries:

```
pip install torch matplotlib numpy
```

---

## File Structure

```
src/
  main.py
  policy_network.py
  gradient_estimate.py
  simple_sga.py
  adam_train.py
  plots_utils.py
  simulator.py
outputs/
  Adam Learning Curve.png
```
---

## How to Run  

- From this assignment directory, run `python src/main.py`.

## Output  

- The code trains the policy using:
  - Simple SGA  
  - Adam optimizer  

- Learning curves are saved as:

```
SGD Learning Curve.png
Adam Learning Curve.png
```

The project uses the same layout as Assignment 1:

```text
src/      Python source files and the main entry point
docs/     Assignment report
outputs/  Generated figures and results
```
 



