import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def plot_curve(data, title, output_dir="outputs"):
    smooth_data=np.convolve(data, np.ones(25)/25, mode='valid')
    plt.figure()
    plt.plot(smooth_data)
    plt.xlabel("Iterations")
    plt.ylabel("Reward")
    plt.title(title)
    plt.grid()
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path / (title + ".png"))
    plt.close()


if __name__ == "__main__":
    plot_curve([1,2,3,2,4], "Test Plot")