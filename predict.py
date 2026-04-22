import numpy as np
import re

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def load_weights():
    with open("weights.txt", "r") as f:
        text = f.read()

    numbers = list(map(float, re.findall(r"[-+]?\d*\.\d+|\d+", text)))

    W1 = np.array(numbers[:15]).reshape((3,5))
    W2 = np.array(numbers[15:19]).reshape((1,4))

    return W1, W2

def load_scalers():
    mins = np.loadtxt("mins.csv", delimiter=",")
    maxs = np.loadtxt("maxs.csv", delimiter=",")
    return mins, maxs

def normalize(x, mins, maxs):
    return (x - mins) / (maxs - mins)

def predict(x):
    W1, W2 = load_weights()
    mins, maxs = load_scalers()

    x = normalize(np.array(x), mins, maxs)
    x = np.insert(x, 0, 1)  # bias

    hidden = sigmoid(np.dot(W1, x))
    hidden = np.insert(hidden, 0, 1)

    output = sigmoid(np.dot(W2, hidden))

    return output

if __name__ == "__main__":
    sample = [39.1, 18.7, 181, 3750]

    result = predict(sample)
    print("Salida:", result)

    if result < 0.33:
        print("Adelie")
    elif result < 0.66:
        print("Chinstrap")
    else:
        print("Gentoo")