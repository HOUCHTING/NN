# NN

A small single-header neural network in C (`NN.h`), trained on
MNIST-style CSV data by `main.c` (784 -> 20 -> 20 -> 10, ReLU hidden
layers, softmax output, single-sample SGD).

## Build

```sh
./train.sh        # clang -std=c11 -Wall -Wextra -O2 main.c -o main -lm
```

## Data

`train.csv` is not included in this repository. Each row is:

```
label,pixel0,pixel1,...,pixel783
```

- `label` is an integer in `[0, 9]`.
- Pixels are raw values in `[0, 255]`; they are normalized to `[0, 1]`
  inside the forward pass.
- A header row (`label,pixel0,...`) is optional and is skipped if present.

## Run

```sh
./main                    # reads ../train.csv, 100000 SGD steps
./main path/to/train.csv  # explicit data file
./main train.csv 5000     # explicit data file and step count
NN_SEED=42 ./main train.csv   # reproducible weight initialization
```

Cost is printed every 1000 steps. At the end the network's output for
one training sample is printed next to its one-hot label.
