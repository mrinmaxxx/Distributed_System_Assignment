# Distributed Matrix Multiplication

A Python project that compares **normal matrix multiplication on one computer** with **distributed matrix multiplication across two computers**.

The matrix dimension and the number of CPU cores used on each computer are entered by the user when the program runs. The project uses NumPy for matrix multiplication and Python sockets to send part of the work to a second computer.

## 1. Project idea

For two square matrices A and B of size N × N, the program calculates:

\[
C = A \times B
\]

It performs the operation in two ways:

1. **Normal approach:** One computer calculates the complete result.
2. **Distributed approach:** The coordinator divides the rows of matrix A into two parts. The coordinator calculates one part, while the worker computer calculates the other part. Both calculations happen at the same time, and the worker sends its result back.

The program checks that the normal and distributed results are equal (within a small floating-point tolerance).

## 2. Project structure

```text
distributed-matrix-multiplication/
│
├── coordinator.py       # Runs on computer 1; creates matrices and compares timings
├── worker.py            # Runs on computer 2; calculates its assigned rows
├── requirements.txt     # Required Python packages
├── .gitignore
└── README.md
```

## 3. Requirements

- Python 3.9 or newer
- Two computers connected to the same network (LAN or Wi-Fi)
- NumPy
- threadpoolctl

Install the dependencies on **both computers**:

```bash
pip install -r requirements.txt
```

If you do not have the project folder on the worker computer, copy or clone the repository there and install the requirements.

## 4. How to run the project

### Step 1: Find the worker computer's IP address

The worker computer is the second computer.

On Windows, open Command Prompt and run:

```bash
ipconfig
```

Look for the IPv4 Address of the active Wi-Fi or Ethernet adapter.

On Linux, run:

```bash
hostname -I
```

Use the worker computer's private/local IP address, for example `192.168.1.25`. This is only an example; use the actual address shown on your computer.

### Step 2: Start the worker

On **computer 2**, open a terminal in the project folder and run:

```bash
python worker.py
```

By default, the worker listens on port `5001`. Keep this terminal open while the experiment is running.

To use a different port:

```bash
python worker.py --port 5002
```

If the operating system firewall asks whether Python can accept network connections, allow access on your private network. If the coordinator cannot connect, check that both computers are on the same network and that the worker's listening port is allowed through the firewall.

### Step 3: Start the coordinator

On **computer 1**, open another terminal in the project folder and run:

```bash
python coordinator.py
```

Enter the requested values:

- Matrix dimension: for example, `1000` means a 1000 × 1000 matrix.
- Coordinator cores: number of CPU cores/threads to use on computer 1.
- Worker cores: number of CPU cores/threads to use on computer 2.
- Worker IP: the actual local IP address of computer 2.
- Worker port: press Enter to use the default `5001`.
- Timing runs: choose whether to repeat the test and calculate an average.

Example input:

```text
Enter matrix dimension (N for N x N): 1000
Enter number of cores for this computer: 4
Enter number of cores for the worker computer: 4
Enter the worker computer's IP address: 192.168.1.25
Enter worker port [5001]:
Run more than once for an average? (y/N): y
Number of timing runs [1]: 3
```

The IP address and core counts above are examples only. Enter values that match your own computers.

## 5. Understanding the output

The program displays:

- Average normal execution time
- Average distributed execution time
- Worker calculation time for the final run
- Speedup
- Result verification

Speedup is calculated as:

\[
\text{Speedup} =
\frac{\text{Normal execution time}}
{\text{Distributed execution time}}
\]

For example, if normal multiplication takes 8 seconds and distributed multiplication takes 5 seconds:

\[
\text{Speedup} = \frac{8}{5} = 1.6
\]

This means the distributed version is 1.6 times as fast for that test.

`Result verification: PASSED` means both approaches produced matching results within the selected floating-point tolerance.

## 6. How the work is divided

Suppose the matrix dimension is 1000:

- Computer 1 calculates rows 0–499 of matrix A multiplied by B.
- Computer 2 calculates rows 500–999 of matrix A multiplied by B.
- The coordinator joins the two partial results to form the final matrix C.

For an odd matrix dimension, the program divides the rows as evenly as possible; the worker receives the extra row.

## 7. Important points about performance

Distributed multiplication is **not guaranteed to be faster**. The coordinator must send the worker its part of matrix A and the complete matrix B, then receive the partial result. Network speed and data-transfer time can reduce or remove the benefit of using a second computer.

For a useful comparison:

- Use the same matrix dimension for both approaches.
- Use computers connected to the same stable network.
- Close unnecessary applications.
- Run each test more than once and compare the average.
- Test multiple dimensions, such as 300, 500, 1000, and 1500.
- Record the CPU model, RAM, number of cores, and network type for both computers.

The normal approach uses the selected number of cores on the coordinator. The distributed approach uses the selected number of cores on both computers.

The timings are for the matrix multiplication experiment, not a complete benchmark of every possible distributed computing framework.

## 8. Technologies used

- **Python:** Main programming language
- **NumPy:** Matrix creation and multiplication
- **Sockets:** Communication between the two computers
- **threadpoolctl:** Limits the number of CPU threads used by the numerical library

