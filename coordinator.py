"""
Coordinator machine for comparing normal and distributed matrix multiplication.

The coordinator:
1. Creates two square matrices.
2. Measures normal multiplication on this computer.
3. Splits the rows of matrix A between this computer and a worker computer.
4. Measures the distributed calculation, including network communication.
5. Checks that both answers are the same.
"""

import pickle
import socket
import struct
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits


def receive_exactly(connection, size):
    """Read exactly 'size' bytes from a socket."""
    data = bytearray()

    while len(data) < size:
        packet = connection.recv(size - len(data))
        if not packet:
            raise ConnectionError("The worker closed the connection unexpectedly.")
        data.extend(packet)

    return bytes(data)


def send_message(connection, message):
    """Send one length-prefixed pickle message."""
    message_data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    header = struct.pack("!Q", len(message_data))
    connection.sendall(header + message_data)


def receive_message(connection):
    """Receive one length-prefixed pickle message."""
    header = receive_exactly(connection, 8)
    message_length = struct.unpack("!Q", header)[0]
    message_data = receive_exactly(connection, message_length)
    return pickle.loads(message_data)


def multiply_on_worker(worker_ip, worker_port, matrix_a_part, matrix_b, cores):
    """Send a part of A to the worker and return its result."""
    with socket.create_connection((worker_ip, worker_port), timeout=300) as connection:
        connection.settimeout(300)

        send_message(
            connection,
            {
                "matrix_a_part": matrix_a_part,
                "matrix_b": matrix_b,
                "cores": cores,
            },
        )

        response = receive_message(connection)

    if "error" in response:
        raise RuntimeError(f"Worker error: {response['error']}")

    return response["result"], response["calculation_time"]


def ask_positive_integer(message):
    while True:
        try:
            value = int(input(message))
            if value > 0:
                return value
            print("Please enter a number greater than zero.")
        except ValueError:
            print("Please enter a valid whole number.")


def main():
    print("=" * 58)
    print("       DISTRIBUTED MATRIX MULTIPLICATION")
    print("=" * 58)

    dimension = ask_positive_integer("Enter matrix dimension (N for N x N): ")
    local_cores = ask_positive_integer("Enter number of cores for this computer: ")
    worker_cores = ask_positive_integer("Enter number of cores for the worker computer: ")

    worker_ip = input("Enter the worker computer's IP address: ").strip()

    port_text = input("Enter worker port [5001]: ").strip()
    worker_port = int(port_text) if port_text else 5001

    repetitions = ask_positive_integer("Number of timing runs [1]: ") if input(
        "Run more than once for an average? (y/N): "
    ).strip().lower() == "y" else 1

    print("\nCreating matrices...")
    random_generator = np.random.default_rng(42)
    matrix_a = random_generator.random((dimension, dimension), dtype=np.float64)
    matrix_b = random_generator.random((dimension, dimension), dtype=np.float64)

    # ---------------- Normal matrix multiplication ----------------
    normal_times = []
    normal_result = None

    print("\nRunning normal matrix multiplication...")
    for run_number in range(repetitions):
        start_time = time.perf_counter()

        with threadpool_limits(limits=local_cores):
            normal_result = matrix_a @ matrix_b

        elapsed = time.perf_counter() - start_time
        normal_times.append(elapsed)
        print(f"  Run {run_number + 1}: {elapsed:.4f} seconds")

    average_normal_time = sum(normal_times) / len(normal_times)

    # ---------------- Distributed matrix multiplication ----------------
    # Split A by rows. The first half stays here; the second half goes to
    # the worker. Both computers calculate at the same time.
    split_point = dimension // 2
    local_a_part = matrix_a[:split_point, :]
    worker_a_part = matrix_a[split_point:, :]

    distributed_times = []
    distributed_result = None
    worker_calculation_time = 0.0

    print("\nRunning distributed matrix multiplication...")
    for run_number in range(repetitions):
        distributed_result = np.empty((dimension, dimension), dtype=np.float64)
        start_time = time.perf_counter()

        # Start sending/calculating on the worker while this computer
        # calculates its own part.
        with ThreadPoolExecutor(max_workers=1) as executor:
            worker_future = executor.submit(
                multiply_on_worker,
                worker_ip,
                worker_port,
                worker_a_part,
                matrix_b,
                worker_cores,
            )

            with threadpool_limits(limits=local_cores):
                local_result = local_a_part @ matrix_b

            worker_result, worker_calculation_time = worker_future.result()

        distributed_result[:split_point, :] = local_result
        distributed_result[split_point:, :] = worker_result

        elapsed = time.perf_counter() - start_time
        distributed_times.append(elapsed)
        print(f"  Run {run_number + 1}: {elapsed:.4f} seconds")

    average_distributed_time = sum(distributed_times) / len(distributed_times)

    # ---------------- Results ----------------
    results_match = np.allclose(normal_result, distributed_result, rtol=1e-10, atol=1e-10)

    print("\n" + "=" * 58)
    print("                       RESULTS")
    print("=" * 58)
    print(f"Matrix size                 : {dimension} x {dimension}")
    print(f"Coordinator cores           : {local_cores}")
    print(f"Worker cores                : {worker_cores}")
    print(f"Average normal time         : {average_normal_time:.4f} seconds")
    print(f"Average distributed time    : {average_distributed_time:.4f} seconds")
    print(f"Worker's last calculation   : {worker_calculation_time:.4f} seconds")

    if average_distributed_time > 0:
        speedup = average_normal_time / average_distributed_time
        print(f"Speedup                     : {speedup:.2f}x")

        if speedup > 1:
            print("Observation                 : Distributed approach was faster.")
        elif speedup < 1:
            print("Observation                 : Normal approach was faster.")
        else:
            print("Observation                 : Both approaches took approximately equal time.")

    print(f"Result verification         : {'PASSED' if results_match else 'FAILED'}")
    print("=" * 58)
    print("\nNote: Distributed time includes sending matrices/results over the network.")
    print("The normal run uses only the coordinator computer.")
    print("For a fair experiment, use computers on the same reliable network and")
    print("repeat the test with several matrix sizes.")


if __name__ == "__main__":
    main()
