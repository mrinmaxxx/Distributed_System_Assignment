"""
Worker machine for distributed matrix multiplication.

Run this script on the second computer. It waits for a matrix chunk from
the coordinator, multiplies that chunk by matrix B, and sends the result back.
"""

import argparse
import pickle
import socket
import struct
import time

import numpy as np
from threadpoolctl import threadpool_limits


def receive_message(connection):
    """Receive one length-prefixed pickle message."""
    header = receive_exactly(connection, 8)
    message_length = struct.unpack("!Q", header)[0]
    message_data = receive_exactly(connection, message_length)
    return pickle.loads(message_data)


def receive_exactly(connection, size):
    """Read exactly 'size' bytes from a socket."""
    data = bytearray()

    while len(data) < size:
        packet = connection.recv(size - len(data))
        if not packet:
            raise ConnectionError("The connection closed before all data arrived.")
        data.extend(packet)

    return bytes(data)


def send_message(connection, message):
    """Send one length-prefixed pickle message."""
    message_data = pickle.dumps(message, protocol=pickle.HIGHEST_PROTOCOL)
    header = struct.pack("!Q", len(message_data))
    connection.sendall(header + message_data)


def handle_client(connection, address):
    print(f"\nConnection received from {address[0]}:{address[1]}")

    try:
        request = receive_message(connection)

        matrix_a_part = request["matrix_a_part"]
        matrix_b = request["matrix_b"]
        number_of_cores = request["cores"]

        print(
            f"Working on {matrix_a_part.shape[0]} rows "
            f"using {number_of_cores} core(s)..."
        )

        start_time = time.perf_counter()

        # Limit the BLAS library to the number of cores selected by the user.
        with threadpool_limits(limits=number_of_cores):
            result = matrix_a_part @ matrix_b

        calculation_time = time.perf_counter() - start_time

        send_message(
            connection,
            {
                "result": result,
                "calculation_time": calculation_time,
            },
        )

        print(f"Calculation finished in {calculation_time:.4f} seconds.")

    except Exception as error:
        print(f"Could not process the request: {error}")
        try:
            send_message(connection, {"error": str(error)})
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser(description="Start the matrix multiplication worker.")
    parser.add_argument("--host", default="0.0.0.0", help="Address to bind to (default: all interfaces)")
    parser.add_argument("--port", type=int, default=5001, help="Port to listen on (default: 5001)")
    args = parser.parse_args()

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind((args.host, args.port))
        server.listen(1)

        print("Distributed Matrix Multiplication - Worker")
        print(f"Waiting for the coordinator on port {args.port}...")

        while True:
            connection, address = server.accept()
            with connection:
                handle_client(connection, address)


if __name__ == "__main__":
    main()
