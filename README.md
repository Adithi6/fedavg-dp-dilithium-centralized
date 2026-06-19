# Centralized Federated Learning with Differential Privacy and Dilithium Authentication

## Overview

This project implements a centralized Federated Learning (FL) framework that combines Differential Privacy (DP) with Post-Quantum Cryptography (PQC) using the CRYSTALS-Dilithium digital signature scheme.

Clients perform local training on private data and apply Differential Privacy to their model updates through gradient clipping and Gaussian noise addition. The privacy-protected updates are then signed using Dilithium before being sent to the central server.

The server verifies every Dilithium signature before aggregation. Only authenticated updates are included in the Federated Averaging (FedAvg) process, preventing unauthorized or tampered updates from influencing the global model.

The implementation is evaluated on the MNIST dataset using a LeNet-style Convolutional Neural Network (CNN) under a non-IID data distribution.

---

## Features

* Centralized Federated Learning architecture
* Federated Averaging (FedAvg)
* Differential Privacy (DP)

  * Gradient clipping
  * Gaussian noise injection
  * Configurable privacy budget (ε)
* CRYSTALS-Dilithium digital signatures
* Post-Quantum Cryptography (PQC)
* Server-side signature verification
* Rejection of invalid or unauthenticated updates
* Non-IID client data partitioning using Dirichlet distribution
* LeNet-style CNN model

---

## Security Workflow

### Client Side

1. Receive global model from the server.
2. Perform local training.
3. Apply Differential Privacy:

   * Gradient clipping
   * Gaussian noise addition
4. Serialize the DP-protected model update.
5. Compute SHA-256 hash of the update.
6. Sign the hash using Dilithium.
7. Send:

   * Model update
   * Signature
   * Public key
   * Client identifier

### Server Side

1. Receive updates from all clients.
2. Verify Dilithium signatures.
3. Reject invalid submissions.
4. Aggregate only verified updates using FedAvg.
5. Update and redistribute the global model.

---

## System Configuration

### Dataset

* MNIST
* Non-IID Dirichlet partitioning (α = 0.5)

### Model

* LeNet-style CNN
* Group Normalization

### Federated Learning

* Number of Clients: 10
* Communication Rounds: 150
* Local Epochs: 5
* Aggregation Method: FedAvg

### Differential Privacy

* Epsilon (ε): 1.0
* Delta (δ): 1e-5
* Clip Norm: 0.5

### Post-Quantum Authentication

* Signature Scheme: CRYSTALS-Dilithium2
* Hash Function: SHA-256

---

## Project Structure

```text
client/
    fl_client.py

crypto/
    dilithium_utils.py

data/
    loader.py

model/
    cnn.py

utils/
    weights.py

config.yaml
main.py
README.md
```

---

## Installation

```bash
pip install torch torchvision datasets pyyaml numpy pandas pqcrypto
```

---

## Running the Project

```bash
python main.py
```

During execution, the system will:

* Train local client models
* Apply Differential Privacy
* Generate Dilithium signatures
* Verify signatures at the server
* Reject invalid updates
* Aggregate verified updates using FedAvg
* Evaluate global model accuracy

---

## Experimental Setup

| Parameter        | Value      |
| ---------------- | ---------- |
| Dataset          | MNIST      |
| Clients          | 10         |
| Rounds           | 150        |
| Local Epochs     | 5          |
| Alpha            | 0.5        |
| Epsilon          | 1.0        |
| Delta            | 1e-5       |
| Clip Norm        | 0.5        |
| Signature Scheme | Dilithium2 |
| Hash Function    | SHA-256    |
| Optimizer        | Adam       |
| Learning Rate    | 0.001      |

---

## Research Context

This repository represents Approach 2 of a privacy-preserving Federated Learning study.

### Approach 1

FedAvg + Differential Privacy

### Approach 2 (This Repository)

FedAvg + Differential Privacy + Dilithium Authentication

### Approach 3

FedAvg + Differential Privacy + Zero-Knowledge Proof (ZKP) Validation

The objective of Approach 2 is to provide both privacy and post-quantum authentication by ensuring that only legitimate clients can contribute updates to the global model.

---

## Author

Adithi

B.Tech Computer Science and Engineering

NMAM Institute of Technology (NMAMIT)

Research Internship – NITK Surathkal
