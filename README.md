# Hot Shard Problem - Viral Tweet Analysis

Simulation and visualization of the Hot Shard Problem in distributed systems.

## Overview

This project demonstrates how a single highly popular user (celebrity) can create an uneven workload distribution in a hash-partitioned system.

Scenario:

- 50,000 tweets
- 1 celebrity generates 80% of traffic
- 1,000 normal users generate 20% of traffic
- Data is partitioned across 5 nodes using hash-based sharding

The goal is to analyze:

- Traffic distribution
- CPU utilization
- Queue depth
- Request latency
- Load imbalance

---

## Hot Shard Concept

A Hot Shard occurs when one partition receives significantly more traffic than others.

In this simulation:

- Celebrity account: 80% of requests
- Normal users: 20% of requests
- Hash partitioning places all celebrity traffic on a single node

Result:

- One node becomes overloaded
- CPU reaches saturation
- Queue depth increases
- Latency grows significantly

---

## Installation

Clone repository:

```bash
git clone https://github.com/USERNAME/Hot-Shard-Problem.git
cd Hot-Shard-Problem
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run

```bash
python hot_shard_problem.py
```

The script will:

1. Generate synthetic tweet dataset
2. Partition data using MD5 hashing
3. Calculate metrics
4. Generate visual analysis charts
5. Save output image

---

## Output

Generated file:

```text
hot_shard_analysis.png
```

Contains 6 visualizations:

1. Traffic Distribution
2. CPU Utilization
3. Queue Depth
4. Average vs P99 Latency
5. CPU vs Queue Correlation
6. Load Imbalance Plot

---

## Metrics

The simulation measures:

| Metric | Description |
|----------|-------------|
| CPU Utilization | Percentage of node capacity used |
| Avg Latency | Average request processing delay |
| P99 Latency | 99th percentile latency |
| Queue Depth | Number of waiting requests |
| Load Imbalance | Difference between fastest and slowest node |

---

## Example Result

Typical outcome:

- Hot node CPU ≈ 100%
- Cold nodes CPU ≈ 10%
- Hot node latency much higher
- Significant queue buildup
- Clear load imbalance across cluster

---

## Technologies

- Python
- Pandas
- NumPy
- Matplotlib

---

## Author

Your Name
