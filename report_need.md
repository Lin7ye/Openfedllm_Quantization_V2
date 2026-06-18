Please extract the following experiment statistics from all A0-A7 runs.

Required Tables:

Table-1 Convergence Statistics
- final_loss
- best_loss
- mean_last_100_steps
- std_last_100_steps

Table-2 Communication Statistics
- average_bitwidth
- communication_per_round_MB
- total_communication_GB
- reduction_vs_fp32

Table-3 Stability Statistics
- loss_std_last_100
- gradient_norm_std

Table-4 GADBA Analysis
- average number of 8-bit layers
- average number of 6-bit layers
- average number of 4-bit layers
- top 10 most sensitive layers
- bottom 10 least sensitive layers

Table-5 AQC Analysis
- target_bitwidth per communication round
- average_bitwidth per communication round

Table-6 VAFA Analysis
- client aggregation weights per round
- average client weight
- weight variance

Table-7 Quantization Statistics
- average quantization scale
- average estimated quantization variance

Table-8 Gradient Statistics
- EMA gradient norm per round

Table-9 Efficiency Frontier
- final_loss
- total_communication_GB

Export all tables to CSV and Markdown format.
Generate corresponding figures:
1. Loss Curve
2. Average Bitwidth vs Round
3. EMA Gradient Norm vs Round
4. Client Weight Distribution
5. Communication-Performance Pareto Curve