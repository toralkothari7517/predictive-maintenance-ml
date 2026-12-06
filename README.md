# Predictive Maintenance Using Machine Learning

A comparative study of machine learning models for industrial machine failure classification, focusing on predictive performance, computational efficiency and model optimization.

## 1. Project Overview

Machine learning models can be used to identify machine failure conditions from operational sensor data. However, predictive performance alone may not be sufficient when selecting models for applications with computational and resource constraints.

This project investigates the trade-offs between classification performance, training time, inference latency, throughput and model size using different machine learning algorithms.

## 2. Research Objectives

- Identify machine failure conditions using industrial sensor data.
- Compare the predictive performance of different machine learning models.
- Investigate the impact of class imbalance and classification thresholds.
- Evaluate computational efficiency across model configurations.
- Study the relationship between model complexity and predictive performance.
- Explore model selection under different computational and operational constraints.

## 3. Dataset

**AI4I 2020 Predictive Maintenance Dataset**

Source: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)

| Property | Description |
|---|---|
| Observations | 10,000 |
| Original attributes | 14 |
| Selected input features | 6 |
| Machine failures | 339 |
| Non-failure observations | 9,661 |
| Failure percentage | 3.39% |
| Task | Binary classification |
| License | CC BY 4.0 |

### Selected Features

- Air temperature (K)
- Process temperature (K)
- Rotational speed (rpm)
- Torque (Nm)
- Tool wear (min)
- Product type

The target variable is `Machine failure`, where 0 represents non-failure and 1 represents failure.

Identifiers and individual failure-type indicators were excluded to avoid unnecessary features and target leakage.

## 4. Methodology

### Exploratory Data Analysis

- Dataset structure and data quality analysis
- Class distribution analysis
- Numerical feature distributions
- Comparison of failure and non-failure observations
- Pearson correlation analysis
- Failure rates across product types

### Data Preprocessing

- Stratified training, validation and testing splits (60:20:20)
- Standardization of numerical features for Logistic Regression and Neural Networks
- One-hot encoding of categorical features
- Preprocessing pipelines fitted using training data

### Machine Learning Models

| Model | Purpose |
|---|---|
| Dummy Classifier | Experimental baseline |
| Logistic Regression | Lightweight linear classification |
| Random Forest | Nonlinear ensemble classification |
| Neural Network (MLP) | Neural network-based classification |

### Evaluation Metrics

**Predictive performance**

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average precision
- Confusion matrix

**Computational efficiency**

- Training time
- Single-sample inference latency
- Batch inference latency
- Prediction throughput
- Serialized model size

Repeated timing measurements were used to reduce the influence of runtime fluctuations.

## 5. Optimization Experiments

The following experiments were conducted to investigate performance and efficiency trade-offs:

| Experiment | Description |
|---|---|
| Class weighting | Investigating minority-class detection |
| Threshold optimization | Adjusting the classification decision threshold |
| Cost-sensitive optimization | Balancing hypothetical costs of missed failures and false alarms |
| Random Forest complexity | Comparing forests containing 10, 50, 100 and 200 trees |
| Neural Network complexity | Comparing different hidden-layer architectures |
| Feature importance | Investigating predictive feature usefulness through permutation importance |

Model configurations and classification thresholds were selected using validation performance before final test evaluation.

## 6. Experimental Results

### Final Test Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Dummy Classifier | 96.60% | 0.00% | 0.00% | 0.0000 |
| Logistic Regression | 96.80% | 53.57% | 44.12% | 0.4839 |
| Random Forest | 98.00% | 68.42% | 76.47% | 0.7222 |
| Neural Network | 98.10% | 73.44% | 69.12% | 0.7121 |

Random Forest achieved the highest observed test F1-score and recall, while the Neural Network achieved comparable predictive performance with lower measured inference latency and serialized storage requirements.

### Baseline vs Optimized Performance

![Baseline vs Optimized Performance](results/figures/baseline_vs_optimized.png)

### Performance-Efficiency Trade-offs

![Performance Efficiency Trade-offs](results/figures/final_performance_efficiency.png)

### Random Forest Complexity

![Random Forest Complexity](results/figures/random_forest_complexity.png)

### Neural Network Complexity

![Neural Network Complexity](results/figures/neural_network_complexity.png)

### Feature Importance

![Feature Importance](results/figures/feature_importance.png)

Additional experimental results and visualizations are available in the `results/` directory.

## 7. Key Findings

- Accuracy alone can be misleading for highly imbalanced classification datasets.
- Classification threshold optimization can improve minority-class detection.
- Class weighting does not necessarily improve overall classification performance.
- Increasing model complexity does not guarantee proportional improvements in predictive performance.
- Training efficiency and inference efficiency represent different computational considerations.
- Neural Networks can offer competitive predictive performance with lower inference latency and storage requirements than larger ensemble models.
- Torque, rotational speed and air temperature demonstrated high permutation importance in the selected Random Forest model.
- Weak linear correlation with the target variable does not necessarily indicate low predictive usefulness.

The experimental results suggest that model selection should consider both predictive requirements and available computational resources.

## 8. Repository Structure

```
predictive-maintenance-ml/
├── data/
│   ├── ai4i2020.csv
│   └── README.md
├── notebooks/
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_efficiency_benchmarking.ipynb
│   └── 04_model_optimization.ipynb
├── results/
│   ├── figures/
│   └── experimental CSV files
├── requirements.txt
├── .gitignore
└── README.md
```

## 9. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Google Colab
- Git and GitHub

## 10. Running the Project

Clone the repository:

```bash
git clone https://github.com/toralkothari7517/predictive-maintenance-ml.git
cd predictive-maintenance-ml
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open the notebooks using Jupyter Notebook or Google Colab and execute them in numerical order.

## 11. Limitations

- The dataset is synthetic and may not fully represent real industrial operating conditions.
- The task identifies failure conditions rather than forecasting failures at a specified future time horizon.
- Computational benchmarks were conducted in a shared Google Colab environment and may vary across hardware and runtime conditions.
- Serialized model size is a storage measurement rather than a direct measurement of runtime memory consumption.
- Cost-sensitive optimization uses hypothetical costs rather than actual industrial maintenance costs.
- The hyperparameter search was limited to selected configurations.
- Initial exploratory analysis was conducted on the complete dataset.
- Experiments use a single stratified data split; further validation across multiple splits would improve the reliability of the conclusions.
- Cross-notebook baseline configuration consistency is currently being reviewed.

## 12. Future Work

- Cross-validation and repeated experiments across multiple random seeds.
- Further hyperparameter optimization.
- Feature engineering and feature selection.
- Evaluation using real industrial sensor datasets.
- Runtime memory and energy consumption benchmarking.
- Deployment-oriented evaluation under computational constraints.

## 13. Conclusion

This project investigates machine failure classification from both predictive and computational perspectives.

The results demonstrate that improvements in model complexity, predictive performance and computational efficiency do not necessarily occur together. While Random Forest achieved the highest observed final test F1-score, the Neural Network provided competitive performance with lower measured inference latency and storage requirements.

The study highlights the importance of selecting machine learning models according to application-specific requirements rather than predictive accuracy alone.

## References

1. AI4I 2020 Predictive Maintenance Dataset — [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
2. Breiman, L. (2001). [Random Forests](https://doi.org/10.1023/A:1010933404324).
3. Saito, T. and Rehmsmeier, M. (2015). [The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets](https://doi.org/10.1371/journal.pone.0118432).
4. Schwartz, R. et al. [Green AI](https://arxiv.org/abs/1907.10597).
5. [Scikit-learn Documentation](https://scikit-learn.org/stable/).
