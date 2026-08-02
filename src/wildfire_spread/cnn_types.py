from typing import Literal, TypeAlias

# Task-specific type
# Keys: 'auc_pr', 'precision', 'recall'
PolygonMetrics: TypeAlias = dict[str, float]
# Keys: 'rmse'
PM25Metrics: TypeAlias = dict[str, float]

# Keys: 'polygon', 'pm25'
TaskMetrics: TypeAlias = dict[str, PolygonMetrics | PM25Metrics]


# Loss type
# Keys: 'total', 'polygon', 'pm25'
TaskLosses: TypeAlias = dict[str, float]

# Evaluation result
# Keys: 'loss_total', 'loss_polygon', 'loss_pm25', 'polygon', 'pm25'
EvaluationResult: TypeAlias = dict[str, float | PolygonMetrics | PM25Metrics]

# Split mode for train/val/test splits
SplitMethod = Literal["incident", "date", "none"]
