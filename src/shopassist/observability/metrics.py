"""CloudWatch metrics as Embedded Metric Format (EMF) lines on stdout (spec §12).

ECS's awslogs driver ships stdout to CloudWatch Logs, which turns each EMF line into a metric
data point, so no agent or metrics client is needed.
"""

import json
import sys
import time
from typing import Literal

NAMESPACE = "ShopAssist"

type Unit = Literal["Milliseconds", "Count", "None"]


def emit(name: str, value: float, unit: Unit, **dimensions: str) -> None:
    """Write one data point, for example `emit("turn.outcome", 1, "Count", outcome="answered")`."""
    record = {
        "_aws": {
            "Timestamp": int(time.time() * 1000),
            "CloudWatchMetrics": [
                {
                    "Namespace": NAMESPACE,
                    "Dimensions": [list(dimensions)],
                    "Metrics": [{"Name": name, "Unit": unit}],
                }
            ],
        },
        name: value,
        **dimensions,
    }
    sys.stdout.write(json.dumps(record) + "\n")
