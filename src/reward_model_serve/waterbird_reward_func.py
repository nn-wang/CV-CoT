import os
from typing import Any, Dict, Optional

import requests

MODEL_SERVER_URL = "http://127.0.0.1:6000/compute_score"


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> float:
    """Client helper that forwards scoring requests to the HTTP reward server."""
    payload = {
        "data_source": data_source,
        "solution_str": solution_str,
        "ground_truth": ground_truth,
        "extra_info": extra_info,
    }

    try:
        response = requests.post(MODEL_SERVER_URL, json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        return float(result.get("score", -1.0))
    except requests.exceptions.RequestException as exc:
        print(f"Client error: unable to reach reward server {MODEL_SERVER_URL}")
        print(f"Details: {exc}")
        print("Ensure waterbird_reward_serve.py is running.")
        return -1.0
    except Exception as exc:
        print(f"Client error while handling response: {exc}")
        return -1.0


if __name__ == "__main__":
    pass
