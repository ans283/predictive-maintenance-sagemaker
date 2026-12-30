"""Check that a running API gives sensible answers.

Run: python scripts/check_api.py http://127.0.0.1:8080
Uses only the standard library, so it works anywhere Python does.
"""

import json
import sys
import time
import urllib.error
import urllib.request

RISKY = {
    "type": "L",
    "air_temp_k": 298.9,
    "process_temp_k": 309.0,
    "speed_rpm": 1410,
    "torque_nm": 65.7,
    "tool_wear_min": 191,
}
SAFE = {**RISKY, "speed_rpm": 1551, "torque_nm": 42.8, "tool_wear_min": 0}
CELSIUS = {**RISKY, "air_temp_k": 25}


def wait_until_healthy(url: str, seconds: int = 60) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            urllib.request.urlopen(f"{url}/health", timeout=5).close()
            return
        except OSError:  # includes refused and reset connections while starting
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def predict(url: str, readings: list[dict]) -> tuple[int, dict]:
    request = urllib.request.Request(
        f"{url}/predict",
        data=json.dumps({"readings": readings}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def main() -> None:
    url = sys.argv[1].rstrip("/")
    wait_until_healthy(url)

    status, body = predict(url, [RISKY, SAFE])
    print(status, json.dumps(body))
    alerts = [p["alert"] for p in body.get("predictions", [])]
    if status != 200 or alerts != [True, False]:
        sys.exit("FAILED: expected an alert for the risky reading only")

    status, _ = predict(url, [CELSIUS])
    if status != 422:
        sys.exit(f"FAILED: a Celsius temperature returned {status}, expected 422")
    print("OK: predictions and input checks work")


if __name__ == "__main__":
    main()
