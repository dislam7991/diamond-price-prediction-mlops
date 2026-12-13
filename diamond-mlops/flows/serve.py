"""Serve one local deployment. Keep this process and the Prefect server running."""

import argparse
import sys

from prefect.client.orchestration import get_client
from prefect.exceptions import ObjectNotFound

from flows.training_flow import training_flow


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--interval", type=int, default=600, help="seconds; lab default is 600")
    schedule.add_argument("--daily", action="store_true", help="02:00 UTC every day")
    parser.add_argument("--simulate-failure", action="store_true")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be positive")
    # Shared data, params and model paths require one scheduled run at a time.
    try:
        training_flow.serve(
            name="diamond-local",
            parameters={"simulate_failure": args.simulate_failure},
            interval=None if args.daily else args.interval,
            cron="0 2 * * *" if args.daily else None,
            limit=1,
            global_limit=1,
            paused=False,
            pause_on_shutdown=True,
        )
    finally:
        original_error = sys.exception()
        # Prefect 3.8.7's SIGTERM handler exits before its async pause completes.
        # Use the synchronous API while the separate local server is still alive.
        try:
            with get_client(sync_client=True) as client:
                try:
                    deployment = client.read_deployment_by_name("diamond-training/diamond-local")
                except ObjectNotFound:
                    pass  # The serve call failed before creating a deployment.
                else:
                    client.pause_deployment(deployment.id)
        except Exception:
            if original_error is None:
                raise  # A normal return must not silently hide a failed pause.
            print(
                "Warning: deployment pause could not be confirmed. "
                "Restart the Prefect server and pause diamond-local in the UI. "
                "The original runner exit reason is preserved.",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
