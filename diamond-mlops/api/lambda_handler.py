"""Stage 10: the same FastAPI app behind an AWS Lambda function URL.

Lambda starts the image with the runtime interface client (awslambdaric), which imports this
module once per execution environment (the init phase) and then calls `handler` for each
request. Mangum turns the function URL event into an ordinary HTTP request for the app.

Two differences from uvicorn, both deliberate:
- The model loads here, at import, once. Mangum runs the app's lifespan on every request
  (mangum 0.22.0, `Mangum.__call__`), so `lifespan="off"` keeps it from reloading the model
  for each call.
- Lambda never reads the registry. There is no MLflow server in the cloud; the image carries
  one approved export (Stage 8 release image) and DIAMOND_MODEL_BUNDLE names its folder.
  Without it the function stays unready: /health and /predict return 503, as in Stage 6.
"""

import os

from mangum import Mangum

from diamond.serving import load_model

from .app import create_app, load_into


def bundle_loader():
    if not os.environ.get("DIAMOND_MODEL_BUNDLE"):
        raise RuntimeError("Lambda serves a bundled export; set DIAMOND_MODEL_BUNDLE")
    return load_model()


def build_handler(loader=bundle_loader) -> Mangum:
    app = create_app(loader)
    load_into(app, loader)
    return Mangum(app, lifespan="off")


handler = build_handler()
