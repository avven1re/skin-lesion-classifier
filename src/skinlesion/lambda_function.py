from skinlesion.inference import load_model, predict
import skinlesion.config as config
import base64
from io import BytesIO
from PIL import Image
import json

session = load_model(
    config.MODEL_DIR / "skinlesion_final_model.onnx"
)

def build_response(status_code: int, body: dict)->dict:
    return {
            "statusCode": status_code,
            "headers": {"Content-Type": "application/json"},
            "body": json.dumps(body),
        }

def lambda_handler(event, context):

    if not event.get("isBase64Encoded", False):
        return build_response(400, {"error": "Expected a binary image upload."})

    image_base64 = event.get("body")

    if not isinstance(image_base64, str) or not image_base64:
        return build_response(400, {"error": "Missing or invalid image body."})

    try:
        image_bytes = base64.b64decode(image_base64, validate=True)

        with Image.open(BytesIO(image_bytes)) as image:
            image.load()

    except (ValueError, OSError, Image.DecompressionBombError):
        return build_response(400, {"error": "Invalid or corrupted image."})

    outputs = predict(image, session)

    return build_response(200, outputs)
