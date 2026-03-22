from inference_sdk import InferenceHTTPClient

print("Starting inference...")
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="se2FEjzOCjATnVBkcTLY"
)

result = CLIENT.infer("data/lab/test1.jpg", model_id="squash-ball-detection-1lbti/1")
print(result)