# Skin Lesion Classification


## 1. Project Overview
Skin lesions are common and can easily be overlooked. While many are benign, some may be cancerous. In this project, I developed a deep learning classifier using the [*DermaMNIST-C*](https://zenodo.org/records/12739457) (Abhishek et al., 2024) dataset to classify dermoscopic images into seven categories. 

I evaluated three architectures using stratified group five-fold cross-validation: a custom-built CNN, ResNet18, and MobileNetV2. Although ResNet18 and MobileNetV2 achieved comparable validation performance, I selected MobileNetV2 for its smaller model size and more consistent performance across folds.

The final model achieved **89.16% accuracy and 78.32% macro recall** on the held-out test set. I exported the model to ONNX and deployed it through both a containerized FastAPI service and a serverless AWS Lambda application integrated with API Gateway.

>This project is intended for educational and research purposes only and has not been clinically validated.
## 2. Dataset
The dataset in use is [*DermaMNIST-C*](https://zenodo.org/records/12739457) (Abhishek et al., 2024), which is the correction of the original DermaMNIST dataset (Yang et al., 2023) from HAM10000 (Tschandl et al., 2018). The split sizes of DermaMNIST (from HAM10000) are 7007/1003/2005 of train/val/test splits. This dataset was found to have data leakage issue (Abhishek et al., 2025)– the same lesion appeared in several splits (e.g. 641 lesions shared between train and test). Therefore, Abhishek et al. moved those images to train, giving 8215/573/1227, and this corrected version is used in this project.

In this project, you can run the following code to download the dataset from the project root:
```bash
uv run python src/skinlesion/download_data.py
```
(for more details, please check [How to Run](#7-how-to-run))

the two files, `DermaMNIST-C.csv` and  `dermamnist_corrected_224.npz`, will be stored in `data/` folder.
- `DermaMNIST-C.csv`: metadata, including the demographic information of the patients, the 7 lesion classes of interest (the target variable in this project), and the 3 split types.
- `dermamnist_corrected_224.npz`: Including images data and labels (7 classes of interest) of the three splits (train, val, and test).
To see more, please check `notebook/notebook.ipynb`.
## 3. Exploratory Data Analysis
The class distribution of the data:

| **class** | test | train | val |
| --------- | ---- | ----- | --- |
| akiec     | 35   | 273   | 19  |
| bcc       | 44   | 448   | 22  |
| bkl       | 105  | 944   | 50  |
| df        | 8    | 102   | 5   |
| mel       | 70   | 1021  | 22  |
| nv        | 948  | 5309  | 448 |
| vasc      | 17   | 118   | 7   |

Although this dataset corrects the data leakage issue from the original dataset, the class imbalance is still a concern. Class proportions differ between train and test (e.g. `mel` ~12% in train vs ~6% in test), a side effect of how DermaMNIST-C was built. Moreover, in the train split:

| Class | Training samples | Training proportion |
| ----- | ---------------: | ------------------: |
| `nv`  |            5,309 |              64.63% |
| `df`  |              102 |               1.24% |

The training split demonstrates a class imbalance ratio of approximately *52:1* between the most frequent (`nv`) and the least frequent (`df`) classes. Therefore, I prioritized macro recall for model selection and examined per–class recall to evaluate performance across minority classes. I also applied square–root–weighted cross–entropy loss in order to increase the contribution of underrepresented classes while moderating the effect of extreme class weights.

----
The image size is 224x224x3, where 3 represent the channels (RGB).

Here is a sample image:

![](/pics/image.png)

In the preprocess part, several data augmentations are used: Random horizontal / vertical flips, and random rotation:

![](/pics/grids.png)

The corners after rotation are filled with black color.

## 4. Modeling
The training part includes:
### Stratified group 5–fold Cross Validation: 
I used five-fold stratified group cross-validation with lesion IDs as grouping variables to prevent images of the same lesion from appearing in both training and validation folds.

### Architecture Selection: 
The selected architecture after the model comparison (under 64x64 size):

|Architecture|Mean best validation macro recall|Std|
|---|--:|--:|
|Small CNN|0.486|0.019|
|MobileNetV2|0.609|0.015|
|ResNet18|0.615|0.030|

Although ResNet18 achieved the highest mean validation macro recall (0.615), MobileNet achieved comparable performance (0.609) with lower variability across folds (0.015 vs. 0.030). Given its smaller model size and more consistent validation performance, I selected MobileNetV2 for further experimentation and deployment.
### Input Resolution Selection

 ![](./pics/mobilenet_size_comparison.png)
Increasing the input resolution from 128x128 to 224x224 improved mean validation macro recall by 4.35 percentage points at epoch 8. Although recall decreased slightly for `df` and `mel`, the remaining five classes benefited from the high resolution.
### Training Duration: 
Based on cross–validation learning curves, the model showed signs of overfitting after approximately 8 epochs. Therefore, I trained the final model for eight epochs using the combined training split and validation split (total of 8,788 images). For more details, please check `notebook/notebook.ipynb`.

### Final training configuration
|Hyperparameter|Value|
|---|---|
|Architecture|MobileNetV2|
|Input resolution|224 × 224|
|Optimizer|AdamW|
|Learning rate|0.0001|
|Batch size|64|
|Epochs|8|
|Loss function|Square-root-weighted cross-entropy|
|Training samples|8,788|

## 5. Results
The final MobileNetV2 model achieved **89.16% accuracy, 78.32% macro recall, and 72.40% macro F1-score** on the held-out test set of 1,227 images.
![](./pics/row_normalized_CM.png)
- `nv` achieved 94.51% recall.
- `akiec` achieved only 51.43% recall.
- 18.57% of `mel` images were misclassified as `nv`.
- Only eight `df` images were available in the test set, making its recall estimate particularly uncertain.
## 6. Project Structure
```bash
./
├── Dockerfile
├── Dockerfile.lambda
├── LICENSE
├── README.md
├── models
│   ├── final_model.pth
│   ├── skinlesion_final_model.onnx
│   └── train_logs.json
├── notebook
│   └── notebook.ipynb
├── pics
│   ├── grids.png
│   ├── image.png
│   └── row_normalized_CM.png
├── publish.sh
├── pyproject.toml
├── src
│   └── skinlesion
│       ├── __init__.py
│       ├── config.py
│       ├── dataset.py
│       ├── download_data.py
│       ├── engine.py
│       ├── export_ONNX.py
│       ├── inference.py
│       ├── lambda_function.py
│       ├── make_MobileNetV2.py
│       ├── make_ResNet18.py
│       ├── predict.py
│       ├── small_cnn.py
│       ├── train.py
│       ├── transforms.py
│       └── utils.py
└── uv.lock
```
## 7. How to run
### 7.1 Prerequisites
- git
- [uv](https://docs.astral.sh/uv/)
- [Docker](https://www.docker.com/) (optional)
### 7.2 Installation
Clone the repo and install dependencies
```bash
git clone https://github.com/avven1re/skin-lesion-classifier.git
cd skin-lesion-classifier
uv sync --locked
```
The `uv sync --locked` command creates a virtual environment
in `.venv/` and installs the locked dependencies.

To activate the virtual environment manually:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

Manual activation is optional when using `uv run`.

To launch JupyterLab:

```bash
uv run jupyter lab
```

After downloading the dataset, open `notebook/notebook.ipynb`
to reproduce the experiments.
### 7.3 Dataset Download
```bash
uv run python src/skinlesion/download_data.py
```
The two dataset files will be stored in `data/`.
### 7.4 Model Training
```bash
uv run python -m skinlesion.train
```
This trains the final MobileNetV2 on the combination train and validation split, saves the training logs and model weights to `models/`. A trained model is already included in `models/`, so this step is optional.
### 7.5 ONNX export
```bash
uv run python -m skinlesion.export_ONNX
```
This turns the `models/final_model.pth` into an `.onnx` file: `skinlesion_final_model.onnx`, which is already included, so an optional step again.
### 7.6 Running Inference with Pre–trained Weights
>A pre–trained ONNX model is included in the repository. You can skip Sections 7.3–7.5 and run inference directly using the provided sample image.

```python
from PIL import Image
from skinlesion.inference import load_model, predict
import skinlesion.config as config

session = load_model(
    config.MODEL_DIR / "skinlesion_final_model.onnx"
)

with Image.open("pics/image.png") as image:
    result = predict(image, session)

print(result)
```
## 8. Deployment
### 8.1 Local Deployment with FastAPI
The FastAPI application serves predictions using the pretrained
ONNX model. The model is loaded once during application startup
and reused across requests.

Start the server from the project root:

```bash
uv run python -m skinlesion.predict
```

The API provides the following endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Check service availability |
| POST | `/predict` | Upload an image and retrieve predictions |
| GET | `/docs` | Access interactive API documentation |

#### Testing with Swagger UI

1. Open [Swagger UI](http://localhost:9696/docs).
2. Expand `POST /predict`.
3. Click **Try it out**.
4. Upload a dermoscopic image (e.g., `pics/image.png`).
5. Click **Execute** to retrieve the prediction.

#### Testing with curl

Alternatively, run the following command in another terminal
from the project root:

```bash
curl -X POST http://localhost:9696/predict \
    -F "uploaded_image=@pics/image.png"
```

The response contains the predicted class, confidence score,
and probabilities for all seven classes.

Press `Ctrl+C` to stop the server.

### 8.2 Docker Containerization
The FastAPI application is containerized using Docker to provide
a consistent and reproducible deployment environment. The image
includes the pretrained ONNX model and inference dependencies,
excluding PyTorch and other training-related packages.

Run the following commands from the project root.

**1. Build the Docker image**

```bash
docker build -t skinlesion:v1 .
```

**2. Run the container**

```bash
docker run --rm -p 9696:9696 skinlesion:v1
```

Once the container is running, the API is accessible at
[http://localhost:9696/docs](http://localhost:9696/docs).

Follow the testing instructions in
[Section 8.1](#81-local-deployment-with-fastapi)
to test the service using Swagger UI or curl.

> Ensure that port 9696 is available before starting the container.
#### Demo:
![](./pics/docker_demo.gif)
### 8.3 Serverless Deployment on AWS
In addition to local deployment, I deployed the classifier as a serverless inference API using Amazon ECR, AWS Lambda, and Amazon API Gateway.

Both deployment approaches share the same preprocessing and inference logic implemented in `src/skinlesion/inference.py`.

#### Architecture

```mermaid
flowchart LR
    A[Client]
    B[API Gateway]

    subgraph Lambda["AWS Lambda"]
        C[Lambda Handler]
        D[Preprocessing]
        E[ONNX Runtime]
        F[MobileNetV2]
        C --> D --> E
        F --> E
        E -->|Predictions| C
    end

    G[Amazon ECR]

    A -->|POST /predict| B
    B -->|Lambda event| C
    C -->|Response| B
    B -->|JSON| A
    G -.->|Container image| Lambda
```

The inference workflow consists of the following steps:

1. The client sends a binary image through an HTTP POST request.
2. API Gateway encodes the image in Base64 and forwards the
   event to AWS Lambda.
3. The Lambda handler decodes and preprocesses the image.
4. ONNX Runtime executes the trained MobileNetV2 model.
5. The predicted class, confidence score, and class
   probabilities are returned to the client as JSON.

The ONNX inference session is initialized outside the Lambda
handler to allow reuse across warm invocations.

#### Prerequisites

- An AWS account with appropriate IAM permissions
- AWS CLI installed and configured
- Docker
- AWS Region: `ap-southeast-2`

#### Step 1. Create an Amazon ECR repository

```bash
aws ecr create-repository \
    --repository-name skinlesion-lambda \
    --region ap-southeast-2
```

#### Step 2. Build and publish the Lambda container

The Lambda container is defined in `Dockerfile.lambda`.
Run the following script from the project root:

```bash
bash publish.sh
```

The script automates the following operations:

- Retrieve the AWS account ID.
- Authenticate Docker with Amazon ECR.
- Build the Lambda container image.
- Tag and push the image to the ECR repository.

#### Step 3. Configure AWS Lambda

Create a Lambda function using the published container image.

| Configuration | Value |
|---|---|
| Function name | skin-lesion |
| Package type | Container image |
| Memory | 1024 MB |
| Timeout | 30 seconds |
| Region | ap-southeast-2 |

Ensure that the Lambda architecture matches the platform
specified in `publish.sh`.

#### Step 4. Configure Amazon API Gateway

Create an HTTP API with the following configuration.

| Configuration | Value |
|---|---|
| API name | skin-lesion-api |
| Integration | AWS Lambda |
| Lambda function | skin-lesion |
| HTTP method | POST |
| Route | /predict |
| Payload format version | 2.0 |
| Stage | $default |
| Auto-deploy | Enabled |

The deployed endpoint follows this URL format:

```text
https://<api-id>.execute-api.ap-southeast-2.amazonaws.com/predict
```
### 8.4 Testing the Deployed Service

The deployed API accepts a binary image through an HTTP POST
request and returns the predicted class, confidence score,
and probability distribution across all seven classes.

#### Example Request

```python
import requests
from pathlib import Path

url = "https://<api-id>.execute-api.ap-southeast-2.amazonaws.com/predict"

image_bytes = Path("pics/image.png").read_bytes()

response = requests.post(
    url,
    data=image_bytes,
    headers={"Content-Type": "image/png"},
    timeout=30
)

response.raise_for_status()
print(response.json())
```

Replace `<api-id>` with the API ID generated by Amazon API Gateway.

#### Example Response

```json
{
    "predicted_class": "bkl",
    "confidence": 0.675130,
    "probabilities": {
        "akiec": 0.003799,
        "bcc": 0.000372,
        "bkl": 0.675130,
        "df": 0.004506,
        "mel": 0.293361,
        "nv": 0.022457,
        "vasc": 0.000376
    }
}
```

Probability values are rounded for readability.

#### Deployment Demonstration

![AWS Inference Demo](./pics/aws_demo.gif)
### 8.5 Inference Performance

To investigate the impact of AWS Lambda cold starts,
I invoked the deployed function twice using the same input
image with 1,024 MB of allocated memory.

The ONNX Runtime inference session is initialized outside
the Lambda handler, allowing subsequent invocations to reuse
the loaded model when the execution environment remains available.

| Metric | Initial invocation | Warm invocation |
|---|---:|---:|
| Execution duration | 281.62 ms | 58.25 ms |
| Billed duration | 7,592 ms | 59 ms |
| Allocated memory | 1,024 MB | 1,024 MB |

The initial invocation incurred approximately 7.31 seconds
of additional billed time, consistent with cold-start
initialization overhead.

The subsequent warm invocation completed in 58.25 ms,
demonstrating the benefit of reusing the initialized
inference session.

These measurements represent two individual Lambda
invocations. Further benchmarking across multiple requests
and memory configurations would be required to evaluate
latency distributions and cost efficiency.
## 9. Limitations and Future Work

### 9.1 Limitations

#### Class Imbalance

Despite applying square-root-weighted cross-entropy loss,
the model still exhibited considerable differences in recall
across classes. For example, `nv` achieved 94.51% recall,
whereas `akiec` achieved only 51.43%.

Additionally, some minority classes have very few test samples,
making their evaluation metrics less reliable.

#### Misclassification of Melanoma

The confusion matrix shows that 18.57% of melanoma (`mel`)
images were misclassified as melanocytic nevi (`nv`).
This highlights the limitations of relying solely on aggregate
metrics such as accuracy and macro recall when evaluating
medical image classifiers.

#### Generalization

The model was trained and evaluated exclusively on DermaMNIST-C. Its performance on external datasets, images captured using
different imaging devices, and ordinary smartphone photographs
remains unverified.

Furthermore, cross-validation was performed at the lesion
level. Patient-level independence could not be guaranteed.

#### Prediction Confidence

The predicted probabilities are obtained using the softmax
function. Probability calibration has not been evaluated,
so the confidence scores may not accurately reflect the
likelihood of correct predictions.

#### Deployment Performance

The serverless deployment introduces cold-start latency.
Additionally, inference performance was evaluated using
a limited number of requests without systematic load testing.

### 9.2 Future Work

#### Model Improvement

- Investigate alternative class imbalance strategies,
  including focal loss and weighted sampling.
- Evaluate additional architectures, such as EfficientNet
  and ConvNeXt.
- Explore probability calibration using temperature scaling.
- Evaluate generalization using independent external datasets.

#### Inference Optimization

- Investigate ONNX model quantization to reduce model size
  and inference latency.
- Benchmark inference performance across different AWS Lambda memory configurations.
- Conduct load testing and measure throughput, P50, P95,
  and P99 latency.

#### MLOps and Deployment

- Implement automated testing and CI/CD using GitHub Actions.
- Implement Kubernetes deployment with Kind.
- Introduce experiment tracking and model versioning with MLflow.
- Implement monitoring for inference latency, errors,
  and data drift.

## 10. References
Abhishek, K., Jain, A., & Hamarneh, G. (2024). Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets (Version v1.1) [Dataset]. Zenodo. [https://doi.org/10.5281/zenodo.12739457](https://doi.org/10.5281/zenodo.12739457)

Abhishek, K., Jain, A. & Hamarneh, G. Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets. _Sci Data_ **12**, 196 (2025). https://doi.org/10.1038/s41597-025-04382-5

Tschandl, Rosendahl & Kittler, "The HAM10000 dataset…", _Scientific Data_ (2018), DOI 10.1038/sdata.2018.161, also hosted on Harvard Dataverse (doi:10.7910/DVN/DBW86T)

Yang et al., _Scientific Data_ (2023), DOI 10.1038/s41597-022-01721-8 [Dataset].[https://medmnist.com](https://medmnist.com)

## 11. **License**

- **Code**: MIT License, see [LICENSE](LICENSE).
- **Data**: DermaMNIST-C images (`.npz`) are licensed under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/);
  the metadata CSV under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The data is not included in this repository; see [Dataset](#2-dataset).
- **Trained model**: trained on CC BY-NC 4.0 data and intended for
  non-commercial, educational use only. Not for clinical use.