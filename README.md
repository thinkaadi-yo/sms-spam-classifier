# SMS Spam Classifier

A production-oriented SMS spam classification application built using machine learning, designed with a modular architecture and containerized deployment workflow.

The application classifies SMS messages as **Spam** or **Ham (Not Spam)** using a trained machine learning pipeline and provides predictions through a REST API and web interface.

## Technology Stack

### Machine Learning
- Python 3.12
- Scikit-learn
- TF-IDF Vectorization
- Linear Support Vector Classification (LinearSVC)
- Pandas and NumPy
- Joblib

### Backend
- FastAPI
- Pydantic
- Uvicorn
- SlowAPI (rate limiting)
- Pytest

### Frontend
- Next.js
- React
- TypeScript
- Tailwind CSS

### Infrastructure and DevOps
- Docker
- Docker Compose
- Ubuntu WSL 2
- Docker Desktop
- VS Code Dev Containers
- Git and GitHub
- GitHub Actions (CI)

## Project Architecture

The application follows a two-service architecture deployed on AWS ECS Fargate. It separates the user-facing frontend from the machine learning inference API.

### Architecture Diagram

```mermaid
flowchart TD
    DEV[Developer] --> GH[GitHub Repository]
    GH --> CI[GitHub Actions]

    CI --> TEST[Backend Tests]
    CI --> BUILD[Frontend Lint and Build]

    CI -->|Manual publishing workflow| OIDC[AWS OIDC Authentication]
    OIDC --> PUSH[Build and Push Images]
    PUSH --> ECR[Amazon ECR]

    ECR -->|Image pull when tasks start| WEB[ECS Fargate - Next.js]
    ECR -->|Image pull when tasks start| API[ECS Fargate - FastAPI]

    USER[User Browser] -->|HTTP port 3000| WEB

    WEB -->|DNS lookup| CM[AWS Cloud Map]
    CM -->|Private DNS response| WEB
    WEB -->|HTTP port 8000| API

    API --> MODEL[TF-IDF + LinearSVC]

    API --> LOGS[Amazon CloudWatch]
    WEB --> LOGS
```

### Main Components

- **Frontend:** Next.js application serving the user interface on port `3000`.
- **Backend:** FastAPI inference service running on port `8000`.
- **Machine Learning:** TF-IDF and LinearSVC pipeline loaded by the API.
- **Container Registry:** Amazon ECR stores the API and frontend Docker images.
- **Compute:** Amazon ECS with AWS Fargate runs the two application services.
- **Service Discovery:** AWS Cloud Map provides the backend's private DNS name.
- **Logging:** Amazon CloudWatch collects application container logs.
- **Networking:** AWS VPC and security groups control traffic between the services.

### Request Flow

1. The user opens the Next.js frontend.
2. The user submits an SMS message.
3. The frontend sends the request through its Next.js API route.
4. The frontend resolves the backend using AWS Cloud Map.
5. FastAPI validates the request.
6. The TF-IDF and LinearSVC pipeline classifies the message.
7. The API returns the prediction to the frontend.

### Repository Structure

```text
sms-spam-classifier/
├── .devcontainer/
├── .github/
│   └── workflows/
│       └── ci.yml
├── api/
│   ├── app/
│   ├── tests/
│   ├── Dockerfile
│   └── requirements.txt
├── data/
│   ├── raw/
│   ├── processed/
│   └── splits/
├── frontend/
├── models/
│   └── linear_svc_pipeline.joblib
├── notebooks/
├── reports/
├── training/
├── docker-compose.yml
└── README.md
```

## Machine Learning Pipeline

The spam classifier was developed using the **UCI SMS Spam Collection** dataset.

### Dataset and Preprocessing

| Description | Value |
|---|---:|
| Original messages | 5,574 |
| Ham messages (after cleaning) | 4,518 |
| Spam messages (after cleaning) | 653 |
| Duplicate rows removed | 403 |
| Final cleaned dataset | 5,171 |

The dataset was cleaned and split using stratified sampling to preserve the original class distribution.

### Feature Engineering

TF-IDF (Term Frequency–Inverse Document Frequency) was used to convert SMS messages into numerical feature vectors.

Configuration highlights:

- Unigrams and bigrams
- Lowercase normalization
- Unicode accent stripping
- Minimum document frequency: 2
- Maximum document frequency: 0.95
- Sublinear term frequency scaling

The TF-IDF vectorizer and classifier were combined into a single Scikit-learn Pipeline to ensure consistent preprocessing during training and inference.

### Model Selection

Three machine learning algorithms were compared:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Classification (LinearSVC)

Models were evaluated using **5-fold Stratified Cross-Validation**.

LinearSVC was selected based on its overall precision, recall, and F1-score balance.

| Cross-validation metric | LinearSVC |
|---|---:|
| Spam Precision | 98.36% |
| Spam Recall | 91.18% |
| Spam F1-score | 94.61% |

### Final Test Results

The selected model was evaluated on an independent test set of 1,035 messages.

| Metric | Score |
|---|---:|
| Accuracy | 98.45% |
| Spam Precision | 99.15% |
| Spam Recall | 88.55% |
| Spam F1-score | 93.55% |

**Confusion Matrix**

| Actual / Predicted | Ham | Spam |
|---|---:|---:|
| Ham | 903 | 1 |
| Spam | 15 | 116 |

### Model Artifact

The complete TF-IDF and LinearSVC pipeline is serialized using Joblib:

`models/linear_svc_pipeline.joblib`

This allows the API to load the trained pipeline directly without repeating preprocessing or training.

## Backend API

The backend is built with **FastAPI** and serves the trained machine learning pipeline through a REST API.

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information and version |
| GET | `/health` | Application health with model-loaded indicator |
| POST | `/predict` | Classify an SMS message |
| GET | `/docs` | Interactive Swagger API documentation |

### Prediction Request

Example request:

```json
{
  "message": "Congratulations! You have won a free prize."
}
```

Example response:

```json
{
  "prediction": "spam",
  "is_spam": true,
  "decision_score": 0.85
}
```

*The decision score above is illustrative, not a fixed model output.*

### Input Validation and Protection

The API implements several request-level protections:

- **Pydantic validation:** Validates incoming request data.
- **Strict request schema:** Rejects unexpected JSON fields.
- **Message validation:** Rejects empty messages and enforces the configured maximum text length.
- **Request size limit:** Restricts `/predict` request bodies to 16 KB.
- **Rate limiting:** Limits prediction requests to 10 per minute per client IP.

**Security note:** The API uses the forwarded client IP for rate limiting. The `X-Client-IP` header should only be trusted when supplied by a controlled proxy, since direct clients may otherwise spoof it.

### Prediction and Model Lifecycle

- The trained Joblib artifact is loaded once during FastAPI application startup.
- The saved artifact contains the TF-IDF and LinearSVC pipeline, decision threshold, and model name.
- LinearSVC uses its `decision_function()` to calculate a decision score.
- The configured threshold determines whether a message is classified as spam or ham.
- The API returns the prediction, Boolean spam indicator, and decision score.

**Note:** The LinearSVC decision score is not a probability.

### Logging and Error Handling

The API includes:

- Structured application logs for completed predictions.
- Prediction duration measurement.
- Warning logs for rejected predictions.
- Exception logging for unexpected failures.
- HTTP error responses for invalid requests, oversized bodies, and internal prediction failures.

### API Technology

FastAPI, Pydantic, Scikit-learn, Joblib, SlowAPI, and Uvicorn.

## Frontend

The frontend is built with **Next.js 16, React 19, TypeScript, and Tailwind CSS 4**. It provides a dashboard-style interface for interacting with the SMS classification API.

### User Interface

The SMS Shield dashboard provides:

- **Message Analyzer:** Enter or paste an SMS message for classification.
- **Example Messages:** Load sample promotional spam and normal conversation messages.
- **Prediction Results:** Display Spam or Ham classifications with visual indicators.
- **Decision Score:** Display the LinearSVC decision score and its relationship to the classification threshold.
- **Copy Result:** Copy the classification and decision score.
- **Interactive Feedback:** Loading indicators, validation messages, and API error handling.
- **Responsive Dashboard:** Sidebar navigation, model information, and analysis workspace.

### Frontend Architecture

The frontend uses a Next.js server-side API route as a proxy between the browser and FastAPI.

```text
User Browser
     |
     | POST /api/predict
     v
Next.js Frontend
     |
     | Next.js API Route
     | src/app/api/predict/route.ts
     |
     | POST /predict
     v
FastAPI Backend
     |
     v
ML Prediction Pipeline
     |
     v
Classification Result
     |
     v
Next.js → Browser
```

This approach keeps the backend service URL on the server side rather than exposing it in browser-side requests.

### API Integration

The frontend communicates with the backend using the `API_URL` environment variable.

- Validates that the submitted message is not empty.
- Forwards prediction requests to the FastAPI `/predict` endpoint.
- Forwards the client IP through the `X-Client-IP` header.
- Returns backend responses and HTTP status codes to the browser.
- Handles backend connectivity failures with an HTTP 502 response.

### Production Build

The frontend uses Next.js standalone output for a smaller, deployment-oriented Docker image.

Configuration: `frontend/next.config.ts`



## Docker and Containerization

The application uses two independent Docker containers orchestrated through Docker Compose.

### Container Architecture

| Service | Container | Port | Purpose |
|---|---|---|---|
| API | `sms-spam-api` | 8000 (internal) | FastAPI prediction service |
| Frontend | `sms-spam-frontend` | 3000 (host) | Next.js web application |

The API is accessible only through the internal Docker network in the local Compose configuration. The frontend communicates with it using the service hostname `api`.

### Docker Implementation

**Backend container**
- Based on Python 3.12 Slim.
- Installs dependencies before copying application code to improve layer caching.
- Includes the trained ML model artifact.
- Runs FastAPI using Uvicorn.
- Uses a non-root application user.
- Includes a Docker health check that calls `/health`.

**Frontend container**
- Based on Node.js 22 Alpine.
- Uses a multi-stage build: dependencies, application build, and production runtime.
- Uses Next.js standalone output.
- Runs as a non-root user.
- Exposes port 3000.

### Docker Compose

Docker Compose provides:
- Internal communication between frontend and API.
- API health checks.
- Frontend startup after the API becomes healthy.
- Environment-based configuration.
- Automatic container restart policies.

## Running the Application

### Prerequisites

- Docker Desktop
- Docker Compose
- Git

### 1. Clone the repository

```bash
git clone https://github.com/thinkaadi-yo/sms-spam-classifier.git
cd sms-spam-classifier
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

The `.env` file contains API configuration, model settings, logging level, and the frontend host port.

### 3. Build and start the application

```bash
docker compose up --build -d
```

### 4. Access the application

Frontend:

http://localhost:3000

The API is not published directly to the host in the default Compose configuration. It is accessible internally through the Docker network.

### 5. Inspect running containers

```bash
docker compose ps
```

View application logs:

```bash
docker compose logs -f
```

View individual service logs:

```bash
docker compose logs -f api
docker compose logs -f frontend
```

### 6. Stop the application

```bash
docker compose down
```

## Testing

### Backend Tests

Run the API test suite from the repository root:

```bash
python -m pytest api/tests -v
```

### Frontend Checks

Run ESLint:

```bash
cd frontend
npm run lint
```

Build the production frontend:

```bash
npm run build
```

## Continuous Integration and Image Publishing

GitHub Actions automates code validation and provides a manually triggered Docker image publishing workflow.

### Workflow Triggers

- Pushes to the `main` branch.
- Pull requests targeting `main`.
- Manual execution through GitHub Actions.

### CI Jobs

**1. Backend Tests**
- Sets up Python 3.12.
- Installs backend test dependencies.
- Executes the API test suite using Pytest.

**2. Frontend Checks**
- Sets up Node.js 22.
- Installs dependencies using `npm ci`.
- Runs ESLint.
- Builds the Next.js application.

**3. AWS OIDC Authentication Check**
- Runs during manual workflow execution.
- Authenticates with AWS using GitHub Actions OpenID Connect (OIDC).
- Verifies the AWS identity without storing long-lived AWS access keys in GitHub Secrets.

**4. Docker Image Publishing**
- Runs only when manually triggered with `publish_images=true`.
- Builds the API and frontend Docker images.
- Pushes both images to Amazon Elastic Container Registry (ECR).
- Tags images with `latest` and the Git commit SHA.

### Deployment Status

Docker image publishing to ECR is implemented and tested. ECS deployment is currently managed separately; the workflow's `deploy` input does not yet trigger an ECS deployment.


## Current Development Status

| Phase | Status |
|---|---|
| Environment setup | Completed |
| Dataset preparation and EDA | Completed |
| Model training and evaluation | Completed |
| FastAPI development | Completed |
| Docker containerization | Completed |
| Next.js frontend | Completed |
| Docker Compose integration | Completed |
| Backend and frontend testing | Completed |
| GitHub Actions CI | Completed |
| AWS OIDC authentication | Completed |
| Amazon ECR image publishing | Completed |
| ECS Fargate deployment | Successfully deployed and tested |
| AWS cost management and service shutdown | Completed |
| Automated ECS deployment through GitHub Actions | Future improvement |

**AWS deployment note:** Both ECS Fargate services were successfully deployed and tested. They are currently scaled to zero to avoid ongoing compute charges. The AWS infrastructure and container images are retained for future deployment exercises.


## Future Improvements

- Implement automated ECS deployment through GitHub Actions.
- Improve deployment automation with task definition revision management and rollback.
- Add stronger production readiness and security checks for the API proxy and rate limiting.
- Improve monitoring and observability using AWS CloudWatch.
- Introduce model version tracking and automated retraining workflows.
- Explore word embeddings and transformer-based architectures to compare against the TF-IDF baseline.
- Add an ECR image lifecycle policy to manage old and untagged images.


## License

This project is currently available for educational and learning purposes. A formal open-source license can be added separately.