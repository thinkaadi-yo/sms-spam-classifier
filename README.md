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

The project follows a modular architecture that separates model development, model serving, and frontend responsibilities.

```text
sms-spam-classifier/
│
├── .devcontainer/       # Development container configuration
│
├── data/
│   ├── raw/             # Original dataset
│   ├── processed/       # Cleaned dataset
│   └── splits/          # Training and testing datasets
│
├── notebooks/           # Exploratory notebooks
│
├── training/            # Data processing and model training
│
├── models/              # Trained model artifacts
│
├── reports/             # Evaluation results and visualizations
│
├── api/
│   ├── app/             # FastAPI application
│   ├── tests/           # Backend tests
│   ├── Dockerfile
│   └── requirements.txt
│
├── frontend/            # Next.js application
│
├── .github/
│   └── workflows/
│       └── ci.yml       # GitHub Actions CI workflow
│
├── docker-compose.yml
├── .dockerignore
├── .gitignore
├── .env.example
└── README.md
```

## Machine Learning Pipeline

The model development process includes:

1. Dataset inspection and exploratory data analysis.
2. Duplicate detection and data cleaning.
3. Stratified training and testing split.
4. TF-IDF feature extraction using unigrams and bigrams.
5. Model comparison using stratified cross-validation.
6. Decision threshold analysis.
7. Final model evaluation on an independent test set.
8. Model serialization using Joblib.

### Model Selection

Three machine learning algorithms were evaluated:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Classification (LinearSVC)

LinearSVC was selected based on its overall precision, recall, and F1-score balance.

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 98.45% |
| Spam Precision | 99.15% |
| Spam Recall | 88.55% |
| Spam F1-score | 93.55% |

The final model is saved as:

`models/linear_svc_pipeline.joblib`

## Backend API

The FastAPI backend provides the prediction service.

Main endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health check |
| POST | `/predict` | Classify an SMS message |
| GET | `/docs` | Interactive API documentation |

The API includes:

- Input validation using Pydantic.
- Request body size limits.
- Configurable prediction limits.
- Rate limiting.
- Structured application logging.
- Graceful error handling.
- Model loading during application startup.

## Frontend

The Next.js frontend provides a web interface where users can:

- Enter an SMS message.
- Submit it for classification.
- View Spam or Ham predictions.
- Inspect the model's decision score.
- Try sample messages.

The frontend communicates with the backend through a Next.js API route.

## Docker and Containerization

The application uses separate Docker containers for the frontend and backend.

Docker Compose manages the services and their communication.

- API service: Internal port 8000.
- Frontend service: Port 3000.
- API health checks.
- Frontend startup depends on API health.
- Non-root users inside application containers.
- Environment-based configuration.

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

Review the configuration if necessary.

### 3. Build and start the application

```bash
docker compose up --build -d
```

### 4. Access the application

Frontend:

http://localhost:3000

API documentation:

http://localhost:8000/docs

Note: The API is intentionally not published directly to the host in the current Docker Compose configuration. The API documentation can be accessed through the internal network or an appropriate development setup.

### 5. Stop the application

```bash
docker compose down
```

## Testing

Run backend tests from the project environment:

```bash
python -m pytest api/tests -v
```

Run frontend linting:

```bash
cd frontend
npm run lint
```

Build the frontend:

```bash
npm run build
```

## Continuous Integration (CI)

GitHub Actions automatically runs the CI pipeline on:

- Pushes to the `main` branch.
- Pull requests targeting the `main` branch.

The workflow contains two independent jobs:

**1. Backend Tests**
- Sets up Python 3.12.
- Installs backend test dependencies.
- Executes API tests using Pytest.

**2. Frontend Lint and Build**
- Sets up Node.js 22.
- Installs dependencies using `npm ci`.
- Runs ESLint.
- Builds the Next.js application.

Both jobs must pass for the workflow to report success.

## Current Development Status

| Phase | Status |
|---|---|
| Environment setup | Completed |
| Dataset preparation and EDA | Completed |
| Model training and evaluation | Completed |
| FastAPI development | Completed |
| Docker API containerization | Completed |
| Next.js frontend | Completed |
| Docker Compose integration | Completed |
| Production-readiness improvements | Completed for current project scope |
| Git and GitHub workflow | Completed |
| GitHub Actions CI | Completed |
| Pull Request workflow practice | In progress |
| AWS cloud deployment | Pending |

## Future Improvements

- AWS cloud deployment.
- Continuous Deployment (CD).
- Cloud monitoring and observability.
- Model versioning and automated retraining.
- Improved model performance using deep learning and transformer-based approaches.

## License

This project is currently available for educational and learning purposes. A formal open-source license can be added separately.