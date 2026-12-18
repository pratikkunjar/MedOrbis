# MedOrbis

### AI-Powered Multi-Agent Medical Report Analysis Platform

MedOrbis is an AI-powered medical report analysis platform designed to bring multiple specialized AI agents together to analyze medical reports, generate structured insights, and provide a unified assessment through collaborative reasoning.

Instead of relying on a single AI model, MedOrbis uses a team of specialized agents that examine different aspects of a medical report and contribute to a consolidated analysis.

---

## Overview

Medical reports often contain complex information that can be difficult to interpret. MedOrbis aims to make this information easier to understand through a collaborative multi-agent AI workflow.

The platform coordinates specialized agents, validates their outputs, and combines their findings into a structured final report.

## Key Features

- **Multi-Agent Architecture:** Multiple specialized AI agents work together on a single medical report.
- **Specialized Analysis:** Dedicated agents for cardiology, neurology, pulmonology, and psychology.
- **Collaborative Reasoning:** A multidisciplinary team combines individual findings into a unified assessment.
- **Output Validation:** Validation layers check generated analysis for quality and consistency.
- **Real-Time Analysis:** Streaming responses provide updates as analysis progresses.
- **Multiple AI Providers:** Integration with Google Gemini, Groq, and Cloudflare Workers AI.
- **User Authentication:** Registration and login functionality.
- **Report History:** Store and access previous analysis sessions.
- **AI Chat:** Continue conversations about completed medical reports.
- **Report Download:** Download completed analysis records.
- **Persistent Storage:** PostgreSQL integration for users, reports, analysis sessions, and chat history.

## How MedOrbis Works

```text
             Medical Report
                   |
                   v
           Report Processing
                   |
                   v
          Specialized AI Agents
                   |
        +----------+----------+
        |          |          |
        v          v          v
    Cardiology  Neurology  Pulmonology
        |          |          |
        +----------+----------+
                   |
             Psychology Agent
                   |
                   v
        Multidisciplinary Team
                   |
                   v
           Output Validation
                   |
                   v
           Unified Final Report
                   |
                   v
             Save & View Results
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| AI Providers | Google Gemini, Groq, Cloudflare |
| Database | PostgreSQL (Neon supported) |
| ORM | SQLModel, SQLAlchemy |
| Database Migrations | Alembic |
| Authentication | JWT, Argon2 |
| API Communication | REST API, NDJSON Streaming |
| Monitoring | OpenTelemetry |

## Project Structure

```text
MedOrbis/
│
├── cookbook/
│   └── 01-ai-agents-for-medical-diagnostics/
│       │
│       ├── Webapp/
│       │   ├── database/
│       │   │   ├── migrations/
│       │   │   ├── models/
│       │   │   └── repositories.py
│       │   │
│       │   ├── static/
│       │   ├── tests/
│       │   ├── agents.py
│       │   ├── auth.py
│       │   ├── chat_context.py
│       │   ├── config.py
│       │   ├── llm_factory.py
│       │   ├── main.py
│       │   ├── prompts.py
│       │   ├── validation.py
│       │   └── README.md
│       │
│       ├── medical_reports/
│       ├── requirements.txt
│       └── run_demo.py
│
├── src/
├── api/
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.9 or newer
- pip
- Git
- PostgreSQL database (for persistent storage)
- API credentials for your selected AI providers

### 1. Clone the Repository

```bash
git clone https://github.com/pratikkunjar/MedOrbis.git

cd MedOrbis
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Run this command from the repository root:

```bash
python -m pip install -r requirements.txt
```

### 4. Configure Environment Variables

Navigate to the Webapp directory:

```powershell
cd cookbook\01-ai-agents-for-medical-diagnostics\Webapp
```

Create your local environment file:

```powershell
Copy-Item ..\.env.example .env
```

Configure the required credentials and application settings in `.env`.

Important environment variables include:

| Variable | Purpose |
|---|---|
| GEMINI_CARDIOLOGIST_API_KEY | Gemini credentials for cardiology |
| GROQ_PSYCHOLOGIST_API_KEY | Groq credentials for psychology |
| CLOUDFLARE_API_TOKEN | Cloudflare AI authentication |
| CLOUDFLARE_ACCOUNT_ID | Cloudflare account configuration |
| DATABASE_URL | PostgreSQL connection string |
| JWT_SECRET_KEY | JWT signing secret |
| GOOGLE_CLIENT_ID | Google OAuth configuration |
| AGGREGATOR_PROVIDER | Aggregator AI provider |
| LLM_TIMEOUT_SECONDS | LLM request timeout |
| LLM_MAX_RETRIES | Maximum retry configuration |

Additional provider-specific settings are available in `.env.example`.

**Security:** Never commit your `.env` file or expose API credentials publicly.

### 5. Run Database Migrations

From the Webapp directory, run:

```bash
alembic upgrade head
```

Ensure your database connection and Alembic configuration are set up before running migrations.

### 6. Start the Application

From the Webapp directory:

```bash
python -m uvicorn main:app --reload
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

## Testing

The project includes automated tests for application functionality, database operations, authentication, and AI provider integrations.

Install the testing dependencies if they are not already installed:

```bash
python -m pip install pytest pytest-asyncio
```

Run tests from the Webapp directory:

```bash
python -m pytest -v
```

## Database

MedOrbis uses PostgreSQL for persistent application data.

The database supports storage of:

- User accounts
- Medical reports
- Analysis sessions
- Specialist reports
- Validation results
- Chat messages

Database schema changes are managed through Alembic migrations.

## Security

- Password hashing using Argon2.
- JWT-based authentication.
- Environment-based configuration for sensitive credentials.
- Server-side handling of AI provider credentials.
- User-specific persistent application records.

## Medical Disclaimer

MedOrbis is an AI-assisted medical report analysis and educational platform. Its outputs are generated by artificial intelligence and may contain errors or omissions.

It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions.

## Project Status

MedOrbis is under active development. Features and capabilities may evolve as the platform improves.

## Author

**Prateek Kunjar**

GitHub: [@pratikkunjar](https://github.com/pratikkunjar)

---

*MedOrbis — Bringing specialized AI agents together for collaborative medical report analysis.*
