\# MedOrbis

\### AI-Powered Multi-Agent Medical Report Analysis Platform



MedOrbis is an AI-powered medical report analysis platform designed to bring multiple specialized AI agents together to analyze medical reports, generate structured insights, and provide a unified assessment through collaborative reasoning.



Instead of relying on a single AI model, MedOrbis uses a team of specialized agents that examine different aspects of a medical report and contribute to a consolidated analysis.



\---



\## Overview



Medical reports often contain complex information that can be difficult to interpret. MedOrbis aims to make this information easier to understand through a collaborative multi-agent AI workflow.



The platform coordinates specialized agents, validates their outputs, and combines their findings into a structured final report.



\## Key Features



\- \*\*Multi-Agent Architecture:\*\* Multiple specialized AI agents work together on a single medical report.

\- \*\*Specialized Analysis:\*\* Dedicated agents for cardiology, neurology, pulmonology, and psychology.

\- \*\*Collaborative Reasoning:\*\* A multidisciplinary team combines individual findings into a unified assessment.

\- \*\*Output Validation:\*\* Validation layers check the generated analysis for quality and consistency.

\- \*\*Real-Time Analysis:\*\* Streaming responses provide updates as the analysis progresses.

\- \*\*User Authentication:\*\* Secure registration and login functionality.

\- \*\*Report History:\*\* Store and access previous analysis sessions.

\- \*\*AI Chat:\*\* Continue conversations about completed medical reports.

\- \*\*Report Download:\*\* Download completed analysis records.

\- \*\*Persistent Storage:\*\* PostgreSQL database integration for users, reports, analysis sessions, and chat history.



\## How MedOrbis Works



```text

&#x20;         Medical Report

&#x20;                |

&#x20;                v

&#x20;       Report Processing

&#x20;                |

&#x20;                v

&#x20;      Specialized AI Agents

&#x20;                |

&#x20;      +---------+---------+

&#x20;      |         |         |

&#x20;      v         v         v

&#x20; Cardiology  Neurology  Pulmonology

&#x20;      |         |         |

&#x20;      +---------+---------+

&#x20;                |

&#x20;         Psychology Agent

&#x20;                |

&#x20;                v

&#x20;      Multidisciplinary Team

&#x20;                |

&#x20;                v

&#x20;        Output Validation

&#x20;                |

&#x20;                v

&#x20;       Unified Final Report

&#x20;                |

&#x20;                v

&#x20;       Save \& View Results

```



\## Technology Stack



| Component | Technology |

|---|---|

| Backend | Python, FastAPI |

| Frontend | HTML, CSS, JavaScript |

| Database | PostgreSQL (Neon) |

| ORM | SQLModel, SQLAlchemy |

| Database Migrations | Alembic |

| Authentication | JWT, Argon2 |

| AI Integration | LLM-based specialized agents |

| API Communication | REST API, NDJSON streaming |



\## Project Structure



```text

MedOrbis/

│

├── cookbook/

│   └── 01-ai-agents-for-medical-diagnostics/

│       │

│       ├── Webapp/

│       │   ├── main.py

│       │   ├── agents.py

│       │   ├── auth.py

│       │   ├── config.py

│       │   ├── validation.py

│       │   ├── chat\_context.py

│       │   ├── database/

│       │   ├── tests/

│       │   └── static/

│       │

│       ├── medical\_reports/

│       ├── requirements.txt

│       └── run\_demo.py

│

├── src/

├── pyproject.toml

└── .gitignore

```



\## Getting Started



\### 1. Clone the Repository



```bash

git clone https://github.com/pratikkunjar/MedOrbis.git

cd MedOrbis

```



\### 2. Create a Virtual Environment



```bash

python -m venv .venv

```



Activate it on Windows:



```powershell

.venv\\Scripts\\Activate.ps1

```



\### 3. Install Dependencies



```bash

pip install -r cookbook/01-ai-agents-for-medical-diagnostics/requirements.txt

```



\### 4. Configure Environment Variables



Navigate to the Webapp directory:



```powershell

cd cookbook\\01-ai-agents-for-medical-diagnostics\\Webapp

```



Create your local environment file using the provided example:



```powershell

Copy-Item ..\\.env.example .env

```



Configure the required database connection and AI provider credentials in `.env`.



\*\*Important:\*\* Never commit your `.env` file or expose API keys publicly.



\### 5. Run Database Migrations



```bash

alembic upgrade head

```



\### 6. Start the Application



```bash

python -m uvicorn main:app --reload

```



Open your browser:



```text

http://127.0.0.1:8000

```



\## Testing



Run the automated test suite from the Webapp directory:



```bash

pytest -v

```



\## Database



MedOrbis uses PostgreSQL for persistent application data.



The database stores:



\- User accounts

\- Medical reports

\- Analysis sessions

\- Specialist reports

\- Validation results

\- Chat messages



Database schema changes are managed through Alembic migrations.



\## Security



\- Password hashing with Argon2.

\- JWT-based authentication.

\- Environment-based configuration for sensitive credentials.

\- Server-side handling of AI provider credentials.

\- Persistent user-specific application records.



\## Medical Disclaimer



MedOrbis is an AI-assisted analysis and educational platform. Its outputs are generated by artificial intelligence and may contain errors or omissions.



It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical decisions.



\## Project Status



MedOrbis is under active development. Features and capabilities may evolve as the platform improves.



\## Author



\*\*Prateek Kunjar\*\*



GitHub: \[@pratikkunjar](https://github.com/pratikkunjar)



\---



\*MedOrbis — Bringing specialized AI agents together for collaborative medical report analysis.\*

