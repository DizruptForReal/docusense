"""Root-level CLI shim for the ingestion pipeline.

Exists so the documented command works verbatim from the project root:

    python ingest.py --source ./docs/

The implementation lives in `app/ingest.py`, which uses package-relative
imports and therefore cannot be executed as a loose script. This shim keeps
the short command working without duplicating any logic.
"""

from app.ingest import main

if __name__ == "__main__":
    main()
