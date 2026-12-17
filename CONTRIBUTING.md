# Contributing

`pyquotient` implements the paper and nothing else. A change to a method must cite the
statement or the script it implements (see `docs/methods.md`) and keep the parity tests
passing:

```bash
pip install -e ".[test,docs]"
pytest
mkdocs serve        # documentation at http://127.0.0.1:8000
```
