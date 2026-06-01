# Contributing Guidelines

## Development Setup

```bash
git clone https://github.com/zring/credit-risk-scoring.git
cd credit-risk-scoring
python -m venv venv
source venv/bin/activate  # Windows: venv\Scriptsctivate
pip install -r requirements.txt
pip install pytest black flake8
```

## Code Style

- Follow PEP 8
- Use type hints for function signatures
- Docstrings for all public classes and methods
- Maximum line length: 100 characters

## Testing

```bash
pytest tests/ -v
```

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## Commit Message Format

```
type(scope): subject

body
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`
