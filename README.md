# Marlattice

Marlattice is an early-stage Python project for multi-agent simulation and reinforcement learning benchmarks. Its first environment, `WarehouseEnv`, is designed around the PettingZoo Parallel API. In the proposed environment, robots navigate a grid warehouse to reach their goals.

The warehouse implementation is in progress, and the proposed v0.1 API is pending team review.

## Documentation

Read the [Marlattice documentation on GitHub Pages](https://pitachin.github.io/Marlattice/) or browse the source pages in this repository.

- [Environment API specification](docs/environment-api.md) covers observations, actions, collision handling, rewards, and the episode lifecycle.
- [Python API reference](docs/reference.md) lists the proposed `WarehouseEnv` attributes and method signatures.

## Build the documentation locally

Run these commands from the repository root.

```bash
python -m pip install -r requirements-docs.txt
python -m sphinx -b html docs docs/_build/html
```

Open `docs/_build/html/index.html` in your browser. Sphinx builds the site from MyST Markdown and manually maintained Python API declarations, so it can build without installing Marlattice.
