# agents.md

## Mission
Build and maintain a pedagogical Python DFT implementation (`pydft`) and a companion book (`pydft-book`) that bridges theory and code. The pydft should be based on Rust code in dftworks

## Scope
- `pydft/`: executable, readable Python modules for a minimal Kohn-Sham DFT workflow. Based on the Rust code in dftworks
- `pydft-book/`: chaptered documentation explaining the physics, numerics, and corresponding code.

## Working Rules
1. Keep modules small and testable.
2. Prefer explicit math in code over hidden abstractions.
3. Every new module must include:
   - docstring with equations/assumptions,
   - at least one unit test,
   - one cross-reference in `pydft-book`.

## Testing Rules
- Run tests module-by-module first, then full suite.

## Documentation Rules
- Each chapter should answer:
  - What physical or numerical question does this step solve?
  - Which equations and approximations does it use, and in which units?
  - Where is it implemented in `pydft`?
  - How can the reader check that the result is right?

## Quality Bar
- No silent failures.
- Clear error messages for invalid inputs.
- Numerical tolerances documented in tests.
